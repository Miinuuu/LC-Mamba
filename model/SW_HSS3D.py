import torch
import torch.nn as nn
import math
from einops import  repeat
import torch.nn.functional as F

try:
    from .mamba.mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref 
except:
    from mamba_ssm.ops.selective_scan_interface import selective_scan_fn, selective_scan_ref 
try:
    from .csms6s import selective_scan_fn, selective_scan_flop_jit
except:
    from csms6s import selective_scan_fn, selective_scan_flop_jit

try:
    from .mamba2.ssd_minimal import selective_scan_chunk_fn
except:
    from mamba2.ssd_minimal import selective_scan_chunk_fn


from .hilbert_2d import * 

class SW_HSS3D(nn.Module):
    def __init__(
            self,
            d_model,
            d_state=16,
            d_conv=3,
            expand=2.,
            dt_rank="auto",
            dt_min=0.001,
            dt_max=0.1,
            dt_init="random",
            dt_scale=1.0,
            dt_init_floor=1e-4,
            dropout=0.,
            conv_bias=True,
            bias=False,
            device=None,
            dtype=None,
            shift_size=0,
            window_size=[8,8],
            zigzag=False,
            conv_first=True,
            shift_mode="padding",
            **kwargs,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        print('SW_HSS3D')
        print('window_size',window_size)
        print('shift_size',shift_size)
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank

        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias, **factory_kwargs)
        self.conv2d = nn.Conv2d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            groups=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            padding=(d_conv - 1) // 2,
            **factory_kwargs,
        )
        self.act = nn.SiLU()
        self.window_size=window_size
        self.x_proj = (
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
            nn.Linear(self.d_inner, (self.dt_rank + self.d_state * 2), bias=False, **factory_kwargs),
        )
        self.x_proj_weight = nn.Parameter(torch.stack([t.weight for t in self.x_proj], dim=0))
        del self.x_proj

        self.dt_projs = (
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
            self.dt_init(self.dt_rank, self.d_inner, dt_scale, dt_init, dt_min, dt_max, dt_init_floor,
                         **factory_kwargs),
        )
        self.dt_projs_weight = nn.Parameter(torch.stack([t.weight for t in self.dt_projs], dim=0))
        self.dt_projs_bias = nn.Parameter(torch.stack([t.bias for t in self.dt_projs], dim=0))
        del self.dt_projs

        self.A_logs = self.A_log_init(self.d_state, self.d_inner, copies=4, merge=True)
        self.Ds = self.D_init(self.d_inner, copies=4, merge=True)

        self.selective_scan = selective_scan_fn


        self.out_norm = nn.LayerNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias, **factory_kwargs)
        self.dropout = nn.Dropout(dropout) if dropout > 0. else None
        self.delta_softplus=True

        scan_index, merge_index = hilbert_cross_scan_indices(window_size[0], window_size[1], zigzag)
        self.register_buffer('scan_index', scan_index.clone(), persistent=False)
        self.register_buffer('merge_index', merge_index.clone(), persistent=False)

        self.shift_size = list(shift_size) if isinstance(shift_size, (tuple, list)) else [shift_size, shift_size]
        self._scan_mask_cache = {}
        self.conv_first = conv_first
        if shift_mode not in ("padding", "roll"):
            raise ValueError(f"Unknown shift_mode: {shift_mode!r}")
        self.shift_mode = shift_mode
        self.zigzag = zigzag
        self._roll_plan_cache = {}


    @staticmethod
    def dt_init(dt_rank, d_inner, dt_scale=1.0, dt_init="random", dt_min=0.001, dt_max=0.1, dt_init_floor=1e-4,
                **factory_kwargs):
        dt_proj = nn.Linear(dt_rank, d_inner, bias=True, **factory_kwargs)

        dt_init_std = dt_rank ** -0.5 * dt_scale
        if dt_init == "constant":
            nn.init.constant_(dt_proj.weight, dt_init_std)
        elif dt_init == "random":
            nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
        else:
            raise NotImplementedError

        dt = torch.exp(
            torch.rand(d_inner, **factory_kwargs) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            dt_proj.bias.copy_(inv_dt)

        dt_proj.bias._no_reinit = True

        return dt_proj

    @staticmethod
    def A_log_init(d_state, d_inner, copies=1, device=None, merge=True):
        A = repeat(
            torch.arange(1, d_state + 1, dtype=torch.float32, device=device),
            "n -> d n",
            d=d_inner,
        ).contiguous()
        A_log = torch.log(A)
        if copies > 1:
            A_log = repeat(A_log, "d n -> r d n", r=copies)
            if merge:
                A_log = A_log.flatten(0, 1)
        A_log = nn.Parameter(A_log)
        A_log._no_weight_decay = True
        return A_log

    @staticmethod
    def D_init(d_inner, copies=1, device=None, merge=True):
        D = torch.ones(d_inner, device=device)
        if copies > 1:
            D = repeat(D, "n1 -> r n1", r=copies)
            if merge:
                D = D.flatten(0, 1)
        D = nn.Parameter(D)
        D._no_weight_decay = True
        return D
    
    def cross_scan(self, x):
        """Gather 4-direction 2-frame Hilbert sequences of shape (B//2 * nW, 4, C, 2*w0*w1)."""
        B, C, H, W = x.shape
        w0, w1 = self.window_size
        x = x.view(2, B // 2, C, H // w0, w0, W // w1, w1).permute(1, 3, 5, 2, 0, 4, 6).reshape(-1, C, 2 * w0 * w1)
        BnW, L = x.shape[0], x.shape[-1]
        K = self.scan_index.shape[0]
        return torch.gather(x.unsqueeze(1).expand(BnW, K, C, L), 3,
                            self.scan_index.view(1, K, 1, L).expand(BnW, K, C, L))

    def cross_merge(self, y, H, W):
        """Merge 4-direction scan outputs back to (B, H, W, C)."""
        BnW, K, C, L = y.shape
        w0, w1 = self.window_size
        y = torch.gather(y, 3, self.merge_index.view(1, K, 1, L).expand(BnW, K, C, L))
        y = (y[:, 0] + y[:, 2]) + (y[:, 1] + y[:, 3])
        y = y.view(-1, H // w0, W // w1, C, 2, w0, w1).permute(4, 0, 1, 5, 2, 6, 3)
        return y.reshape(-1, H, W, C)

    def forward_core(self, x: torch.Tensor,shift_mask=None):
        H, W = x.shape[-2:]
        out_y = self._scan_sequences(self.cross_scan(x), shift_mask)
        return self.cross_merge(out_y, H, W)

    def _scan_sequences(self, xs, shift_mask=None):
        B, K, _, L = xs.shape

        x_dbl = torch.einsum("b k d l, k c d -> b k c l", xs.view(B, K, -1, L), self.x_proj_weight)
        dts, Bs, Cs = torch.split(x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=2)
        dts = torch.einsum("b k r l, k d r -> b k d l", dts.view(B, K, -1, L), self.dt_projs_weight)
        xs = xs.float().view(B, -1, L)
        Bs = Bs.float().view(B, K, -1, L)
        
        Cs = Cs.float().view(B, K, -1, L)
        Ds = self.Ds.float().view(-1) 
        As = -torch.exp(self.A_logs.float()).view(-1, self.d_state)
        dt_projs_bias = self.dt_projs_bias.float()

        if dt_projs_bias is not None:
            dts = dts + dt_projs_bias[...,None].float()
        if self.delta_softplus is True :
            dts = F.softplus(dts)
        if shift_mask != None:
            dts= dts*shift_mask

        dts = dts.contiguous().float().view(B, -1, L)

        out_y = self.selective_scan(
            xs.contiguous(),
            dts.contiguous(),
            As.contiguous(), 
            Bs.contiguous(), 
            Cs.contiguous(), 
            Ds.contiguous(), 
            delta_bias=None,
            delta_softplus=False,
        ).view(B, K, -1, L)

        assert out_y.dtype == torch.float

        return out_y

    @torch.inference_mode(False)
    def _roll_scan_plan(self, H, W, device):
        """Group non-padding tokens per wrapped boundary region into independent scan sequences."""
        key = (H, W, device)
        if key not in self._roll_plan_cache:
            w0, w1 = self.window_size
            sh, sw = (s % ws for s, ws in zip(self.shift_size, self.window_size))
            ph, pw = (-H) % w0, (-W) % w1
            pt, pl = ph // 2, pw // 2
            pb, pr = ph - pt, pw - pl
            Hp, Wp = H + ph, W + pw
            valid = F.pad(torch.ones(H, W, dtype=torch.bool, device='cpu'), (pl, pr, pt, pb))
            valid = torch.roll(valid, shifts=(-sh, -sw), dims=(0, 1))
            row_wrap = torch.arange(Hp, device='cpu') >= Hp - sh
            col_wrap = torch.arange(Wp, device='cpu') >= Wp - sw
            labels = 2 * row_wrap[:, None].long() + col_wrap[None, :].long()
            labels = labels.masked_fill(~valid, -1)
            labels = labels.view(Hp // w0, w0, Wp // w1, w1).permute(0, 2, 1, 3).reshape(-1, w0 * w1)
            labels = labels.repeat(1, 2)
            scan_index, _ = hilbert_cross_scan_indices(w0, w1, self.zigzag)
            labels = labels[:, scan_index]
            L = 2 * w0 * w1
            grouped = {}
            for window in range(labels.shape[0]):
                for region in range(4):
                    steps = [torch.where(labels[window, k] == region)[0] for k in range(4)]
                    length = steps[0].numel()
                    if length:
                        grouped.setdefault(length, []).append(torch.stack(steps) + window * L)
            groups = tuple(
                (length, torch.stack(indices, dim=1).reshape(4, -1).to(device))
                for length, indices in sorted(grouped.items())
            )
            if len(self._roll_plan_cache) >= 8:
                self._roll_plan_cache.clear()
            self._roll_plan_cache[key] = ((pt, pb, pl, pr), (sh, sw), groups)
        return self._roll_plan_cache[key]

    def forward_core_roll(self, x):
        B, C, H, W = x.shape
        (pt, pb, pl, pr), (sh, sw), groups = self._roll_scan_plan(H, W, x.device)
        if pt or pb or pl or pr:
            x = F.pad(x, (pl, pr, pt, pb))
        Hp, Wp = x.shape[-2:]
        x = torch.roll(x, shifts=(-sh, -sw), dims=(2, 3))
        xs = self.cross_scan(x)
        BnW, K, _, L = xs.shape
        pairs = B // 2
        nW = BnW // pairs
        flat = xs.view(pairs, nW, K, C, L).permute(0, 2, 3, 1, 4).reshape(pairs, K, C, nW * L)
        out = flat.new_zeros(flat.shape, dtype=torch.float32)
        for length, indices in groups:
            index = indices[None, :, None, :].expand(pairs, K, C, -1)
            packed = torch.gather(flat, 3, index)
            count = indices.shape[-1] // length
            packed = packed.view(pairs, K, C, count, length).permute(0, 3, 1, 2, 4).reshape(-1, K, C, length)
            scanned = self._scan_sequences(packed)
            scanned = scanned.view(pairs, count, K, C, length).permute(0, 2, 3, 1, 4).reshape(pairs, K, C, -1)
            out = out.scatter(3, index, scanned)
        out = out.view(pairs, K, C, nW, L).permute(0, 3, 1, 2, 4).reshape(BnW, K, C, L)
        y = self.cross_merge(out, Hp, Wp)
        y = torch.roll(y, shifts=(sh, sw), dims=(1, 2))
        return y[:, pt:pt + H, pl:pl + W]


    def window_pad(self, H, W):
        """Compute (top, bottom) and (left, right) padding for shifted local windows."""
        pads = []
        for n, ws, shift in zip((H, W), self.window_size, self.shift_size):
            pad = (-n) % ws
            before = (pad // 2 - shift) % ws
            after = (-n - before) % ws
            pads.append((before, after))
        return pads

    @torch.inference_mode(False)
    def scan_mask(self, B, H, W, device):
        """Build a cached dt mask (1 for valid tokens, 0 for padding) in scan order, or None if unpadded."""
        key = (B, H, W, device)
        if key not in self._scan_mask_cache:
            (pt, pb), (pl, pr) = self.window_pad(H, W)
            mask = None
            if pt or pb or pl or pr:
                mask = F.pad(torch.ones(B, 1, H, W, device=device), (pl, pr, pt, pb))
            if mask is not None:
                mask = self.cross_scan(mask)
            if len(self._scan_mask_cache) >= 8:
                self._scan_mask_cache.clear()
            self._scan_mask_cache[key] = mask
        return self._scan_mask_cache[key]

    def forward(self, x: torch.Tensor, pad_token=None, **kwargs):
        B, H, W, C = x.shape
        (pt, pb), (pl, pr) = self.window_pad(H, W)
        padded = pt or pb or pl or pr
        if self.conv_first:
            xz = self.in_proj(x)
            x, z = xz.chunk(2, dim=-1)
            x = x.permute(0, 3, 1, 2).contiguous()
            x = self.act(self.conv2d(x))
        else:
            if padded:
                x_pad = (pad_token if pad_token is not None else x.new_zeros(C)).expand(B, H + pt + pb, W + pl + pr, C).clone()
                x_pad[:, pt:pt + H, pl:pl + W] = x
                x = x_pad
            xz = self.in_proj(x)
            x, z = xz.chunk(2, dim=-1)
            x = x.permute(0, 3, 1, 2).contiguous()
            x = self.act(self.conv2d(x))
            z = z[:, pt:pt + H, pl:pl + W]

        if self.shift_mode == "roll" and any(self.shift_size):
            if not self.conv_first:
                x = x[:, :, pt:pt + H, pl:pl + W].contiguous()
            y = self.forward_core_roll(x)
        else:
            if self.conv_first and padded:
                x = F.pad(x, (pl, pr, pt, pb))
            y = self.forward_core(x, self.scan_mask(B, H, W, x.device))
            y = y[:, pt:pt + H, pl:pl + W]
        assert y.dtype == torch.float32

        y = self.out_norm(y)
        y = y * F.silu(z)
        
        out = self.out_proj(y)

        if self.dropout is not None:
            out = self.dropout(out)
        return out

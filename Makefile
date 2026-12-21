bench_Ours-C:
	CUDA_VISIBLE_DEVICES=1  python model_benchmark.py --model Ours-C --resume Ours-C

bench_Ours-E:
	CUDA_VISIBLE_DEVICES=1  python model_benchmark.py --model Ours-E --resume Ours-E

bench_Ours-B:
	CUDA_VISIBLE_DEVICES=1  python model_benchmark.py --model Ours-B --resume Ours-B


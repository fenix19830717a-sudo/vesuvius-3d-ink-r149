successfully downloaded text file (SHA: 83bf4400b609602b82ad25d92fb0c0566ea50c23)

## Performance-optimized inference (`candidate_infer_v2.py`)

`candidate_infer_v2.py` uses O(1) journal metadata (`stream-journal.jsonl`), optional fsync, and z-innermost block order for tile reuse; it is code-identical to v1 on the real fixture and benchmarked at 3.82 tiles/s on V100 (80×1024×1024 ROI, 675 tiles/3072 blocks/98 MB, 176.4 s, peak 9777 MiB). See `PERFORMANCE_BENCHMARK.md`; use `--weights weights/candidate_model_model_only.pt --villa-root vendor/villa`.

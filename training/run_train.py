#!/usr/bin/env python3
"""Deterministic FP32 runner for train_ext configs (stock villa train main)."""
import json, sys, time
from pathlib import Path
import torch
torch.backends.cudnn.enabled = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
CONFIG = Path(sys.argv[1]).resolve()
OUT_DIR = Path(json.loads(CONFIG.read_text())['out_dir'])
OUT_DIR.mkdir(parents=True, exist_ok=True)
if not torch.cuda.is_available():
    print('TRAIN_GPU_UNAVAILABLE', flush=True); raise SystemExit(2)
print('TRAIN_START', json.dumps({'config': str(CONFIG), 'gpu': torch.cuda.get_device_name(0),
      'torch': torch.__version__, 'cudnn_enabled': False, 'tf32': False}), flush=True)
torch.cuda.reset_peak_memory_stats(0)
from vesuvius.ink_detection.training.train import main as train_main
t0 = time.perf_counter()
try:
    rc = int(train_main([str(CONFIG)]))
except Exception as exc:
    import traceback; traceback.print_exc()
    print(f'TRAIN_FAILED {type(exc).__name__}: {exc}', flush=True); raise SystemExit(1)
torch.cuda.synchronize(0)
elapsed = time.perf_counter() - t0
peak = torch.cuda.max_memory_allocated(0) / 2**20
print('TRAIN_RESULT', json.dumps({'rc': rc, 'elapsed_s': round(elapsed, 3),
      'peak_allocated_mib': round(peak, 2)}), flush=True)
health_path = OUT_DIR / 'gradient_health.json'
if health_path.exists():
    h = json.loads(health_path.read_text())
    print('TRAIN_HEALTH', json.dumps(h), flush=True)
    if h.get('nonfinite_events'):
        print('TRAIN_FAILED_GRADIENT_HEALTH', flush=True); raise SystemExit(1)
print('TRAIN_OK', flush=True)

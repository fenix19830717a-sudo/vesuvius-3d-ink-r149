#!/usr/bin/env python3
"""Phase 3 V100 FP32 deterministic real-label training runner (PHercParis4 w00 only).

Uses the stock vesuvius.ink_detection.training.train entry point with the
single-channel adapted checkpoint and the frozen 980-patch index. Configuration
is read from pure_ct_pilot.json (accelerate mixed_precision='no' == FP32).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch

torch.backends.cudnn.enabled = False
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False

CONFIG = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("pure_ct_pilot.json")
OUT_DIR = Path(json.loads(CONFIG.read_text())["out_dir"])
LOG_DIR = Path(__file__).resolve().parent / "pilot"
LOG_DIR.mkdir(parents=True, exist_ok=True)


def gpu_row():
    if not torch.cuda.is_available():
        return None
    free, total = torch.cuda.mem_get_info(0)
    return {
        "name": torch.cuda.get_device_name(0),
        "free_mib": round(free / 1024**2, 2),
        "total_mib": round(total / 1024**2, 2),
    }


def main() -> int:
    if not torch.cuda.is_available():
        print("PHASE3_GPU_UNAVAILABLE torch.cuda.is_available()=False", flush=True)
        return 2
    start_gpu = gpu_row()
    print("PHASE3_START", json.dumps({"config": str(CONFIG), "cuda": start_gpu, "torch": torch.__version__}), flush=True)
    print("PHASE3_DETERMINISM cudnn_enabled=False cudnn_deterministic=True tf32=False batch=1", flush=True)
    torch.cuda.reset_peak_memory_stats(0)
    from vesuvius.ink_detection.training.train import main as train_main
    t0 = time.perf_counter()
    try:
        rc = int(train_main([str(CONFIG)]))
    except Exception as exc:
        import traceback
        traceback.print_exc()
        print(f"PHASE3_FAILED {type(exc).__name__}: {exc}", flush=True)
        return 1
    torch.cuda.synchronize(0)
    elapsed = time.perf_counter() - t0
    peak_mib = torch.cuda.max_memory_allocated(0) / 1024**2
    peak_reserved_mib = torch.cuda.max_memory_reserved(0) / 1024**2
    end_gpu = gpu_row()
    print("PHASE3_RESULT", json.dumps({
        "rc": rc, "elapsed_s": round(elapsed, 3),
        "peak_allocated_mib": round(peak_mib, 2),
        "peak_reserved_mib": round(peak_reserved_mib, 2),
        "start_gpu": start_gpu, "end_gpu": end_gpu,
    }), flush=True)
    if rc != 0:
        return rc
    health_path = OUT_DIR / "gradient_health.json"
    health = json.loads(health_path.read_text()) if health_path.exists() else None
    ckpts = sorted(p.name for p in OUT_DIR.glob("ckpt_*.pth"))
    print("PHASE3_ARTIFACTS", json.dumps({"gradient_health": health, "checkpoints": ckpts}), flush=True)
    if health is None or health.get("nonfinite_events"):
        print("PHASE3_FAILED_GRADIENT_HEALTH", flush=True)
        return 1
    print("PHASE3_V100_OK", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

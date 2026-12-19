#!/usr/bin/env bash
# Official-evaluation entry wrapper for candidate_infer_v2.py.
# Reconstructs the public model-only weights if needed, then runs the compliant
# native-crop streaming inference with the fixed candidate settings.
# Usage:
#   DEVICE=cuda bash run_official_inference.sh \
#     --zarr /path/to/volume.zarr/0 --out /path/to/out \
#     --native-spacing-um 9.362 --output-manifest /path/to/out/manifest.json \
#     [--origin Z Y X --shape SZ SY SX] | [--z-range Z0 Z1]
# Environment:
#   PYTHON   python interpreter (default: python3)
#   DEVICE   torch device (default: cuda; use cpu for mock tests)
#   WEIGHTS  path to model-only weights (default: weights/candidate_model_model_only.pt,
#            reconstructed from weights/parts/ if absent)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
PY="${PYTHON:-python3}"
DEV="${DEVICE:-cuda}"
WEIGHTS="${WEIGHTS:-$HERE/weights/candidate_model_model_only.pt}"
if [ ! -f "$WEIGHTS" ]; then
  "$PY" "$HERE/weights/reconstruct_weights.py" "$WEIGHTS"
fi
exec "$PY" "$HERE/candidate_infer_v2.py" \
  --config "$HERE/deploy_model_config.json" \
  --weights "$WEIGHTS" \
  --device "$DEV" \
  --villa-root "$HERE/vendor/villa" \
  --lru-tiles 512 \
  "$@"

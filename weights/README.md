# Model Weights (public mirror)

- **Current v2 candidate (2026-12-19)**: full checkpoint `run_1k_dice1/ckpt_000250.pth`, 778 MiB,
  SHA256 `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812` (loss `weight_dice=1.0`, otherwise D1 config; see `training/GPU_RUN3_DICE_REPORT.md`).
- Public mirror stores the inference-identical **model-only** state dict
  (`{'model': state_dict}`; 407,914,901 bytes; SHA256 `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753`) as 130 base64 parts in
  `weights/parts/candidate_model_model_only.pt.b64.part000..129` plus `weights/parts/manifest.json`.
- Reconstruct:

```bash
cd weights
python3 reconstruct_weights.py candidate_model_model_only.pt
sha256sum candidate_model_model_only.pt
# a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753
```

Then from repo root:
`CUDA_VISIBLE_DEVICES=0 python -B candidate_infer.py --weights weights/candidate_model_model_only.pt --villa-root vendor/villa ...`
or `bash run_official_inference.sh ...` (reconstructs weights if absent).
`candidate_infer.py` extracts `payload['model']`; optimizer/scheduler metadata from training is not needed for inference.

Historical D1 ckpt250 (weight_dice=0.25) full SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5` / model-only `e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929`; its evidence remains in `evidence/`. This is a DEV/stage candidate; no official attainment/read-text claim.

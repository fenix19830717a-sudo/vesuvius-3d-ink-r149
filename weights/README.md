# Model Weights (public mirror)

**License: CC BY-NC 4.0** (`LICENSE-WEIGHTS.md`). Code is MIT (`LICENSE`).

- **Current v4 candidate**: full checkpoint `extra867_ft_s42_500.pth` (internal name), SHA256 `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`. v4 = v3 (v2 dice1 ckpt250 + 500 steps on 867 extra public PHercParis4 patches) further fine-tuned 1000 steps (seed 42, SGD lr 5e-5) on all 14,298 extra public PHercParis4 patches (7 segments) + 300 cached w00 train patches (50/50 balanced); see `evidence/extra_public_segments_manifest.json`, `evidence/v4_fullms_report.json`, `evidence/v3_multisegment_report.json`.
- Public mirror stores the inference-identical **model-only** state dict (`{'model': state_dict}`; 407,914,179 bytes; SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`) as 130 base64 parts in `weights/parts/candidate_model_model_only.pt.b64.part000..129` plus `weights/manifest.json` (the 130-part integrity manifest).
- **Shipped package weight**: the frozen package ships this model-only file as `weights/candidate_model.pth` (407,914,179 bytes, SHA256 `4c3b30…`); `candidate_infer.py` loads it directly. The full 778 MiB checkpoint is training provenance only — not shipped, not a release asset.

- Reconstruct:

```bash
cd weights
python3 reconstruct_weights.py candidate_model_model_only.pt
sha256sum candidate_model_model_only.pt
# 4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833
```

Then from repo root: `bash run_official_inference.sh ...` (reconstructs weights if absent) or
`CUDA_VISIBLE_DEVICES=0 python -B candidate_infer.py --weights weights/candidate_model_model_only.pt --villa-root vendor/villa ...`.

History: v2 dice1 full `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812` / model-only `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753`; D1 full `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`. Evidence remains in `evidence/`. This is a DEV/stage candidate; no official attainment/read-text claim.



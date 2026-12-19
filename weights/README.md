# Model Weights (public mirror)

- Full candidate checkpoint (local frozen package): `candidate_model.pth`, 778 MiB,
  SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`.
- Public mirror stores the inference-identical **model-only** state dict
  (`{'model': state_dict}`; 407,913,329 bytes; SHA256
  `e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929`) as 130 base64 parts in
  `weights/parts/candidate_model_model_only.pt.b64.part000..129` plus `weights/parts/manifest.json`.
- Reconstruct:

```bash
cd weights
python3 reconstruct_weights.py candidate_model_model_only.pt
sha256sum candidate_model_model_only.pt
# e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929
```

Then from repo root:
`CUDA_VISIBLE_DEVICES=0 python -B candidate_infer.py --weights weights/candidate_model_model_only.pt --villa-root vendor/villa ...`
`candidate_infer.py` extracts `payload['model']`; optimizer/scheduler metadata from training is not needed for inference.

This is a DEV/stage candidate; no official attainment/read-text claim.

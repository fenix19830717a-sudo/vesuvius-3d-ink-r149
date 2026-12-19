# Weight Hosting Note (PUBLIC MIRROR — RESOLVED)

The model-only candidate weight is stored in this repository as 130 base64 parts under
`weights/parts/candidate_model_model_only.pt.b64.part000..129` with `weights/parts/manifest.json`.
Reconstruct and verify:

```bash
cd weights
python3 reconstruct_weights.py candidate_model_model_only.pt
# sha256 = e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929 (407,913,329 bytes)
```

Use `--weights weights/candidate_model_model_only.pt` with `candidate_infer.py` (it extracts
`payload['model']`; inference-identical to the full training checkpoint). The full training checkpoint
SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5` (778 MiB, includes
optimizer/scheduler metadata) remains in the local frozen stage package. See `weights/README.md`.

No official attainment/read-text claim; see `SUBMISSION_STAGE_STATUS.md` for open items.

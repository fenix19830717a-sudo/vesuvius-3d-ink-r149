# Weight Hosting Note

**v4 candidate (`extra867_ft_s42_500`, the Jan-2027 submission candidate).**

- **Model-only extract (shipped / inference weight):** 407,914,179 bytes, SHA256
  `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`. In the frozen package it is
  `weights/candidate_model.pth`. Here it is stored as 130 base64 parts under `weights/parts/` with
  `weights/manifest.json` (`model_only_sha256`, `model_only_bytes`); reconstruct via
  `python3 weights/reconstruct_weights.py`. It is also published as the GitHub Release
  `jan2027-candidate-v1` asset `candidate_model_model_only.pt`.
- **Full training checkpoint (provenance only):** 778 MiB, SHA256
  `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`. Not in this repository, not
  shipped in the frozen package, not a release asset. `candidate_infer.py` loads the model-only
  form directly (`{'model': state_dict}` also accepted).

Historical (not the submission candidate): v2 dice1 full `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812` / model-only `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753`; D1 full `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`. Evidence in `evidence/`.

# Weight Hosting Note

Current v2 candidate full checkpoint (778 MiB, SHA256 `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812`) is not in this repository (GitHub single-file limit). Model-only extract (407,914,901 bytes; same model state dict; SHA256 `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753`) is stored as 130 base64 parts under `weights/parts/` with `weights/parts/manifest.json`; reconstruct via `python3 weights/reconstruct_weights.py`.

Historical D1 ckpt250 full SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5` / model-only `e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929` and evidence remain in history/evidence. Public hosting via Git LFS/release is an open item; local frozen package holds full checkpoints.

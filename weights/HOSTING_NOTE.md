# Weight Hosting Note

Current v4 candidate full checkpoint (778 MiB, SHA256 `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`) is not in this repository (GitHub single-file limit). Model-only extract (407,914,115 bytes; same model state dict; SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`) is stored as 130 base64 parts under `weights/parts/` with `weights/parts/manifest.json`; reconstruct via `python3 weights/reconstruct_weights.py`.

Historical v2 dice1 full `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812` / model-only `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753` and D1 full `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5` remain documented in history/evidence. Public hosting via Git LFS/release is an open item; local workspace holds full checkpoints.

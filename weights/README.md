# Model Weights (public mirror)

- **Current v3 candidate (2026-12-20)**: full checkpoint `extra867_ft_s42_500.pth`, SHA256 `b9892477a4dbd791280139a84dafbd7c49f4085d0ac5adf74fbf1f998ddeac10` (v2 dice1 ckpt250 fine-tuned 500 steps on 867 extra public PHercParis4 patches; see `training/extra867_train_patches.json`, `training/finetune_extra867.py`, `evidence/v3_multisegment_report.json`).
- Public mirror stores the inference-identical **model-only** state dict (`{'model': state_dict}`; 407,914,115 bytes; SHA256 `acbf3b435d5676c07a89d02fd482a3f5fbd014c07c630deefa70c825dbd5f67f`) as 130 base64 parts in `weights/parts/candidate_model_model_only.pt.b64.part000..129` plus `weights/parts/manifest.json`.
- Reconstruct:

```bash
cd weights
python3 reconstruct_weights.py candidate_model_model_only.pt
sha256sum candidate_model_model_only.pt
# acbf3b435d5676c07a89d02fd482a3f5fbd014c07c630deefa70c825dbd5f67f
```

Then from repo root: `bash run_official_inference.sh ...` (reconstructs weights if absent) or
`CUDA_VISIBLE_DEVICES=0 python -B candidate_infer.py --weights weights/candidate_model_model_only.pt --villa-root vendor/villa ...`.

History: v2 dice1 full `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812` / model-only `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753`; D1 full `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`. Evidence remains in `evidence/`. This is a DEV/stage candidate; no official attainment/read-text claim.

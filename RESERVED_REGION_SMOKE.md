# Reserved-Region Single-Crop Inference Smoke (PHerc0125, GP13)

**Scope: engineering smoke test only. No labels, no training, no fine-tuning, no distillation, no read-text claim, no official-attainment claim.** This is a development-time inference check on a public GP13 volume, permitted for inspecting pipeline behavior. Reserved-region data was never used for training or derivative models and this run produces no model updates.

## Source and compliance

- Volume: **PHerc0125** (public GP13 volume), public S3 open-data path `PHerc0125/volumes/20250821151825-9.362um-1.2m-113keV-masked.zarr/0`.
- Remote metadata read: shape `[20840, 8387, 8387]`, chunks `[128, 128, 128]`, dtype `|u1`, compressor `null`, Zarr v2.
- Reserved zone: highest 1/3 of z-voxel range is `z >= 13894` of `20840` (`20840 - floor(20840/3) = 13894`).
- Crop global origin `[15000, 4000, 4000]`, shape `[80, 128, 128]`: `z=15000..15080` is entirely inside the highest-z third.
- Native spacing `9.362 um`; physical crop extent `0.749 x 1.198 x 1.198 mm`, below the 2.5 mm/edge contract limit.
- Local input Zarr contained **only** the single 80x128x128 crop; inference had no access to voxels outside the crop.
- Four 128^3 remote chunks (`117/31/31`, `117/31/32`, `117/32/31`, `117/32/32`, 2 MiB each) were downloaded; hashes are in `evidence/reserved_region_smoke/source.json`.
- No labels, segmentation, meshes, external geometry, or second channels were used. No per-scroll parameter tuning: same weights/config/settings as the candidate stage package.

## Run

- Model: stage candidate `weights/candidate_model.pth` (D1 ckpt250, SHA256 `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`), `deploy_model_config.json`, FP32, deterministic, batch 1, Tesla V100-PCIE-32GB.
- Command shape: `candidate_infer_v2.py --zarr <local crop> --out <out> --origin 0 0 0 --shape 80 128 128 --native-spacing-um 9.362 --config deploy_model_config.json --weights weights/candidate_model.pth --device cuda --villa-root vendor/villa`.
- Runtime: 1 tile forward, 48 known preprocessed blocks written (out of 48 expected), `reader_missing_chunks=0`, `elapsed_s=0.377`, peak GPU 9777.17 MiB.
- Integrity: `complete=true`, missing blocks 0, bad blocks 0, output shape `[80, 128, 128]`, sparse output chunks 48 (32^3), coverage fraction 1.0.
- Reproducibility: independent second run produced identical codes (`changed=0`, `max_abs=0`).
- Output code stats: min/max/mean `44 / 195 / 111.4155`; decoded logit (code-128)/10 min/max/mean `-8.4 / 6.7 / -1.6584`; output chunk tree SHA256 `76101c5322ec1288dbcd38065431e9db69b2347c1224afd7e9120db102cc183d`. No threshold or post-processing selected for quality.

## What this proves and does not prove

Proves: the candidate inference path runs end-to-end on a real public GP13 volume in the reserved highest-z region from a single contract-sized crop, produces a complete sparse native-grid `code.zarr/0`, and is deterministic across repeated runs.

Does not prove: any ink-detection quality, readability, held-out performance, papyrology validity, or official attainment. Output statistics are recorded only as engineering telemetry. Any future evaluation of reserved-region quality requires a separate pre-registered protocol and must respect the no-training/no-derivative boundary.

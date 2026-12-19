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


## Additional cross-pitch smoke: PHerc0268 (8.640 µm, GP13)

- Volume: **PHerc0268**, public S3 `PHerc0268/volumes/20251110183117-8.640um-1.2m-116keV-masked.zarr/0`; live shape `[14833, 12145, 12145]`, chunks `[128,128,128]`, dtype `u1`, compressor `null`.
- Reserved zone: highest z third starts at `z >= 9889` (`(2*14833+2)//3`). Crop global origin `[11904, 6000, 6000]`, shape `[80, 128, 128]` is entirely inside the reserved z range; physical extent at 8.640 µm = `0.691 x 1.106 x 1.106 mm <= 2.5 mm/edge`.
- Downloaded 4 remote chunks (`93/46/46`, `93/46/47`, `93/47/46`, `93/47/47`, 8 MiB total); local input Zarr contained only the single crop.
- Same weights/config/settings as PHerc0125 (no per-scroll tuning), FP32 deterministic batch 1 V100: 1 tile, 48/48 blocks, `reader_missing_chunks=0`, `elapsed_s=0.39`, peak GPU 9777.17 MiB, `complete=true`, missing 0, bad 0; repeated run `changed=0`, `max_abs=0`.
- Code stats (telemetry only): min/max/mean `44/230/112.1138`; decoded logit `-8.4/10.2/-1.5886`; output chunk tree SHA256 `5868495bac7d23e7fa0d5127e3f217f9a91d3de66cb91585b7aa145cc356e7d3`.
- Evidence: `evidence/reserved_region_smoke/ph0268/{source.json,metrics.json,manifest.json}`. No labels, training, derivative model, or read-text claim.


## Multi-tile overlap-blend smoke on real reserved CT (PHerc0125)

- Same public volume PHerc0125; ROI global origin `[15000, 4000, 4000]`, shape `[160, 192, 192]`, entirely in the reserved highest-z third (`z=15000..15160`, `z>=13894`); physical ROI extent `1.498 x 1.797 x 1.797 mm`.
- Local input Zarr contained only this ROI (8 remote 128^3 chunks, 16 MiB total); each forward crop remained `80x128x128` (1.198 mm max edge), stride `40x64x64`, so 12 adjacent overlapping crops were blended with the separable Hann window across all three axes.
- V100 FP32 deterministic, same weights/config/settings as the single-crop runs: 12 tiles forwarded, 180/180 blocks written, `reader_missing_chunks=0`, `elapsed_s=3.555` (3.38 tiles/s incl. block writing), peak GPU 9777.17 MiB, `complete=true`, missing 0, bad 0, coverage 1.0.
- Independent repeat run: `changed=0`, `max_abs=0`. Resume on the complete output skipped all blocks (`tiles_forwarded=0`, `blocks_written=0`, `elapsed_s=0.047`), leaving codes intact.
- Telemetry only: code min/max/mean `26/253/112.5203`; decoded logit `-10.2/12.5/-1.548`; output chunk tree SHA256 `fe6afaf16e9296344b2bf7267a4e13e0fa3b1dca230149c53129d78fdc29e344`.
- Evidence: `evidence/reserved_region_smoke/ph0125_multi/{source.json,metrics.json,manifest.json}`. No labels, training, derivative model, read-text, or quality claim.


## Public repository parity check (real reserved crop)

- Ran the exact public files: `candidate_infer_v2.py` (new default `--lru-tiles 512`), `deploy_model_config.json`, `vendor/villa`, and the model-only weights reconstructed from `weights/parts/` via `weights/reconstruct_weights.py` (SHA256 `e3e053c84b9778520d57dc7167b687bee840615db2d1e1deefd7a7e31f2c4929`).
- Input: the same real PHerc0125 reserved single crop (`80x128x128`, origin `[15000,4000,4000]`); output: 48/48 sparse chunks, `complete=true`, `reader_missing_chunks=0`, `elapsed_s=0.376`, peak GPU 9777.17 MiB.
- **Parity:** all 48 output chunks are byte-identical to the staged full-checkpoint reference run (`chunk_byte_diffs=0`, tree SHA256 `76101c5322ec1288dbcd38065431e9db69b2347c1224afd7e9120db102cc183d`). This verifies the publicly hosted lightweight weights + script/config reproduce the stage output on real reserved-region CT.
- Evidence: `evidence/reserved_region_smoke/public_repo_parity/{metrics.json,manifest.json}`. No labels, training, derivative model, read-text, or quality claim.


## v2 candidate real reserved crop smoke (2026-12-19)

- Model: v2 dice1 ckpt250, full checkpoint SHA256 `af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812`; public reconstructed model-only SHA256 `a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753`; same `deploy_model_config.json`, FP32 deterministic batch1 V100, same real PHerc0125 reserved single crop `80×128×128` (origin `[15000,4000,4000]`).
- Result: 1 tile, 48/48 sparse chunks, `reader_missing_chunks=0`, `elapsed_s=0.402`, peak GPU 9777.17 MiB, `complete=true`; deterministic and complete. Evidence: `evidence/reserved_region_smoke/v2_dice1_crop_manifest.json` (engineering only; no labels/training/read-text claim).
- Earlier sections in this file document the historical D1 ckpt250 (`154ee733…`) smoke and public-repo parity at that time.


## v3 candidate real reserved crop smoke (2026-12-20)

- Model: v3 multi-segment candidate full SHA256 `b9892477a4dbd791280139a84dafbd7c49f4085d0ac5adf74fbf1f998ddeac10`, public reconstructed model-only SHA256 `acbf3b435d5676c07a89d02fd482a3f5fbd014c07c630deefa70c825dbd5f67f`; same config/FP32 batch1 V100, PHerc0125 reserved single crop `80×128×128` origin `[15000,4000,4000]`.
- Result: 48/48 sparse chunks, `reader_missing_chunks=0`, `elapsed_s=0.731`, peak GPU 9777.17 MiB, `complete=true`. Evidence `evidence/reserved_region_smoke/v3_crop_manifest.json` (engineering only).

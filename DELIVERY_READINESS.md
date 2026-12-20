# Delivery Readiness — 3D Ink Detection Stage Candidate (R149)

**Status: staged engineering + dev candidate; NOT an official attainment or read-text claim.**
Repository: `fenix19830717a-sudo/vesuvius-3d-ink-r149` · latest main commit recorded at push time in `SUBMISSION_HANDOFF`/local ACCEPTANCE; verify with GitHub main.

## 1. Official requirement checklist

| Requirement (3D Ink rules) | Status | Evidence in this repository |
|---|---|---|
| Single 3D crop ≤ 2.5 mm/edge input, crop-only voxels | Implemented | `candidate_infer.py`, `candidate_infer_v2.py`: fixed `80×128×128` crop (≤1.23 mm at 8–9.6 µm); tests reject >2.5 mm; real reserved crop smoke shows reader contained only crop |
| No segmentation/mesh/external info/second channel; same-crop post-processing only | Implemented | Pure CT single-channel U-Net + per-crop robust MAD + separable Hann blending of overlapping adjacent crops only; no mesh/seg loaded |
| Same weights and settings for every evaluation scroll; no per-scroll tuning | Implemented | Fixed `deploy_model_config.json`, fixed v4 weights SHA `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56` (model-only reconstruct SHA `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`); smoke runs on PHerc0125 (9.362 µm) and PHerc0268 (8.640 µm) use identical settings |
| Code, weights, and training data openly released under open license by deadline | Staged public | Code MIT (`LICENSE`); weights/docs CC BY-NC 4.0 (allowed by 3D Ink rule); weights in 130 base64 parts + `weights/reconstruct_weights.py`; training data public S3 paths + per-file SHA256 hashes + `training/fetch_public_training_data.py` + `TRAINING_DATA_RELEASE.md`; labels 26/26 files verified byte-identical to training backup |
| Script runs inference on whole volume or z-range (z-ROI) | Implemented, not full-volume benchmarked | `candidate_infer_v2.py` supports `--origin/--shape` and `--z-range`, sparse native-grid `code.zarr/0`; wrapper `run_official_inference.sh`; `OFFICIAL_EVALUATION_RUNBOOK.md` has 13-volume live metadata, reserved-z starts, commands, cost estimates |
| Instructions for running | Present | `RUN_INSTRUCTIONS.md` (v1 + v2/wrapper), `OFFICIAL_EVALUATION_RUNBOOK.md`, `README.md` |
| Short write-up of method | Present | `WRITEUP.md` |
| List every training volume/region with coordinates | Present | `TRAINING_DATA_MANIFEST.md`, `evidence/training_data_manifest.json` (791 train + 114 dev bboxes; spatial split), `training/patches_spatial_split.sanitized.json`, `evidence/public_training_data_hashes.json` |
| No reserved-region/PHerc0172/PHerc1447/PHerc0306B training | Declared + documented | Training only PHercParis4 w00 level2; exclusions in `TRAINING_DATA_MANIFEST.md`, `COMPLIANCE_MATRIX.md`; PHerc0800 fixture-only; R67/R68 dev-only |
| Reproducible from submitted code/config/data | Staged | `training/pure_ct_finetune.json`, `training/pure_ct_pilot.json`, `training/run_train.py`, `training/run_phase3_v100.py`, split files, hashes; public model-only weights reproduce staged output byte-identically on real reserved crop (`RESERVED_REGION_SMOKE.md`) |
| Preferred slab thickness around recto | Optional guidance | `SLAB_THICKNESS.md` |
| Readable text in ≥5 reserved scrolls (papyrology) | **NOT DONE** | No read-text/papyrology claim; only internal dev/cross-scroll proxies with caveats |

## 2. Engineering verification summary

- Current v4 candidate (full 14,298-patch + w00-balanced fine-tune from v3) diagnostics: dev .95698/.93280/.88028; R67 .55470/.52975/.53078; R68 .83048/.49332/.71304; seed43 replication dev .95657/.93185, R67 .55357/.53036, R68 .83508/.49630; paired R68 AUROC significantly improved in both seeds; real PHerc0125 reserved-crop smoke 48/48 complete. See `training/GPU_RUN3_DICE_REPORT.md` and `SEGFOLD_HOLDOUT.md`.

- Frozen stage package (local, not in this public mirror): 1178 files, `SHA256SUMS` `8bbd149a246ead48537ca4cb1dc26a81bed856117563a6e7ce537bb62a8ea2eb`; 23/23 checks PASS.
- CPU mock suites: v1 `tests/test_candidate_infer.py` PASS; v2 `tests/test_candidate_infer_v2.py` 9/9 PASS (default lru512, LRU parity, z-range, resume, corrupt/missing repair, parameter mismatch, >2.5 mm, CPU --amp rejection).
- Real-device engineering smokes on public GP13 reserved regions (no labels/training/read-text claim): PHerc0125 single crop (48/48 chunks, 0.377 s, 9777 MiB), PHerc0125 multi-tile 160×192×192 (12 crops/180 blocks, 3.555 s, determinism 0 diffs), PHerc0268 8.640 µm single crop (48/48 chunks, 0.39 s), full-global-shape sparse output `[20840,8387,8387]` with 64 chunks, and public model-only weights parity to full checkpoint (0 byte diffs).
- Optional FP16 autocast `--amp` (default off, FP32 parity preserved): V100 peak ~5.1 GB vs 9.8 GB; w00 dev metrics within ~1e-5; cross-scroll R67/R68 not separately re-evaluated under FP16 (use one precision on all scrolls if selected).
- Performance limitation: fixed current crop/stride gives ~109.8M full-z tiles across 13 GP13 volumes (~7,982 GPUh single V100 at 3.82 tiles/s; reserved third ~2,678 GPUh; dense output ~16.6 TiB if fully materialized). No full-volume/whole-reserved-zone run was performed; use z-ROI/`--origin --shape` and `--lru-tiles 512`; multi-GPU/larger validated architecture would be required for full reserved runs.

## 3. Known limitations and open items

- **No official attainment / no read-text proof**: internal w00 dev and R67/R68 cross-scroll diagnostics improve, but R67/R68 provenance/gate issues, depth-shift control rises (0.661→0.713), and dev is same-scroll with initial-weight contamination. See `WRITEUP.md`, `COMPLIANCE_MATRIX.md`.
- **Full-volume runs not executed**: cost estimates are extrapolations from live S3 metadata + measured tile rate.
- **License confirmation**: code MIT, weights/docs CC BY-NC 4.0 under the 3D Ink rule; form T&C wording differs (footnote excludes 3D Ink) — clarification email draft prepared locally for user.
- **Formal submission / email**: the official Google Form was submitted on 2026-12-19 using the user-authorized Google account; the form confirmation ("response recorded") and filled-form screenshot are stored locally (0600, personal info not in this repository). An official clarification email was sent to team@scrollprize.org on 2026-12-19 from the user-authorized Google account (sent confirmation and body saved locally, 0600).
- **Additional labeled PHercParis4 segments** exist publicly (8 segments with ink-labels); only w00 was converted/used; the extra segments remain a future lead and are not part of this candidate.

## 4. User handoff steps

1. Review `RUN_INSTRUCTIONS.md`, `OFFICIAL_EVALUATION_RUNBOOK.md`, `TRAINING_DATA_RELEASE.md`, `WRITEUP.md`, and `COMPLIANCE_MATRIX.md`.
2. Verify weights rebuild: `python3 weights/reconstruct_weights.py` → SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`.
3. Verify training data: `python3 training/fetch_public_training_data.py --out <dir>` (26 files, 718,700 bytes, hashes checked).
4. Run tests: `python3 -B tests/test_candidate_infer_v2.py` (and v1 test).
5. Official Google Form was submitted on 2026-12-19 using the user-authorized account with this repository link; clarification email was sent to team@scrollprize.org on 2026-12-19.

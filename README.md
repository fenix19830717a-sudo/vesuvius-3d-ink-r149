# Vesuvius 3D Ink — R149 Stage Candidate (PUBLIC MIRROR)

This public repository mirrors the frozen R149 stage submission package. The package manifest
(`SHA256SUMS`) is recomputed after every docs-only edit and recorded with the local frozen package;
the repository tracks the same bytes. It contains the pure-CT single-channel 3D U-Net inference
script (`candidate_infer.py`), model config, training-data coordinate manifest (791 train / 114 dev
/ 75 buffer patches of PHercParis4 w00 level2), DEV-only evaluation evidence, upstream Villa model
code (`vendor/villa`, MIT), and tests.

**Candidate weight — v4 (`extra867_ft_s42_500`, the fixed Jan-2027 submission candidate):**
- **the shipped / inference weight is the model-only extract** (identical weights, `{'model': state_dict}`),
  SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833` (407,914,179 bytes);
  in the frozen package it is `weights/candidate_model.pth`. It is published as 130 base64 parts
  under `weights/parts/` (reconstruct with `python3 weights/reconstruct_weights.py`, then pass
  `--weights weights/candidate_model_model_only.pt`) and as the GitHub Release `jan2027-candidate-v1`
  asset `candidate_model_model_only.pt`.
- full training checkpoint form: SHA256
  `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56` (778 MiB) — a training
  artifact only, not shipped in the package and not a release asset.
- `candidate_infer.py` loads the model-only form directly (it also accepts a full checkpoint dict).

History only (not the submission candidate): v2 `weight_dice=1.0` full
`af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812` / model-only
`a4f5e92c566bb731631030eeb8d2d25668f89c62f4c797bd2e4a6d62644f4753`; D1 checkpoint 250 full
`154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5`. DEV diagnostics only; no
official attainment or read-text claim.

# Vesuvius 3D Ink — Stage Candidate Package (R149, 2026-12-19)

**Status: STAGE / ENGINEERING + DEV CANDIDATE — NOT an official attainment or read-text claim.**
This package is a staged deliverable for the 3D Ink Detection Prize (deadline 2027-01-10 23:59 PT).
It contains a pure-CT single-channel 3D U-Net candidate, a compliant streaming inference script,
exact training-data coordinates, licenses/notices, and reproducible dev/cross-scroll diagnostics.

## What is new vs the fixed official baseline

- The fixed `gambiarra` baseline (`weights/model.safetensors`, 4.8 um, 2.4 um parent contract) is **not used** here.
- Candidate starts from project-local `runs/ink_full3d/ckpt_012000.pth` (trained from random init on
  PHercParis4 w00 only, dual-channel `full_3d_single_wrap`), first conv sliced to pure CT channel
  (`ckpt_012000_adapted.pth`), then fine-tuned 1000 steps (FP32, batch 1, seed 42, SGD lr 1e-3) on
  791 spatially-selected PHercParis4 w00 patches (x-center outside [6244, 7256) level2 voxels;
  dev holdout = 114 patches x-center [6500, 7000); buffer 75 patches excluded).
- Selected candidate: `weights/candidate_model.pth` = **v4** (file name `extra867_ft_s42_500` kept for
  provenance), built from the v3 line (v2 `weight_dice=1.0` ckpt250 + 500 steps on 867 extra public
  PHercParis4 patches; `training/finetune_extra867.py`, `evidence/v3_multisegment_report.json`) with
  **1000 further steps** (seed 42, SGD lr 5e-5, momentum 0.9, wd 1e-4, batch 1, custom BCE+Dice, random
  y/x flips) on **all 14,298 extra public PHercParis4 patches** (7 public segments, per-segment counts
  in `evidence/extra_public_segments_manifest.json`) + 300 cached w00 train patches (50/50 balanced).
  Full checkpoint SHA256 `6d81b5c2…60ee56`; model-only (the file used for inference) SHA256 `4c3b3074…eda833`.
  Diagnostics (same candidate eval script, pooled, dev only): v4 dev AUROC / AUPRC 0.95698 / 0.93280
  (D1 0.957322 / 0.933511 — flat, −0.0003 / −0.0007); R67 0.55470 / 0.52975 (D1 0.546428 / 0.514118);
  R68 0.83048 / 0.49332 (D1 0.818218 / 0.430147) — v4 is no worse on any set and gains R68 AUPRC +0.0632 /
  AUROC +0.0123 (R67 +0.0083 / +0.0156). Seed-43 replication: dev 0.95657 / 0.93185, R67 0.55357 /
  0.53036, R68 0.83508 / 0.49630. Reports: `evidence/v4_fullms_report.json`,
  `evidence/v3_multisegment_report.json`. D1 (ckpt250, `154ee733…f5c7f5`) is history only; checkpoints
  remain in `../train_ext/run_1k/` for audit.

## Contents

| Path | Purpose |
|---|---|
| `candidate_infer.py` | Streaming inference script: native crop 80x128x128 (<=1.23 mm/side at 8-9.6um), robust_mad per crop, separable Hann overlap blend, sparse native-grid `code.zarr/0` with global native shape + `--z-range`/`--origin --shape`, resume/repair, `.stream-meta` hashes. No vc_reader/accelerate dependency; needs torch+numpy and `vendor/villa`. |
| `deploy_model_config.json` | Minimal `InkConfig` for `make_model` (in_channels=1, full_3d, robust_mad). |
| `weights/candidate_model.pth` | Selected candidate weights (checkpoint dict with `model` state; `candidate_infer.py` extracts `model`). |
| `vendor/villa/` | Upstream Villa source snapshot (MIT) needed to build the Vesuvius U-Net architecture; includes `vendor/villa/LICENSE`. |
| `TRAINING_DATA_MANIFEST.md` + `evidence/training_data_manifest.json` | Exact training regions/coordinates, split hashes, source checkpoint chain, exclusions. |
| `evidence/` | Training logs/configs/split, dev evaluations, R67/R68 cross-scroll dev diagnostics, V100 real-fixture candidate inference output/manifest, GPU snapshots. |
| `tests/test_candidate_infer.py` | Self-contained CPU mock test (streaming, sparse chunks, resume, corrupt detection, repair, param mismatch, >2.5mm rejection). |
| `WRITEUP.md`, `RUN_INSTRUCTIONS.md`, `LICENSE`, `LICENSE-WEIGHTS.md`, `LICENSE-SCOPE.md`, `THIRD_PARTY_NOTICES.md` | Method write-up, run instructions, licenses/notices. **Split: MIT for code, CC BY-NC 4.0 for weights/docs.** |

## Licenses

- **Code** (`candidate_infer.py`, `candidate_infer_v2.py`, `run_official_inference.sh`, `tests/`, `scripts/`): **MIT** — `LICENSE`.
- **Model weights** (`weights/candidate_model.pth`, model-only mirror, GitHub Release assets under `jan2027-candidate-v1`): **CC BY-NC 4.0** — `LICENSE-WEIGHTS.md`.
- **Documentation, evidence and data descriptions**: CC BY-NC 4.0.
- Upstream `vendor/` code: MIT (see `THIRD_PARTY_NOTICES.md`); PHercParis4 CT/labels: Vesuvius Challenge open data, CC BY-NC 4.0, not redistributed.
- **GitHub repository license metadata**: GitHub auto-detects `LICENSE` and reports the repository as **MIT**; that metadata covers the **code only**. Model weights and documentation/evidence are **CC BY-NC 4.0** (`LICENSE-WEIGHTS.md`); the per-path mapping is in `LICENSE-SCOPE.md`. The split is intentional, not a choice between alternatives.

## Quick verification (CPU, no GPU)

```bash
cd submission_stage_20261219
PYTHONPATH="$PWD/vendor/villa/vesuvius/src" <VESUVIUS_ROOT>/.venv/bin/python -B tests/test_candidate_infer.py
python3 -B tests/test_candidate_infer_v2.py   # v2 mock tests: lru512, z-range, resume/repair, >2.5mm
sha256sum -c SHA256SUMS
```

Real model (GPU) fixture test command is in `RUN_INSTRUCTIONS.md`; V100 result for the same
checkpoint and fixture is recorded in `evidence/candidate_infer_real_fixture_manifest.json`
(3 tiles, 48 blocks, complete=true, 2.19 s after load, global shape 128^3 sparse native chunks).

## Hard limitations / open items (read before submission)

- **No official attainment / no read-text evidence.** Cross-scroll R67/R68 results are dev diagnostics
  on 2D surface labels mapped to 3D points, not gold/papyrology evidence. R68 provenance gate failed;
  R67 is non-blind mixed-label dev. AUROC, AUPRC, balanced accuracy and macro AUROC all improve in
  paired dev analysis (see WRITEUP.md), but per-crop CIs cross zero on cross-scroll diagnostics.
- **Depth-shift negative control rose** from 0.661 to 0.713 AUROC alongside real AUROC 0.909->0.957;
  label/random controls stay ~0.5. The gap (real minus depth-shift) is slightly narrower
  (0.248 -> 0.244) — must be disclosed; not a clean "control unchanged" pass.
- **w00 spatial dev is same-scroll** and the pretrained `ckpt_012000` was originally trained on all
  980 w00 patches (including the spatial holdout region) before our fine-tune; therefore dev
  improvement is not a clean held-out-scroll result. Cross-scroll R67/R68 are the better stress test.
- Does not yet contain: full GP13 reserved-volume runs, papirogy/letter scoring, D2 geometry-aux arm,
  multi-GPU/full-volume throughput proof, License for source `ckpt_012000`/data beyond challenge
  open-data terms (see `TRAINING_DATA_MANIFEST.md`), and the full 778 MiB checkpoint form is not in
  git — the model-only 389 MiB form is on GitHub Release `jan2027-candidate-v1` and reconstructable
  from `weights/parts/`.
- Public GitHub release is available at this repository. The official Google Form was submitted on 2026-12-19 using the user-authorized Google account (confirmation "response recorded" saved locally; personal details not stored in this repository). An official clarification email was sent to team@scrollprize.org on 2026-12-19 (from the user-authorized Google account; local 0600 evidence).

## Official-evaluation wrapper

`bash run_official_inference.sh --zarr <volume.zarr/0> --out <out> --native-spacing-um <pitch> [--origin Z Y X --shape SZ SY SX | --z-range Z0 Z1] --output-manifest <out>/manifest.json`

The wrapper reconstructs `weights/candidate_model_model_only.pt` from `weights/parts/` if missing, applies the fixed config/villa path/device defaults (`DEVICE=cuda`, `PYTHON=python3` overridable), and calls `candidate_infer_v2.py` with `--lru-tiles 512` (overridable by later CLI flags). See `RUN_INSTRUCTIONS.md` and `OFFICIAL_EVALUATION_RUNBOOK.md`.

## Performance-optimized inference (`candidate_infer_v2.py`)

`candidate_infer_v2.py` uses O(1) journal metadata (`stream-journal.jsonl`), optional fsync, and z-innermost block order for tile reuse; optional `--amp` enables CUDA FP16 autocast (default FP32; V100 ~5.1 GB vs 9.8 GB peak, dev and R67/R68 cross-scroll dev metrics within ~3e-5 AUROC, see `PERFORMANCE_BENCHMARK.md`); it is code-identical to v1 on the real fixture and benchmarked at 3.82 tiles/s on V100 (80x1024x1024 ROI, 675 tiles/3072 blocks/98 MB, 176.4 s, peak 9777 MiB). See `PERFORMANCE_BENCHMARK.md`; use `--weights weights/candidate_model_model_only.pt --villa-root vendor/villa`.


## Additional diagnostics and engineering documentation

- `training/CLOUD_MULTI_SEGMENT_PLAN.md` — cloud GPU multi-segment data inventory (6 converted extra segments, 10,985 patches, segment7 5.6B pixels), admission gates, split/disk plan (planning only, no run).
- `evidence/v3_multisegment_report.json` + `training/extra867_train_patches.json` — current v4 candidate (full-multisegment fine-tune: all 14,298 extra public PHercParis4 patches + 300 w00) and seed43 replication; extra diagnostics training-contaminated.
- `training/GPU_RUN3_DICE_REPORT.md` — v2 candidate: `weight_dice=1.0` ablation, seed42/seed43 replication, cross-scroll metrics, real reserved-crop smoke.
- `training/GPU_RUN2_REPORT.md` — GPU run2 ablations (later source, lower LR, no-aug, soups): all rejected under cross-scroll gate; D1 ckpt250 retained.
- `evidence/extra_public_segments_manifest.json` — source URLs, mesh hashes and patch counts for the 7 extra public PHercParis4 segments.
- `EXTRA_SEGMENT_DIAGNOSTIC.md` — exploratory 12-patch diagnostic on a second public PHercParis4 labeled segment (not used in training; not Gold/official).
- `SEGFOLD_HOLDOUT.md` + `evidence/segfold_holdout_evidence.json` — clean segment-level hold-out (2026-12-20): uncontaminated cross-segment generalization control supporting multi-segment training.
- `DELIVERY_READINESS.md` — requirement-by-requirement delivery checklist, verification summary, known limitations, and user handoff steps.

- `RESERVED_REGION_SMOKE.md` — real GP13 PHerc0125 reserved-highest-z single-crop inference smoke (engineering only; no labels/training/read-text claim).
- `TRAINING_DATA_RELEASE.md` — public S3 paths, per-file hashes and fetch script for the PHercParis4 labels/supervision/CT/mesh; labels verified byte-identical to training workspace backup.
- `OFFICIAL_EVALUATION_RUNBOOK.md` — live GP13 metadata, reserved-z boundaries, whole-volume/reserved-zone cost estimates, and inference command templates.
- `ROW_METRICS.md`, `SLAB_THICKNESS.md`, `FULL_VOLUME_SCALING.md`, `PERFORMANCE_BENCHMARK.md`, `COMPLIANCE_MATRIX.md` — row-structure diagnostics, slab-thickness guidance, scaling estimates, v2 benchmark, and compliance boundary matrix.
- `SURFACE_HEIGHTFIELD_DEV.md` + `evidence/surface_hreg_dev.json` — surface height-field regression DEV evidence (2026-12-26): label-reconstruction ceiling analysis, the inherited 2D-head z-collapse ceiling, R67 self-gate pass (within-3 0.3532 -> 0.8295, MAE 8.25 -> 2.46 vox), and R68 cross-scroll failure documented as domain shift rather than budget. Separate from the ink candidate weights; no official attainment claim.
- [`E1_SHEET_SEG_20261231.md`](docs/E1_SHEET_SEG_20261231.md) - E1 sheet-segmentation DEV status: run1/run4/run6/run7 table, decode-selection negative result, label-semantics mismatch, ATLAS cross-check, ink-stage smoke. No attainment claim.
- [`E1_LABEL_SEMANTICS_AND_DECODE_PROTOCOL.md`](docs/E1_LABEL_SEMANTICS_AND_DECODE_PROTOCOL.md) - why pool metrics and gate metrics are not comparable, plus the pre-registered frozen-rule decode protocol.
- [LETTER_READ_DEV.md](LETTER_READ_DEV.md) - development-scroll letter-reading status: six regions with >=10 consecutive correctly read letters on PHerc.1667 (w018), explicitly not a reserved-scroll or prize claim; per-region configs and thresholds in evidence/letter_read_dev.json


- `evidence/surface_label_pipeline_provenance.json` — 2026-12-30 DEV provenance: training labels are dense (height_valid ~= 1.0 of columns) while the external eval NPZ carry an explicitly sparse GT point set (16.8% of columns; r68 9.0%), so R67-vs-R68 denominators differ ~2.7x and `valid_frac` correlations must not be read as model capability. Also records that no column has a second height branch >6 vox, the run6 inverse-slope and per-crop-normalization negative results, and the 4x flip TTA gain (r67 0.6770 -> 0.7073, r68 0.2940 -> 0.2999; self-gate still FAIL).
- `evidence/end_to_end_infer_fixture.json` — canonical volume inference path executed end to end on CUDA with two synthetic zarr-v2 fixtures (fail-closed default policy, and a full-coverage case: coverage 1.0, native_uncovered 0). Synthetic fixtures prove the execution path, not ink quality.

- `evidence/infer_determinism.json` - two independent runs of the frozen inference path on the same fixture produce a byte-identical output payload (npz sha256 `2c155d40...`), so the inference path is deterministic given input, weights and device; the synthetic fixture proves execution, not ink quality.
- `evidence/repro_manifest.json` - everything needed to re-run on a clean machine: weights sha256, python/torch/cuda/numpy versions, GPU and driver, the exact unittest commands and their results, and why the tests must run with `PYTHONDONTWRITEBYTECODE=1` (a stray `vendor/**/__pycache__` fails the portability assertion).
- `evidence/metric_replication.json` - metric replication audit (2026-12-30): a second implementation written from the metric definitions (exact 3D EDT instead of a KD-tree nearest-neighbour query, predicted height read off the quantised height field instead of averaged out of the rasterised mask, dice from confusion counts) reproduces every reported number on all 60 evaluation crops to floating-point identity (max |diff| 0.0, tolerance 1e-9). Also records that mask dice (0.055 macro on R67, 0.010 on R68) is not interpretable as segmentation quality because the predictions are a dense height field while the GT is a sparse point set.
- `SURFACE_HEIGHTFIELD_DEV.md` section 10 (rev2): ink-side sheet-prior gate, scoped. zero-shot band substitution closes (5 unseen scrolls, within-2 0.167-0.354); registration fix closes (oracle z-shift ceiling 0.32-0.58 on the two hard scrolls); a dedicated sheet head stays open at within-5 >= 0.70. before/after montages on five scrolls in `evidence/figures/`.
- [docs/E1_SURFACE_SEGMENTATION.md](docs/E1_SURFACE_SEGMENTATION.md) + `evidence/e1_reframing.json` — surface-task reframing DEV evidence (2026-12-31): the surface problem is restated as 3D sheet segmentation (`image 80x128x128 -> surface_mask`, height decoded afterwards along `height_axis`), because (a) an absolute-z frame does not exist across scrolls — per-scroll median ink z 23.75-55.0, spread 31.25 vox, patch-level median std 23.7-35.3 (`diag45_ink_z_frame.py`); (b) the evaluation target is a function of the sheet mask — `surface_mask` -> `height_map` reproduces the GT height field at MAE 0.230 (R67) / 0.221 (R68) / 0.168-0.170 (pool), within-1 1.000, coverage of `height_valid` cells >=99.6% (`diag47_mask_to_height.py`). Image-free constant baselines that any future result must be reported against: R67 within-3 0.532 / MAE 3.398 (height axis `y` in 29/30 crops), R68 0.278 / 6.460 (axis mixed `x` 15 / `y` 14) (`diag46_eval_target.py`). Self-gate (both scrolls within-3 >= 0.65 and MAE <= 3.0) is **not met**; no sheet model has been trained; no attainment claim and no read-text result.
- **E1 label semantics + decode protocol (R150, 2026-12-31)** - pool GT is dense and rough while the external eval GT is sparse and near-planar;
  supervised decode selection is refuted; a pre-registered frozen-rule protocol and a target-semantics-matched run are in progress.
  See `docs/E1_LABEL_SEMANTICS_AND_DECODE_PROTOCOL.md` (no gate pass claimed).
- [`J4_ADAPTER_20270101.md`](docs/J4_ADAPTER_20270101.md) + `evidence/j4_adapter_metrics.json` — 2027-01-01 DEV diagnostic: light fine-tune of v4 on PHerc0139 non-reserved columns (window C held out) lifts window-C k1 AUROC 0.4337 → 0.6387 (saturating, +0.205), but does not transfer cross-scroll (R67 0.5547→0.5191, R68 0.8305→0.7805); no prize claim, v4 release weights unchanged.




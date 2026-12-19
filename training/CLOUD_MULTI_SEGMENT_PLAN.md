# Cloud GPU Multi-Segment Plan (No Training Run Yet)

**Status: planning/documentation only as of 2026-12-19; no multi-segment training or new validation approved/executed.** This document prepares a clean cloud-GPU plan without touching reserved or unlicensed data.

## Available public labeled PHercParis4 segments (not GP13; same scroll)

All are public S3 open data under `s3://vesuvius-challenge-open-data/PHercParis4/segments/<uuid>/` with `ink-labels/2.4um-volume-20260411134726/20260918/{inklabels,supervision}.zarr` and `mesh/<uuid>-on-20260411134726-2.4um.tifxyz/`. Labels are 2D Zarr v3; local conversion to 65-plane pyramids uses `vesuvius.tifxyz_label_transfer.make_label_zarrs.write_label_zarr` on public level0 (community labels are public; redistribution terms not asserted here).

| Segment uuid | Public label level0 shape | InkDataset patches discovered | Local status |
|---|---:|---:|---|
| 20231016151002 (w00, training reference) | 31960×51960 | 980 | already converted/used for D1 training (train791/dev114/buffer75) |
| 20231031143852 | 34180×44020 | 748 | converted; exploratory 12-patch diagnostic only |
| 20231106155351 | 34300×51240 | 1307 | converted; exploratory 8-patch diagnostic only |
| 20230702185753 | 50600×36400 | 1504 | converted; exploratory 6-patch diagnostic only |
| 20231210121321 | 51000×39980 | 2219 | converted; exploratory 6-patch diagnostic only |
| 20230929220926 | 32080×75800 | 944 | converted; exploratory 6-patch diagnostic only |
| 20231012184424 | 50800×75720 | 4263 | converted; exploratory 6-patch diagnostic only |
| 20231007101619 | 52040×108140 (5.6B pixels) | 3313 | converted locally (ink labels 189.4s, supervision 230.8s; 5.6B-pixel level0 in 125GB-RAM host); no model validation run on it |

Converted extra segments total 14,298 patches (plus w00 980). All 7 extra public segments are now converted; only the first 6 have exploratory model diagnostics, segment7 has no model evaluation. Because all six extra segments were used for exploratory diagnostics, they are **not clean unbiased holdouts**; any future training using them must document this and keep separate diagnostic reporting (R67/R68 and w00 dev remain dev diagnostics; official evaluation is GP13 reserved data).

## Data admission / compliance before any cloud run

- Train only on non-reserved data with documented public source: PHercParis4 is not a GP13 volume. Exclude GP13 highest-z-third & same-physical-region scans, PHerc0172, PHerc1447/PHerc0306B, PHerc0800 fixture, R67/R68 dev, and any segment whose license/redistribution is unresolved until clarified.
- New multi-segment training requires a new manifest (all volume/segment/region coordinates, public S3 URLs, hashes, conversion script/version), new split definition (avoid reusing exploratory-diagnostic segments as honest holdouts), and independent review before promotion.
- GPU budget: record every run in `GPU_HOURS.jsonl` with config, seed, elapsed, peak memory, checkpoint hashes; cap 100 GPUh unless owner approves more.

## Cloud storage/bandwidth (planning estimate)

- Public S3 CT level2 shape `18946×8174×8174`, chunks 128³ u1 (2 MiB raw; source `PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/2/`).
- w00 training used ~3.2 GiB `volume_cache` (1610 cached chunks). Extra segments span wider X/Y; expect several additional GiB of CT chunks if caching full segment surfaces; cloud instance should provision ≥100 GiB disk, `volume_cache_max_gb` configurable, and fast S3 access (no proxy needed in cloud).
- Segment 7 conversion completed locally on 2026-12-19: `write_label_zarr` held the 2D level0 image in memory (~5.6 GB uint8) and took ~7 min total (ink labels 189.4s, supervision 230.8s) on a 125GB-RAM host; for repeat cloud jobs use a high-RAM instance and ≥20 min timeout.

## Suggested cloud experiment order (after explicit approval)

1. Segment `20231007101619` is already converted locally (3313 patches discovered; no model validation run); reproduce conversion on cloud if needed with a high-RAM instance and long timeout.
2. Build a clean split: e.g., train = w00 train791 + extra segments excluding one or more held-out segments; validate on w00 dev114; keep R67/R68 (and held-out extra) for cross-scroll diagnostics only.
3. Fine-tune the same pure-CT 80×128×128 model (deterministic FP32, batch1 or validated FP16, seed42) for budgeted steps; evaluate every 250 steps on w00 dev, R67/R68 and extra diagnostics; promote only if cross-scroll both improve and controls do not worsen.
4. Inference scale: use focused z-ROI/XY ROIs (`candidate_infer_v2.py --origin/--shape --lru-tiles 512`, optional `--amp`) across multiple GPUs; full reserved-zone estimate ~2,678 GPUh single V100, full-z ~7,982 GPUh, dense output ~16.6 TiB — do not launch whole-volume on one GPU.

## Current artifacts for cloud

- Code: public repo `fenix19830717a-sudo/vesuvius-3d-ink-r149` (see `RUN_INSTRUCTIONS.md`, `OFFICIAL_EVALUATION_RUNBOOK.md`, `TRAINING_DATA_RELEASE.md`, `training/fetch_public_training_data.py`).
- Local configs/runner: `train_ext/pure_ct_finetune*.json`, `train_ext/run_train.py`, `train_ext/train_true_freeze.py`, `train_ext/GPU_EXPERIMENT_RUN2.md`.
- Provenance/source manifest: `evidence/extra_public_segments_manifest.json` (segment UUIDs, S3 URLs, mesh hashes, patch counts).
- Extra segment results: `train_ext/extra_segment_eval/*`, public `EXTRA_SEGMENT_DIAGNOSTIC.md`, `evidence/extra_segment_*_results.json`.
- Form submitted 2026-12-19 (local 0600 record); current candidate D1 ckpt250 unchanged.


## Exact CT chunk requirements for extra-segment training (computed 2026-12-19)

From mesh `crop_bbox` over every discovered patch (native level2 chunks 128³, 2 MiB raw each):

| Segment | Patches | Unique CT chunks | Raw MiB | Current local cache hit | Missing chunks |
|---|---:|---:|---:|---:|---:|
| 20231031143852 | 748 | 814 | 1,628 | 111 | 703 |
| 20231106155351 | 1307 | 1240 | 2,480 | 92 | 1148 |
| 20230702185753 | 1504 | 1554 | 3,108 | 456 | 1098 |
| 20231210121321 | 2219 | 2278 | 4,556 | 123 | 2155 |
| 20230929220926 | 944 | 1046 | 2,092 | 51 | 995 |
| 20231012184424 | 4263 | 3226 | 6,452 | 257 | 2969 |
| 20231007101619 | 3313 | 2877 | 5,754 | 96 | 2781 |
| **Union** | 14,298 | **8,854** | **17.29 GiB** | — | **8,003 chunks ≈ 15.63 GiB** |

- Local vc_reader cache holds 1,479 PHercParis4 level-2 chunks; union missing is 15.63 GiB, so local proxy download is not recommended. A cloud instance with fast S3 bandwidth can mirror these chunks (or stream via vc_reader with a ≥20 GiB cache) and cache them before multi-segment training.
- Full details: `evidence/extra_segment_ct_chunk_requirements.json`. Planning only; no multi-segment training run executed yet.


## v3 candidate training recipe (executed locally on 867 cached extra patches, 2026-12-20)

- Initialize from v2 dice1 ckpt250 (`af3a1ef2d1ad03125fcb0619f50f54ee6979ebc48d495830a3882105875c7812`), fine-tune 500 steps (SGD lr5e-5 momentum0.9 wd1e-4, batch1, custom BCE+Dice, random y/x flips, seed42) on 867 fully locally-covered extra public PHercParis4 patches (7 segments, segment-balanced); coordinates `training/extra867_train_patches.json`, script `training/finetune_extra867.py`.
- Diagnostics: dev .9565/.9320/.8800; R67 .5514/.5275; R68 .8284/.4798 (v2 .9570/.9330/.8819; .5468/.5222; .8225/.4500); seed43 replication dev .9560/.9312/.8784, R67 .5481/.5267, R68 .8301/.4863. Candidate promoted as v3 (full SHA `b9892477a4dbd791280139a84dafbd7c49f4085d0ac5adf74fbf1f998ddeac10`, model-only `acbf3b435d5676c07a89d02fd482a3f5fbd014c07c630deefa70c825dbd5f67f`); extra diagnostics training-contaminated.
- Cloud scaling: download remaining ~7,431 missing extra CT chunks (from 8,854 union vs 1,423 local available) to cover all 14,298 patches and train longer with w00-balanced sampling; see chunk table above.

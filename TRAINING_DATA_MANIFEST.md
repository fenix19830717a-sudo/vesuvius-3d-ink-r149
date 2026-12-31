# Training Data Manifest (Stage Candidate)

Machine-readable: `evidence/training_data_manifest.json` (all 791 train + 114 dev bounding boxes,
source 980 boxes, hashes, configs). This file summarizes.

## 1. Fine-tune data (this candidate)

| Item | Value |
|---|---|
| Volume | PHercParis4 |
| Segment | `w00_20231016151002` (`s1_090_surf`), `meta.json` sha256 `d4fedf76375dfc2af0d5a31dbdb385c4ce5834bee9c32a8b8360c2e373c6a8f1` |
| CT source | `s3://vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr/`, level 2 (2.4 um scan, downsample factor 4, nominal 9.6 um) |
| Labels | `<VESUVIUS_ROOT>/ink-dataset/phercparis4/w00_20231016151002/w00_20231016151002_{inklabels,supervision_mask}.zarr` (local, not redistributed) |
| Patch size | 80 x 128 x 128 voxels ZYX (level2) |
| Source patch index | 980 patches (all w00): SHA256 `8f7f67d8925cc52a1707a2702439af514dd9e8b2070d2a672c6aa6df0ca9aaa7`; bbox ranges z[9433,9513], y[896,5632], x[448,9728] level2 |
| Spatial split | x-center in [6500,7000) = dev 114 patches; train = center <6244 or >=7256 (791 patches); buffer 75 patches dropped; 0 x-interval intersections |
| Split file | original local split SHA256 `9d482a1042ce89c9ba0bf92af4f672cca5c09edff4aa4571f66725e6e65e8d10`; public sanitized copy `training/patches_spatial_split.sanitized.json` (path prefixes replaced; coordinates unchanged; SHA in `training/patches_spatial_split.meta.json`) |
| Exact coordinates | train 791 bboxes + dev 114 bboxes in `evidence/training_data_manifest.json`; all within ranges above |
| Training steps | 1000 iterations, batch 1, FP32, seed 42, SGD lr 1e-3, warmup 50, cosine; budget used 1017 s V100 |
| Selected weights (v4) | **v4** model-only `{'model': state_dict}` (shipped) SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`; full training checkpoint SHA256 `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56` (provenance only, not shipped). v4 = v3 (v2 dice1 ckpt250 + 500 steps on 867 extra public patches) further fine-tuned 1000 steps on all 14,298 extra public PHercParis4 patches (7 segments; `evidence/extra_public_segments_manifest.json`, sum 14,298) + 300 cached w00 train patches (50/50 balanced); see `evidence/v4_fullms_report.json`. Per-patch bbox JSON shipped only for the 867-patch v3 subset (`training/extra867_train_patches.json`). Historical v2 step 250 (`run_1k_dice1`): `b9892477a4dbd791280139a84dafbd7c49f4085d0ac5adf74fbf1f998ddeac10`; historical D1 full SHA `154ee73351b3d44bb4b7b58329dbbf3a95e75cf2019fc1f25cdb4fb377f5c7f5` |

## 2. Initial weights chain (`ckpt_012000.pth`)

- Path `<VESUVIUS_ROOT>/runs/ink_full3d/ckpt_012000.pth`, SHA256 `0232576978726e41b7e38963a6f855d0cc9f7254491589fb3692d36480129b7d`.
- Trained from random initialization (no pretrained backbone in config) with mode `full_3d_single_wrap`,
  2 input channels (CT + surface mask derived from w00 mesh), batch 8 FP16, lr 0.01, warmup 1000,
  seed 42, 20,000 planned iterations; checkpoint at step 11,999.
- Training dataset in source config: only PHercParis4 `w00_20231016151002` level 2, same 980-patch index
  (all 980 bboxes listed in `evidence/training_data_manifest.json` under `initial_weights.source_patch_bboxes_zyx`).
- Pure-CT adaptation: first conv input sliced to channel 0 (CT) producing `ckpt_012000_adapted.pth`
  SHA256 `f281da47aff409fd9ecde7e7a0bce32ec82fab0db8ae24ef6d6b1276cf4badff` (strict load 0 missing/0 unexpected).

## 3. Exclusions / not used in training

- GP13 reserved regions (highest-z third of each 8-9 um GP13 volume + any scan covering same physical
  region): **not used**; PHercParis4 is not a GP13 list volume; no cross-scan mapping to GP13 reserved
  regions was used (open item: cross-scan physical overlap general verification remains documented in
  provenance `official_clarification_draft.md`).
- PHerc0172 (project G1 DENY): not used.
- PHerc1447 / PHerc0306B mixed public case: not used.
- PHerc0800: engineering fixture only (candidate_infer real test), never training/evaluation claims.
- R67 PHerc0500P2 / R68 PHerc0841: dev diagnostics only, never training.
- No surface mask / geometry channel / mesh is used in the candidate inference or fine-tune input
  (`mode=full_3d`, in_channels=1).

## 4. License notes

- Code: MIT; documentation/data descriptions and candidate weights: CC BY-NC 4.0 (non-commercial
  allowed by 3D Ink Prize rule L433 footnote; confirm before public release).
- PHercParis4 CT, labels, supervision mask, and mesh are public Vesuvius Challenge open data
  (S3 paths and per-file SHA256 hashes in `TRAINING_DATA_RELEASE.md` and
  `evidence/public_training_data_hashes.json`; fetch script `training/fetch_public_training_data.py`).
- Upstream Villa code used to build/run the U-Net: MIT (see `vendor/villa/LICENSE` and `THIRD_PARTY_NOTICES.md`).


## 5. v3 multi-segment fine-tune data (added 2026-12-20)

- v3 candidate (`b9892477a4dbd791280139a84dafbd7c49f4085d0ac5adf74fbf1f998ddeac10`) initializes from v2 dice1 ckpt250 and is fine-tuned 500 steps (SGD lr5e-5 momentum0.9 wd1e-4, batch1, custom BCE+Dice, random y/x flips, seed42) on **867 extra public PHercParis4 patches** from 7 segments (public S3, bucket license CC BY-NC 4.0).
- Exact segment UUID, patch index and `Patch.bbox` coordinates for all 867 patches: `training/extra867_train_patches.json`; sanitized script `training/finetune_extra867.py`; local cache-building steps and CT chunk downloads documented in `training/CLOUD_MULTI_SEGMENT_PLAN.md`.
- Training data remain non-GP13 (PHercParis4) and exclude PHerc0172/PHerc1447/PHerc0306B/PHerc0800/R67/R68. Extra-segment exploratory diagnostics are training-contaminated for v3 and must not be used as model metrics; w00 dev/R67/R68 remain dev diagnostics.

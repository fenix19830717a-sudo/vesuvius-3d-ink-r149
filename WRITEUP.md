# 3D Ink Detection — Stage Candidate Method Write-up (R149)

> **Current submitted candidate update (2026-12-21, v4)** — public `weights/parts/` mirror the v4 candidate: v3 fine-tuned 1000 steps (SGD lr5e-5, custom BCE+Dice, random y/x flips, seed42) on all 14,298 extra public PHercParis4 patches (7 segments) + 300 cached w00 train patches (50/50 balanced; public CC BY-NC 4.0). Full checkpoint SHA256 `6d81b5c2aa0425eea766a7cf56373a662a2d2b7cd30868237bb598de6b60ee56`; model-only SHA256 `4c3b30747491516ec76bda150aeba66488424bb0b69ca5b7e0ad658eaceda833`. Diagnostics vs v3: w00 dev .95698/.93280/.88028 (recovered via w00-balancing); R67 .55470/.52975/.53078; R68 .83048/.49332/.71304; seed43 replication dev .95657/.93185, R67 .55357/.53036, R68 .83508/.49630. Paired bootstrap (both seeds): R68 AUROC significantly improved (seed42 +.0112 CI[+.0065,+.0173]; seed43 +.0192 CI[+.0112,+.0273]); dev/R67 not significantly changed. R67 (~.551) remains an unresolved bottleneck, invariant to data quantity and steps. Historical v3: full `b9892477a4dbd791280139a84dafbd7c49f4085d0ac5adf74fbf1f998ddeac10` / model-only `acbf3b435d5676c07a89d02fd482a3f5fbd014c07c630deefa70c825dbd5f67f`; v2 dice1 `af3a1ef2...` / `a4f5e92c...`; D1 `154ee733...`. The sections below document earlier D1/v2 dev diagnostics; no official/read-text claim.

## Method

Pure-CT single-channel 3D U-Net (`vesuvius_unet`, autoconfigured 6-stage encoder/decoder,
202.47M parameters, 80x128x128x1 input) adapted from a project-local dual-channel
`full_3d_single_wrap` checkpoint (`ckpt_012000.pth`, trained from random initialization on
PHercParis4 w00 only). The first convolution was sliced from 2 input channels to the CT channel
(`weight[:, 0:1]`, both `shared_encoder.stem.convs.0.conv.weight` and `.all_modules.0.weight`),
then fine-tuned in pure-CT `full_3d` mode for 1000 optimization steps:

- Data: PHercParis4 `w00_20231016151002`, level 2 nominal 9.6 um (2.4 um scan / downsample 4).
  Original 980-patch index split spatially along X-center (level2 voxels): train 791 patches
  (center < 6244 or >= 7256), dev holdout 114 patches (center in [6500,7000)), buffer 75 patches
  excluded; zero x-interval intersections between train/dev (see `TRAINING_DATA_MANIFEST.md`).
- Hyperparameters: seed 42, batch 1, FP32 (accelerate `mixed_precision=no`), SGD momentum 0.9,
  weight decay 1e-4, lr 1e-3 cosine warmup 50, loss `LabelSmoothedDCAndBCELoss` (BCE 1.0 + Dice 0.25),
  `label_projection_half_thickness=8`, `background_projection_half_thickness=8`, deterministic
  cuDNN off/TF32 off. 1000 iterations finished in 1017 s on one V100-32GB; peak allocated
  12297.98 MiB; gradient health 1000/1000 steps with no non-finite events.
- Selected checkpoint (historical D1 line, superseded by the v4 banner above): step 250 (SHA256 `154ee733...`);
  step 500/750/1000 kept in `../train_ext/run_1k/`.

## Inference contract compliance

- Each forward takes one native 3D CT crop of shape 80x128x128 voxels: at 9.6 um this is
  0.768 x 1.229 x 1.229 mm, at 8.64 um 0.691 x 1.106 x 1.106 mm, at 9.362 um 0.749 x 1.198 x 1.198 mm;
  all sides <= 2.5 mm. No crop is larger than 2.5 mm in any dimension.
- Only voxels inside the current crop are used. `robust_mad` normalization (p1/p99 clip, median/MAD,
  scale 1.4826*MAD, training fallbacks) is computed from the crop itself; no mesh, segmentation,
  surface channel, or external geometry is read. No external second channel.
- Overlapping adjacent crops (stride 40/64/64 native voxels, 50% overlap in y/x, 50% in z) are
  combined only by a fixed separable Hann window weighted average (simple blending allowed by
  official rule Exception 2). Same weights and settings apply to every volume; no per-scroll tuning.
- Output `code.zarr/0`: Zarr v2 uint8, chunks 32^3, compressor null, global shape = full native
  input volume shape; only 32-aligned blocks intersecting the requested `--z-range` or
  `--origin/--shape` ROI are written (sparse native-grid z-ROI); missing/outside chunks = 0
  (no prediction). Encoding: `clip(floor(10*logit)+128, 1, 255)`; 0 reserved for no prediction.
  `.zattrs` records voxel_size_um, ROI, block_box, checkpoint SHA, encoding and native index mapping.
- `--resume/--repair` verify per-block chunk SHA256 and parameter hash; mismatches/corruption fail closed.

## Evidence — DEV DIAGNOSTICS ONLY (not official/gold/read-text)

### 1) PHercParis4 w00 spatial dev holdout (114 patches, 6,821,934 supervision voxels; 2,500,537 pos / 4,321,397 neg)

Deterministic FP32, cuDNN disabled, TF32 off, batch 1; data cache SHA `25d803ab...`.
Metrics are pooled voxel AUROC/AUPRC, balanced accuracy at logit>=0, and per-patch macro AUROC.
Paired per-patch bootstrap (2000 resamples, seed 42) vs adapted baseline:

| Checkpoint | Pooled AUROC | Pooled AUPRC | Balanced Acc | Macro AUROC | Per-patch AUROC diff vs base [95% CI] | Pos patches |
|---|---:|---:|---:|---:|---|---:|
| baseline `ckpt_012000_adapted` (f281da47) | 0.908982 | 0.851736 | 0.834164 | 0.905050 | — | — |
| `ckpt_000250` (historical D1; 154ee733) | **0.957322** | **0.933511** | 0.884375 | 0.941631 | **AUROC +0.0366 [+0.0176,+0.0572]; AUPRC +0.0490 [+0.0217,+0.0757]** | 73/110 |
| `ckpt_000500` (64c32af0) | 0.961869 | 0.941393 | 0.892548 | 0.950389 | AUROC +0.0453 [+0.0266,+0.0652]; AUPRC +0.0594 [+0.0319,+0.0862] | 83/110 |
| `ckpt_000750` (e54b8ca5) | 0.962617 | 0.942784 | 0.892776 | 0.951909 | AUROC +0.0469 [+0.0287,+0.0668]; AUPRC +0.0612 [+0.0342,+0.0879] | 81/110 |
| `ckpt_001000` (f64aaa2e) | 0.962944 | 0.943194 | 0.893277 | 0.952203 | AUROC +0.0472 [+0.0290,+0.0672]; AUPRC +0.0612 [+0.0343,+0.0876] | 82/110 |

Negative controls (pooled; baseline -> ckpt250):
- depth-shift z37: 0.6609 -> **0.7130** (rose; gap real-minus-control 0.2481 -> 0.2443, slightly narrower);
- label permutation: 0.5004 -> 0.5003; random logit permutation: 0.5002 -> 0.5000.
AUPRC also improves strongly (pooled 0.8517->0.9335; per-patch +0.0490 CI[+0.0217,+0.0757]).
Interpretation: AUROC/BA/AUPRC/macro all improve in paired analysis, but the depth-shift negative
control rises alongside (0.661->0.713; gap real-minus-control narrows 0.248->0.244), and the
spatial dev is same-scroll with pretraining exposure; promising but not a fully clean
held-out-sealed Gate-2 pass. No D2 geometry arm was run.

### 2) Cross-scroll DEV diagnostics (candidate 80x128x128 native crop, robust_mad; surface point labels)

| Dataset (role) | Checkpoint | Pooled AUROC | Pooled AUPRC | Balanced Acc | Macro AUROC | 2-class crops / >0.5 |
|---|---|---:|---:|---:|---:|---:|
| R67 PHerc0500P2 (official open labels mapped to 3D points; non-blind mixed dev) | baseline | 0.5150 | 0.4829 | 0.4991 | 0.5220 | 30 / 18 |
| | ckpt250 | **0.5464** | **0.5141** | **0.5192** | **0.5747** | 30 / 18 |
| | ckpt500 | 0.5305 | 0.5094 | 0.5114 | 0.5647 | 30 / 20 |
| | ckpt1000 | 0.5310 | 0.5094 | 0.5021 | 0.5596 | 30 / 20 |
| R68 PHerc0841 w00 (label-blind geometry selected; provenance gate FAILED; exploratory dev only) | baseline | 0.7256 | 0.2913 | 0.6422 | 0.5564 | 7 / 5 |
| | ckpt250 | **0.8182** | **0.4301** | **0.7035** | 0.6451 | 7 / 6 |
| | ckpt500 | 0.8126 | 0.4121 | 0.6989 | **0.6535** | 7 / 5 |
| | ckpt1000 | 0.8142 | 0.4126 | 0.6974 | 0.6181 | 7 / 5 |

R67 paired per-crop AUROC diff ckpt250-baseline +0.0527, 95% CI [-0.0014,+0.1100], 17/30 positive;
AUPRC diff +0.0506, 95% CI [-0.0050,+0.1095], 18/30 positive. R68 paired two-class crops (7):
AUROC diff +0.0887, 95% CI [-0.0300,+0.2128], 5/7 positive; AUPRC diff +0.0841,
95% CI [-0.0077,+0.2090] (per-metric bootstrap seed 42, 2000 resamples). Pooled/macro metrics improve for every candidate checkpoint on both
diagnostics, but per-crop CIs cross zero given the small dev crop counts. These are dev-only tests,
not independent reserved-region or papyrology results. R67/R68 were never used for training.

Seed-43 replication (same data/split/config; 1169.3 s, 1000/1000 health): dev AUROC/AUPRC
0.9607/0.9378 at ckpt250, 0.9631/0.9427 at ckpt500, peak 0.9648/0.9453 at ckpt750, 0.9646/0.9450
at ckpt1000; cross-scroll ckpt250 R67 0.5222/0.5014 (macro 0.5462), R68 0.8245/0.4595 (macro
0.6611). Direction replicates; depth-shift control still rises (0.716->0.722).

### 3) Inference script V100 test (real development fixture PHerc0800, engineering only, not training)

`round9/fixture_zarr0800x23` native 128^3, ROI origin(0,0,0) shape(80,128,128), native spacing 8.64 um:
3 native tiles forwarded, 48 sparse blocks written, `complete=true`, output global shape 128^3,
`.stream-meta` chunk/codes hashes verified, elapsed 2.19 s after startup, codes range 34..214
(mean 112.18 nonzero, 1,572,864 covered voxels). PHerc0800 is a GP13 scroll and is used only as an
engineering fixture, never for training/evaluation claims. CPU mock tests cover resume/corrupt/repair/
param mismatch/z-range/>2.5mm rejection.

## Reproducibility and files

- Configs/split/logs/evals in `evidence/`; `pure_ct_finetune.json`, `patches_spatial_split.json`
  (SHA `9d482a10...`), `training_data_manifest.json`.
- Source checkpoint `ckpt_012000.pth` SHA `02325769...`; adapted pure-CT ckpt `f281da47...`.
- Seed-43 replication run and additional checkpoints are kept in `../train_ext/run_1k_s43/` (completed; see
  `SUBMISSION_STAGE_STATUS.md` and `evidence/*s43*`).
- D2 geometry-auxiliary arm was not part of this stage package selection; a separate training run is in progress outside this package and will be reported separately. No claim of readable letters, official attainment, or gold.

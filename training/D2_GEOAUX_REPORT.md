# D2 Geometry-Auxiliary Two-Arm Ablation (R149, 2026-12-19)

## Setup
- Same data/split/seed/budget as D1 pure-CT run: PHercParis4 w00 level2; train 791 / dev 114 / buffer 75
  (`patches_spatial_split.json` SHA `9d482a10...`); 1000 steps, batch 1, FP32, cuDNN off/TF32 off,
  SGD lr 1e-3 warmup 50 cosine, seed 42, initial weights `train2/pilot/ckpt_012000_adapted.pth`.
- D2 network: same pure-CT input `in_channels=1`; additional training-only `surface` head sharing the
  encoder/decoder, supervised by `surface_mask` (normalized distance-to-surface [0,1]) from the
  `full_3d_single_wrap` dataset; loss = LabelSmoothedDCAndBCELoss + 0.1 * BCEWithLogits(surface,
  pos_weight=10). Auxiliary head stripped for deployment (`export_ink_only.py`, strict load 0/0).
- Training: `train_geoaux.py` / `pure_ct_geoaux.json`; 1000 steps in 996.1 s V100, peak 12315.55 MiB,
  no non-finite losses/grads; checkpoints 250/500/750/1000 saved + ink-only exports.

## Results (DEV DIAGNOSTICS ONLY; no official/gold/read-text claim)

### w00 spatial dev holdout (114 patches; baseline -> D1 vs D2)
| checkpoint | arm | AUROC | AUPRC | BA | macro AUROC | depth-shift z37 ctrl |
|---|---|---:|---:|---:|---:|---:|
| baseline ckpt_012000_adapted | — | 0.908982 | 0.851736 | 0.834164 | 0.905050 | 0.6609 |
| 250 | D1 pure CT | 0.957322 | 0.933511 | 0.884375 | 0.941631 | 0.7130 |
| 250 | D2 +geoaux | **0.958026** | **0.936956** | **0.887320** | **0.947747** | **0.7010** |
| 500 | D1 pure CT | 0.961869 | 0.941393 | 0.892548 | 0.950389 | 0.7237 |
| 500 | D2 +geoaux | **0.962035** | **0.942642** | **0.893097** | **0.952605** | **0.7124** |
| 750 | D1 pure CT | **0.962617** | **0.942784** | 0.892776 | 0.951909 | 0.7227 |
| 750 | D2 +geoaux | 0.962285 | 0.942700 | **0.893044** | **0.953716** | **0.7161** |
| 1000 | D1 pure CT | **0.962944** | **0.943194** | 0.893277 | 0.952203 | 0.7227 |
| 1000 | D2 +geoaux | 0.962599 | 0.943113 | **0.893458** | **0.954027** | **0.7159** |

### Cross-scroll dev diagnostics (candidate native crop protocol; R67/R68 not used in training)
| arm/checkpoint | R67 AUROC / AUPRC / BA / macro | R68 AUROC / AUPRC / BA / macro |
|---|---|---|
| baseline | 0.5150 / 0.4829 / 0.4991 / 0.5220 | 0.7256 / 0.2913 / 0.6422 / 0.5564 |
| D1 250 (stage selected) | **0.5464 / 0.5141 / 0.5192 / 0.5747** | **0.8182 / 0.4301 / 0.7035 / 0.6451** |
| D2 250 | 0.5395 / 0.5064 / 0.5121 / 0.5673 | 0.8050 / 0.3934 / 0.6995 / 0.6230 |
| D2 500 | 0.5289 / 0.5022 / 0.4937 / 0.5461 | 0.8123 / 0.3981 / 0.7084 / 0.6473 |
| D2 750 | 0.5370 / 0.5112 / 0.4994 / 0.5591 | 0.8161 / 0.4209 / 0.7075 / **0.6847** |
| D2 1000 | 0.5377 / 0.5117 / 0.4980 / 0.5594 | 0.8146 / 0.4202 / 0.7059 / 0.6814 |

## Interpretation / Gate decision
- D2 improves w00 dev slightly over D1 at matching steps (largest at 250: AUROC +0.0007, AUPRC +0.0034,
  BA +0.0029, macro +0.0061) and consistently lowers the depth-shift negative control by ~0.007–0.012
  (better control, still >0.5). This supports the audit hypothesis that geometry supervision helps
  single-layer localization modestly.
- Cross-scroll dev does **not** show a clear D2 gain: D1 ckpt250 remains best on R67 AUROC/AUPRC/macro
  and R68 AUROC/AUPRC; D2 ckpt750 has the best R68 macro AUROC (0.6847) but lower R68 AUPRC (0.4209 vs
  0.4301) and lower R67 all metrics. All D2 checkpoints still beat the baseline clearly.
- Decision: **do not replace the frozen stage candidate** (`submission_stage_20261219`, D1 ckpt250,
  SHA `154ee733...`, package SHA256SUMS `8bbd149a...`). Keep D2 as an ablation/engineering result;
  geometry auxiliary is training-only and inference remains pure CT, no external mesh/channel.
- Caveats: same-scroll dev pretraining exposure; R67 non-blind mixed-label dev; R68 provenance gate
  failed exploratory dev only; 7 two-class R68 crops; no read-text/papyrology/reserved evaluation.

## Files
- `run_geoaux_1k/{train.log, train_summary.json, losses.json, ckpt_000{250,500,750,1000}.pth,
  ckpt_*_ink.pth, time.log, gradient_health…}`; `run_geoaux_1k_gpu_before/after.csv`.
- `pure_ct_geoaux.json`, `train_geoaux.py`, `export_ink_only.py`.
- `dev_eval_geoaux_{250,500,750,1000}.json/.log`; `/tmp/r67_geoaux_*_eval_v2.json`,
  `/tmp/r68_geoaux_*_eval_v2.json` (copied to `d2_evidence/` by packaging step).

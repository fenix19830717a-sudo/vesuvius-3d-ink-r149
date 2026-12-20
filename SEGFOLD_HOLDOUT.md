# Segment-Level Hold-Out Control (2026-12-20, two folds)

## Purpose

Provide a **clean, uncontaminated** cross-segment generalization estimate for the
multi-segment fine-tune direction. Earlier extra-segment diagnostics were invalid as
hold-outs because the same segments appeared in both training and evaluation. This
experiment excludes one whole segment from training and evaluates on it, in two
independent folds with different held-out segments.

## Protocol (both folds)

- Held-out segment: one whole segment excluded from training (fold1 `20230702185753`,
  fold2 `20231012184424`).
- Train: the other 6 public PHercParis4 segments, cached patches.
- Start: v2 dice1 ckpt250 (pure-CT single-channel 3D U-Net, 80×128×128).
- Optimizer: SGD lr5e-5, momentum 0.9, weight_decay 1e-4, batch 1, 500 steps, seed 42.
- Loss: custom BCE + Dice over supervision mask; random y/x flips.
- Metric: voxel-level AUROC / average precision (AP) / balanced accuracy (BA) within the
  supervision mask, reported per-patch-mean and pooled (subsampled to 5M voxels).

## Results (pooled AUROC / AP / BA)

| fold / held-out | v2 baseline | ft250 | ft500 | Δ ft500 |
|---|---|---|---|---|
| 1 `20230702185753` (n=396) | .8705 / .8395 / .7954 | .8725 / .8418 / .7971 | .8736 / .8432 / .7978 | +.0031 / +.0037 / +.0023 |
| 2 `20231012184424` (n=282) | .7590 / .7130 / .6924 | .7614 / .7161 / .6955 | .7641 / .7193 / .6984 | +.0051 / +.0063 / +.0060 |

Per-patch mean is similarly monotonic (baseline → ft250 → ft500) on every metric in both folds.

## Interpretation

1. The v2 model **generalizes to unseen segments** of the same scroll (pooled AUROC .87 and
   .76 on the two folds) — it is not memorized to w00.
2. Multi-segment fine-tuning gives a **small but consistent positive** cross-segment gain on
   **both independent held-out segments**, monotonic over training steps — a replicated,
   uncontaminated generalization signal consistent with the R67/R68 cross-scroll direction.
3. This supports pursuing full 14,298-patch training on cloud, but the effect is incremental,
   not transformative — it does not by itself approach the papyrology-based winning bar.

## Data / compliance

- No reserved-region, PHerc0172, PHerc1447, or PHerc0306B data. Internal diagnostic only —
  not an official attainment or read-text claim.
- Evidence: `evidence/segfold_holdout_evidence.json`.
- Local training script: `train_ext/run_segfold_holdout/segfold_holdout.py` (differs from
  `training/finetune_extra867.py` only in the segment-level train/hold-out split and the
  held-out eval loop).

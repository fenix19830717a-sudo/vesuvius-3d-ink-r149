# E1 — Reframing the surface task as 3D sheet segmentation (2026-12-31)

Status: **development evidence only**. This document records a problem-form decision and the
diagnostics that support it. It is not an official attainment claim, it contains no read-text
result, and no sheet-segmentation model has been trained yet — the surface self-gate below is
**not met**. It is separate from the R149 ink candidate weights.

Upstream context: `SURFACE_HEIGHTFIELD_DEV.md` (height-field regression DEV evidence, 2026-12-26)
reported that a direct height regression cleared the self-gate on R67 (within-3 0.8295, MAE 2.458
vox) and failed on R68 (within-3 0.4362, MAE 6.269 vox). This document explains why that form of
the problem cannot be carried further, and what the correct form is.

## 1. The reframing

The previous working form was: regress a per-column ink height inside an **absolute z frame**
(`hreg`, run4). Three diagnostics (diag45/46/47 below) show that form is wrong on two independent
grounds:

1. the absolute-z frame does not exist — every scroll puts its ink layer at a different z, and the
   spread inside the pool is larger than the height range being predicted (diag45);
2. the evaluation target is *by construction* a function of the sheet mask — it can be rebuilt from
   `surface_mask` to within 0.17–0.23 vox (diag47), so a height-regression objective is asking a
   network to relearn an average that a mask plus one axis convention already determines.

The correct form is therefore **3D sheet (papyrus surface) segmentation**:

    image (80,128,128) uint8  ->  surface_mask (80,128,128) uint8

with the height field obtained *afterwards* by decoding the predicted mask along `height_axis`
(weighted mean coordinate per plane cell, i.e. soft-argmax, so empty cells are interpolated rather
than clipped). The supervised pool already ships that exact pair of arrays, in the same schema as
the evaluation NPZ, so this is a same-distribution 3D segmentation task and not a new data pipeline.

## 2. Data

Training pool (public labels, one schema across pool and evaluation):

- 2,487 patches over 13 scrolls, fields: `image (80,128,128) uint8`, `surface_mask`,
  `height_axis int8`, `height_plane_axes_zyx (2,)`, `height_map`, `height_valid`,
  `height_spread`, `node_points_zyx`, `node_normals_zyx`, `meta_json`.
- Evaluation (read-only: no training, no fine-tuning, no distillation, no threshold tuning):
  R67 30 crops and R68 30 crops.
- Pool admission check before any run: neither evaluation scroll may appear in the pool manifest
  (currently 0 hits for both).

## 3. Evidence

All numbers below are from the diagnostic scripts named in the table; every script is
self-contained, prints JSON, and needs only numpy (diag45/46/47 read NPZ directly).

| id | what it tests | result |
|---|---|---|
| diag43 | is a label-free lamina trough usable as a *relative* reference frame? | layer-index aliasing: only 11/34 patches (32%) have a tracked sheet within 2 vox of the ink centroid, worst deviation 64.5 vox -> relative-lamina target not usable |
| diag44 | can recto/verso be disambiguated by two seeds? | both seeds converge to the same ridge (`face_gap`=0, output NaN) -> recto/verso disambiguation does not hold |
| diag45 | is the ink layer at the same absolute z across scrolls? | **no.** per-scroll median ink z 23.75–55.0 (spread 31.25 vox) over 5 scrolls, patch-level median std 23.7–35.3 vox |
| diag46 | what does the eval target look like, and what does an image-free predictor score? | R67: 30 crops / 76,274 cells, within-3 **0.5320**, MAE **3.398** for a crop-centre constant; GT height mean 62.7 vox, sd 4.1; height axis `y` in 29/30 crops. R68: 30 crops / 28,016 cells, within-3 **0.2777**, MAE **6.460**; GT height mean 62.6 vox, sd 7.4; axis mixed (`x` 15, `y` 14) -> stronger sheet tilt |
| diag47 | does `surface_mask` -> `height_map` reproduce the GT target? | **yes, exactly.** R67 5 crops / 11,687 cells MAE **0.230**, within-1 **1.000**, max err 0.500; R68 5 crops / 3,901 cells MAE **0.221**, within-1 1.000, max err 0.511; atlas pool 5+5 crops / 51,103 and 50,990 cells MAE **0.170 / 0.168**, within-1 1.000, coverage of `height_valid` cells 99.8% / 99.6% |

For comparison, the height-regression arm (`hreg_run4`) scored R67 within-3 0.8295 / MAE 2.34 vox
and R68 0.4362 / 6.31 vox. Against the image-free constant baseline that is +0.30 (R67) and +0.16
(R68) of within-3, i.e. the regression arm mostly learned R67's geometry prior and did not read the
sheet. Both baselines must be reported side by side with any future sheet-segmentation result.

Reading of diag45 together with diag46: the R67 constant baseline is already 0.53 *because* R67 is
an almost single-axis sheet sitting near the middle of the crop; R68 is the discriminating scroll
(mixed axis, tilted sheet, constant baseline 0.28). Any future gate must therefore pass on R68 first.

## 4. Evaluation protocol (to be implemented verbatim)

1. Predict a `surface_mask` probability volume.
2. Decode along the crop's `height_axis` per plane cell: weighted mean coordinate (soft-argmax);
   cells with no prediction are filled by nearest/smoothed interpolation, never clipped to the crop
   boundary.
3. Compare `|pred - height_map|` **only** on cells where `height_valid` is true:
   `within-3` = fraction within 3 vox, `MAE` = mean absolute error; report per scroll (R67, R68)
   and in aggregate.
4. Run the self-check baseline first: the **GT mask** through the same decode path must reproduce
   within-1 ~= 1.000 and MAE ~= 0.2 (diag47 already establishes this; re-running it is the
   precondition for trusting any model number).
5. Every report carries the constant baselines (R67 0.5320 / 3.398, R68 0.2777 / 6.460) and
   `hreg_run4` (R67 0.8295 / 2.34, R68 0.4362 / 6.31) alongside the new numbers.

## 5. Gate

Unchanged and currently **unmet**: a sheet-segmentation result counts as passing only if
**both** R67 and R68 reach `within-3 >= 0.65` **and** `MAE <= 3.0` vox. A scroll that misses is
recorded as FAIL, and the retry changes exactly one variable (resolution / patch budget / loss /
3D context) — the same request is not resubmitted unchanged.

## 6. Boundaries

- crop <= 2.5 mm; only voxels inside the crop; no external mesh, no second image channel.
- The reserved highest-z region of GP13 must not be trained on; reserved-volume use stays
  read/score-restricted as recorded in `COMPLIANCE_MATRIX.md` and `OFFICIAL_EVALUATION_RUNBOOK.md`.
- R67/R68 are evaluation-only: never in training, fine-tuning, distillation or threshold selection.
- No frozen release artefact is modified by this line of work; no submission form is filed from it.

## 7. Reproducing the diagnostics

Scripts (numpy only, paths configured at the top of each file, output printed as JSON):

| script | purpose |
|---|---|
| `diag45_ink_z_frame.py` | per-scroll / per-patch median ink z, and the pool spread |
| `diag46_eval_target.py` | per-crop height axis, GT height stats, crop-centre and crop-mean constant baselines |
| `diag47_mask_to_height.py` | `surface_mask` -> `height_map` reconstruction on eval crops and pool crops |

```bash
python3 diag45_ink_z_frame.py   # -> per-scroll median z + patch-level std
python3 diag46_eval_target.py   # -> constant baselines per scroll
python3 diag47_mask_to_height.py  # -> mask->height MAE / within-1, coverage
```

Machine-readable summary of the same numbers: `evidence/e1_reframing.json`.

## 8. What this does not show

- It does not show that a sheet head reaches the gate. diag47 proves the *target* is expressible by
  a mask; it says nothing about a network's ability to predict that mask from CT.
- It does not show any ink, letter or text is read from any scroll.
- It does not change the status of the R149 ink candidate or of any frozen release artefact.

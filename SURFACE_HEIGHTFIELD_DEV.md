# Surface Height-Field Regression — DEV evidence (2026-12-26)

Status: **development evidence only**. This is not an official attainment claim, not a submitted
result, and not part of the R149 ink-model candidate weights. It documents a separate
surface-prediction experiment carried out on the public Vesuvius CT/label release.

## Why surface prediction

The shipped R149 candidate is an **ink** model: it maps CT voxels to ink probability. The
3D Ink / Grand Prize reading path additionally needs a *surface* (papyrus sheet geometry)
intermediate before flattening and letter detection. The candidate package contains no
surface model, so this document reports what a surface head can and cannot do with the
published label format.

## Finding 1 — the label format is a height field, and it is fully admissible

Each labelled crop ships `height_map` plus `height_axis`. Axis usage over the release:
`y` 43 crops, `x` 15, `z` 2 — i.e. the sheet is (almost always) parameterised by a
per-cell height along one axis, not by a per-column voxel set.

Reconstructing the point set directly from `height_map`/`height_axis` reproduces the ground
truth exactly (`within-3` = 1.000, `MAE` = 0.25 vox on both R67 and R68). So the labels
themselves clear the self-gate with room to spare; any failure below is a model-form
failure, not a label failure.

## Finding 2 — a 2D-feature head cannot represent z

The inherited surface head was `Conv2d(64 -> 80, 1x1)`: the z axis is collapsed by the
stem (softmax pooling + amax) before the head, so all 80 z-logits are a function of 2D
features only (`val_mask_dice` 0.061). Two controls confirm the ceiling:

- a per-column argmax that ignores the image entirely, using only the training-set mean
  mask, already reaches `within-3` 0.5297 — **above** the model's 0.4914;
- forcing the "one z per column" output form caps `within-3` at 0.514 on R67 and 0.648
  on R68 no matter how the network is trained.

## Finding 3 — height-field regression fixes R67

Replacing the voxel-classification head with a direct regression target (predict the height
along `height_axis` per cell, decode to a point) removes the representation ceiling.
Training pool: public labelled crops, with two further held-out scrolls excluded per
`TRAINING_DATA_MANIFEST.md`. The pool is a 13-scroll public surface dataset and
**contains neither evaluation scroll** (checked against the pool manifest), so every number
below is on unseen scrolls. Numbers are on 30 dev crops per scroll, EMA weights, gate =
`within-3 >= 0.65` and `height MAE <= 3.0 vox`.

| Run | Steps / budget | R67 within-3 | R67 MAE | R68 within-3 | R68 MAE | R67 gate |
|---|---|---:|---:|---:|---:|---|
| baseline (inherited head, ckpt step5000 EMA) | — | 0.3532 | 8.25 | 0.2219 | 11.37 | fail |
| `hreg_run2` | 5,000 steps, pool 400, lr 5e-4, 567 s | **0.7875** | **2.836** | 0.4511 | 6.762 | **pass** |
| `hreg_run4` | 9,000 steps, pool 900, sizes {80,128}, lr 6e-4, 1,058 s | **0.8295** | **2.458** | 0.4362 | 6.269 | **pass** |
| `hreg_run5_aug` | 5,000 steps, pool 900, sizes {80,128}, lr 6e-4, + intensity/contrast jitter & noise, 553 s | 0.7869 | 2.802 | 0.4106 | 6.306 | pass (R67 only) |

Aggregate (both scrolls) `within-3`: 0.2981 baseline -> 0.6193 run2 -> 0.6329 run4 -> 0.5987 run5 (aug).
Per-column `height_within_3` for run4: 0.677 (R67) / 0.294 (R68).

R67 improvement versus the inherited head: `within-3` x2.35, `MAE` / 3.36.

## Finding 4 — R68 does not follow, and more budget does not help

Going run2 -> run4 (pool 400 -> 900, steps 5,000 -> 9,000) moved R67 up (+0.042 within-3,
-0.378 MAE) but R68 **down** (-0.015 within-3, -0.493 MAE). R68 sits at ~0.44 within-3
under both budgets, far below the 0.65 gate.

A provenance check matters here: the training
pool is a 13-scroll public surface dataset, and **neither evaluation scroll appears in it**
(verified against the pool manifest - 0 crop matches for the two evaluation scrolls). So R67
is an unseen-scroll result, not a same-scroll fit: the model does transfer to one scroll it
has never seen.

Interpretation of R68: the failure is therefore **scroll-dependent domain shift**, not a
total absence of generalisation and not a compute ceiling. Spending more steps on the same
mixture does not help (run2 -> run4 moved the wrong way). The next experiment is
leave-one-scroll-out training with explicit domain augmentation; it is not done, and the
R67 result must not be quoted as if it held on R68.

An axis-controlled check rules out a decoding/axis bug as the explanation: splitting the
evaluation crops by height_axis gives R67 y-axis 0.849 within-3 (n=29) against R68 y-axis
0.421 (n=14) and R68 z-axis 0.456 (n=15). On the same height axis the two scrolls differ by
about 0.43 within-3, so the gap follows the scroll, not the parameterisation. R68 is also
nearly flat across axes (0.42-0.46), which is what a scroll-level appearance shift looks like.

**Intensity/contrast augmentation does not close the gap.** A 5,000-step run with random
gain/shift jitter and additive noise (run5) reached R67 0.7869 / 2.802 (gate pass) but R68
0.4106 / 6.306 and aggregate 0.5987 — worse than run4 on every metric, including R67. So the
residual R68 gap is not simple global intensity or contrast: photometric augmentation with
the same architecture and budget moves the result the wrong way, and the earlier budget
increase did too. What is left to test is structural (sheet topology / fibre texture) or
label-quality difference between the two scrolls, and per-scroll normalisation ablations —
none of that is done here.

## Reproduction

Clean pool (held-out scrolls excluded, as in the manifest):

```bash
unset LD_LIBRARY_PATH CUDA_HOME
export USE_CUDNN=0 OMP_NUM_THREADS=8
/mnt/win/vesuvius/.venv/bin/python train_surface_hreg.py \\
  --include-dirs <public label dirs> \\
  --out-dir hreg_run4 --steps 9000 --lr 6e-4 --batch-size 2 \\
  --sizes 80,128 --max-items 900 --save-every 250

/mnt/win/vesuvius/.venv/bin/python eval_hreg.py \\
  --ckpt hreg_run4/atlas_surface_hreg_s20261226_09000.pt \\
  --out hreg_run4_eval_9000.json --state ema
```

`--sizes` filters crops by `height_map.shape[0]`; restricting to a single size leaves too
few crops (13 at S=128), which is why the accepted runs mix 80 and 128.

## Boundaries

- DEV evidence on public labelled crops; no reserved-region reading, no letter detection,
  no whole-volume run, no official evaluation.
- Training used a 13-scroll public surface dataset; the two evaluation scrolls are absent
  from it (manifest-verified), and two further held-out scrolls were excluded from training.
- The R149 ink candidate weights and the public inference contract are unaffected by this
  experiment.

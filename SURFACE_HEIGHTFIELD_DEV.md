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

## Third scroll (w00, École 2.4 µm source) — added 2026-12-26

To test whether the two evaluation scrolls were a lucky sample, a third scroll was built
from the public volume `20260411134726-2.400um-0.2m-78keV-masked` (PHerc. Paris 4, w00):
8 crops of 128x128 at the 9.36 µm level-2 grid, 80-slice slabs centred on the mesh surface,
GT height field from the released mesh (valid pixels only, |h-40| <= 40 voxel filter).
Decode-ceiling control on the same crops (GT height field pushed through the official decode
path) returns within-3 = **1.0000**, so the crop geometry and the decode path are correct and
the numbers below measure the model, not the harness.

| scroll | volume | crops | within-3 | height MAE (vox) | within-1 |
|---|---|---|---|---|---|
| PHerc. 0500P2 (r67) | 20250820143440 9.36 µm | 30 | 0.8295 | 2.46 | 0.4027 |
| PHerc. 0841B (r68) | 20250820143440 9.36 µm | 30 | 0.4362 | 6.27 | 0.1718 |
| w00 (Paris 4) | 20260411134726 2.40 µm -> 9.36 µm | 8 | **0.1512** | **19.93** | 0.0539 |

Reading: the height-field head is correct on one scroll and collapses on the next two.
Cross-scroll spread (0.83 -> 0.44 -> 0.15) is larger than the gain of any training change we
measured (photometric augmentation: -0.04 aggregate; 2x budget: -0.015 on the weak scroll).
On this evidence the surface branch is **not scroll-robust** and cannot support a claim of
measurable reading impact; it stays DEV-only, as stated below.

Auxiliary observation on the same scroll: five 256x256 level-2 windows around a surface
point (centre / N / S / W / E) all show low-frequency blobs with gradient 2.1-3.8 and no
letter-like strokes, i.e. the local ink model produces no glyphs on this scan domain either.

## Cross-scroll hypothesis elimination (runs 5-7) — added 2026-12-26

Four candidate explanations for the cross-scroll collapse were tested and closed. All runs use
the same architecture, loss and evaluation script; only the named factor changes.

| run | change under test | r67 (w3 / MAE) | r68 (w3 / MAE) | w00 (w3 / MAE) |
|---|---|---|---|---|
| run4 | baseline, per-crop median/MAD, 9000 steps | 0.8295 / 2.458 | 0.4362 / 6.269 | 0.1512 / 19.739 |
| run5 | photometric augmentation (mul +/-25%, add +/-0.25, noise 0.05) | 0.7869 / 2.802 | 0.4106 / 6.306 | not run |
| run6 | w00 mixed into the 13-scroll pool at 30%, 6000 steps | 0.8340 / 2.599 | 0.4328 / 7.142 | 0.2759 (in-domain) / 19.007 |
| run7 | per-crop p1/p99 normalisation, init from run4 EMA, 5000 steps, 799 s | 0.8377 / 2.324 | 0.4322 / 6.203 | 0.1542 / 20.137 |
| run7_scratch | same normalisation, random init, 853 s | 0.8017 / 2.642 | 0.4399 / 6.121 | 0.1287 / 18.976 |

Closed hypotheses and why:

1. **Data volume** — doubling the step budget moved the weak scroll by -0.015; mixing the target
   scroll in raises only the in-domain number (0.1512 -> 0.2759 on w00 itself) and moves r68 by
   -0.003. Not a budget problem.
2. **Photometric/contrast augmentation** — run5 loses 0.04 on r67 and does not help r68.
3. **Label misalignment** — an offset sweep re-measured contrast within +/-24 voxels of the label:
   every scroll has a strong intensity ridge 5-15 voxels away (atlas 54.0 at 0.0, r67 57.3 at +10.0,
   r68 71.4 at -4.5, w00 41.8 at +8.5). A +/-6-voxel probe had reported near-zero contrast, which
   was a measurement artefact. Feeding a constant offset to the model (same weights) peaks at the
   zero offset for every scroll, so the problem is not a global geometric shift either.
4. **Input intensity distribution / normalisation** — run7 aligns the marginal distribution of the
   three scans (raw p1-p99 span 148 / 154 / 124, normalised std 0.252 / 0.259 / 0.275, clip share
   ~2.1%), which moves w00's normalised mean by 0.10, and buys +0.003 within-3. The measured gap is
   0.28 (r67->r68) and 0.69 (r67->w00), two orders of magnitude larger.

The run7 experiment is sensitive, so this is not a null result from a dead knob: a normalisation
**mismatch** costs a lot (run4 weights + crop normalisation at inference: r67 0.8295 -> 0.6321,
r68 0.4362 -> 0.3803; run7 weights + median/MAD: r67 0.8377 -> 0.7611), while exchanging one
per-crop statistic for another with matching training is neutral (+/-0.005). The requirement is
that train and inference use the same function, not that a particular statistic is used.

Note on the baseline: `train_atlas_surface.py:330 normalize_image_uint8` is already per-crop
(median/MAD), so run7 compares two crop-local normalisations, not a global constant against a
crop-local one.

Remaining candidates, none of which we have evidence for yet: fibre texture / material structure
differences between scans, the w00 resampling chain (2.4 µm -> 9.36 µm), GT quality on the weaker
scrolls, and effective receptive field relative to fibre and stroke scale.

Reproduce:

```bash
python train_surface_hreg_cropnorm.py --steps 5000 --init hreg_run4/atlas_surface_hreg_s20261226_09000.pt \
  --sizes 80,128 --pool 900 --lr 6e-4 --out hreg_run7
python eval_hreg_cropnorm.py --ckpt hreg_run7/atlas_surface_hreg_cropnorm_s20261226_05000.pt \
  --norm crop --gt-dir <eval npz dir> --out hreg_run7_eval_r68.json
```

Compliance note: `norm_crop(v)` reads only its argument, with p1/p99 as fixed constants applied
per crop, so it uses crop-internal voxels only and is not a per-scroll parameter choice. It is the
crop-local version of the official parent-256 p1/p99 clip-scale normalisation implemented at
`canonical.py:399 official_normalize(raw, lo, hi)`.
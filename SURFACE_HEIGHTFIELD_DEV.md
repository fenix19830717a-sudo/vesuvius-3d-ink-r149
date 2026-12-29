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

## 2026-12-30 update: end-to-end `--infer` executed + error-source localization

### 1. 端到端推理路径已真实跑通（此前只有 `--check`）
- 夹具：合成 320³ uint8 zarr-v2（nested `/` 分隔、无压缩、native 2.4 µm）。
- 命令：`inference.py --infer --zarr /tmp/synth_level0 --native-spacing-um 2.4 --origin 32 32 32 --shape 256 256 256 --device cuda:0 --invalid-policy mask --output /tmp/ink_synth.npz`。
- 结果 PASS：`tile_count=27`、`forward_calls=27`、`coverage_fraction=0.4488`；`logits 128³`（coverage 内 100% 有限，范围 −27.03~0.32），`mapped_native_logits 256³`。证据 `evidence/end_to_end_infer_fixture.json`。
- 默认 `--invalid-policy error` 在边界上下文不足时 fail-closed（不静默补 0）；夹具恰为 256³ 无外侧上下文，故用 `mask` 拿 coverage_mask。**合成夹具只证明执行路径，不证明墨迹质量。**

### 2. 跨卷误差跟标签几何，不跟图像纹理（diag11）
60 个评测 crop，run4（step5000 EMA）per-crop 指标与 per-crop 统计相关：

| 统计量 | corr(within-3) | corr(height MAE) |
|---|---|---|
| 标签 valid 比例 | **+0.834** | −0.784 |
| 高度场 std | **−0.791** | +0.820 |
| 高度场 range | −0.750 | +0.769 |
| 图像 MAD | +0.045 | +0.034 |
| 梯度幅值 | −0.102 | +0.183 |

| 卷 | within-3 | MAE(vox) | valid | h_std | MAD | gmag |
|---|---|---|---|---|---|---|
| r67 (PHerc. 0500P2) | 0.677 | 2.514 | 0.246 | 4.12 | 28.6 | 19.3 |
| r68 (PHerc. 0841B) | 0.294 | 6.143 | 0.090 | 7.38 | 30.6 | 20.9 |

（表中为 30 crop 未加权均值，与池化 aggregate 0.8295/0.4362 口径不同，勿混引。）

### 3. 结论（可执行）
- per-crop median/MAD 归一化已经抹掉全局亮度/对比度 ⇒ `run5` 光度增广必然无效（实测 aggregate 0.5987 < run4 0.6329），该假设**关闭**。
- r68 的 valid cell 只剩 **9%**、高度场 spread 1.8×：表面近乎垂直/折叠时「单值高度场」参数化病态，这是**表示问题**，不是纹理域偏移。
- 下一方向只考虑表示/损失：列多值表示、按局部斜率加权、尺度/不确定度头、或把折叠区排除出训练 —— 不再做光度增广或盲目加数据。
- 证据：`evidence/surface_error_vs_label_geometry.json`；脚本 `outputs/round150-20261226/sB_surface/diag11_tex_vs_label.py`。
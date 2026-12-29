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
### 4. 2026-12-30 第二次更新：三组负结果、一个正结果，以及对上面 §2/§3 的**更正**

#### 4.1 训练侧两个新负结果（同一步数 5000、同一数据池 900、run4 配方其余不变）

| run | 改动 | r67 within-3 | r67 height_within-3 | r67 MAE | r68 within-3 | r68 height_within-3 | r68 MAE | aggregate(within-3) |
|---|---|---|---|---|---|---|---|---|
| run4（基线） | — | 0.8295 | 0.6770 | 2.458 | 0.4362 | 0.2940 | 6.269 | 0.6329 |
| run5 `--aug` | 光度增广 | 0.7869 | 0.6106 | 2.802 | 0.4106 | 0.2768 | 6.306 | 0.5987 |
| run6 `--slope-s0 0.05` | 逆局部斜率加权 | 0.8035 | 0.6346 | 2.696 | 0.4127 | 0.2786 | 6.292 | 0.6081 |
| run8（`--norm crop` 评测） | per-crop 监督归一化 + ±3 vox hinge | 0.7378 | 0.5847 | 2.997 | 0.4382 | 0.2860 | 6.813 | 0.5880 |
| run8 同权重（`--norm mad` 评测） | 推理时换归一化 | 0.7386 | 0.5729 | 2.991 | 0.3902 | 0.2739 | 6.759 | 0.5644 |

> **口径说明（2026-12-30 更正）**：`within-3` = 预测点到 GT 点集的命中率；`height_within-3` = 逐列高度差 ≤3 体素的比例。两个口径水平不同（同权重 run4 的 r68：0.4362 vs 0.2940）。本节旧版把 run4 的 `height_within-3` 与后续 run 的 `within-3` 混排在一列，属口径混用；现已分列，结论方向不变。

⇒ 「按局部斜率加权」与「换归一化」两条也不成立；r68 的损失**不是**加权方式能救的。

#### 4.2 一个正结果：4× 翻转 TTA（可复现、零训练成本）

run4 step9000 EMA + 平面两轴 4 组翻转平均：

| 卷 | within-3 | height_within-3 | MAE(vox) |
|---|---|---|---|
| r67 | 0.8295 → 0.8274 | 0.6770 → **0.7073** | 2.458 → **2.331** |
| r68 | 0.4362 → 0.4238 | 0.2940 → **0.2999** | 6.269 → **6.170** |

（TTA 对点到面口径几乎无损、对逐列高度口径有正增益：r67 +3.0 个百分点、r68 +0.6 个百分点。）

两卷同时改善（同一评测代码、同一 GT，可直接对比）。脚本 `eval_hreg_tta.py`。仍**未过自门禁**。

#### 4.3 更正 §2/§3：`valid_frac` 是**评测点的采样密度**，不是折叠几何

两条新测量（`diag12_spread_conflict.py`、`diag13_pool_regime.py` + slab 检查）：

1. **训练标签是稠密的**：2487 个训练 crop / 27 卷，`height_valid` 占比中位数 **1.00**（p1 = 0.795），无一列低于 0.12。
2. **评测标签是稀疏点集**：60 个 external crop 里 `surface_mask` 只覆盖 **16.8%** 的列（r67 24.6% / r68 9.0%），而 `height_valid | surface = 0.9998` —— 高度场构造本身几乎不丢列，**稀疏性来自 `gt_points_zyx` 点采样**（r68 ~934 点/crop vs r67 ~2542 点/crop）。
3. **没有多值列**：每列 `height_spread` 均值 r67 0.028 / r68 0.256 vox，`spread > 6 vox` 的列占比 **0.0%**（两卷）。⇒ §3 里「折叠分支被单值参数化丢掉」的说法**没有证据，撤回**；单值高度场在这两份标签上没有丢分支。
4. 相关性仍以几何量为强，且在**卷内去均值**后不消失：`valid_frac` +0.375、`h_std` −0.586（卷内），池化分别是 +0.834 / −0.791；图像纹理量（MAD +0.045、gmag −0.102）始终≈0。

⇒ 正确表述：r67/r68 的分数差同时包含 **(a) 评测点密度差（分母口径，2.7×）** 与 **(b) 卷级几何/外观差（卷内相关仍显著）**。任何跨卷比较若只报 `valid_frac` 高相关，会把 (a) 误读成模型能力。

#### 4.4 自门禁状态（不变）

`height_within_3 ≥ 0.65 且 MAE ≤ 3.0 vox（两卷）` → **FAIL**，最好配置 r68 = 0.2999。
证据：`evidence/surface_label_pipeline_provenance.json`（本次新增）、`evidence/surface_error_vs_label_geometry.json`。

### 5. 2026-12-30 第三次更新：run8 负结果 + 跨卷误差的**上限**测量（校准能否救 r68）

#### 5.1 run8（per-crop 监督归一化 + ±3 vox hinge 损失）= 负结果

脚本 `train_surface_hreg_cropnormloss.py`（在 `train_surface_hreg.py` 上打补丁：`--per-crop-norm`、`--hinge-lambda`、`--beta-vox`；loss = 体素单位 SmoothL1(beta=2 vox) + `relu(|e_vox|-3)/(S-1)`）。
命令：`--steps 5000 --batch-size 2 --lr 6e-4 --max-items 900 --sizes 80,128 --per-crop-norm --hinge-lambda 1.0`，581 s，日志 `hreg_run8_train.log`，权重 `hreg_run8_pc/atlas_surface_hreg_s20261226_05000.pt`。

| 配置（同评测代码 / 同 GT） | r67 within-3 / MAE | r68 within-3 / MAE |
|---|---|---|
| run4 step9000 EMA（基线） | 0.6770 / 2.458 | 0.2940 / 6.269 |
| run4 + 4× TTA（§4.2） | 0.7073 / 2.331 | 0.2999 / 6.170 |
| run8 `--norm crop` | 0.5847 / 2.997 | 0.2860 / 6.813 |
| run8 `--norm mad` | 0.5729 / 2.991 | 0.2739 / 6.759 |

⇒ 把「每 crop 有效监督归一化 + 容差型损失」直接做进训练，两卷都变差（r67 −0.09）。这是第四条被否证的假设（前三条：光度增广、逆斜率加权、推理期 per-crop 归一化）。
证据：`hreg_run8_eval_5000_normcrop.json`、`hreg_run8_eval_5000_normmad.json`、`hreg_run8_train.log`。

#### 5.2 决定性诊断：r68 的误差**只有一部分**是校准问题

`diag16_signed_error.py` 在 run4 step9000 EMA 上逐 crop 计算（同一批 plane cell，`height_valid & finite`）：常数偏移校正、oracle 线性校正（`gt ≈ a·pred + b`，系数用 GT 拟合，**不可部署，只测上限**）、oracle 幅度校正（`std` 匹配）。

| 量 | r67 | r68 |
|---|---|---|
| 原始 within-3 / MAE | 0.6770 / 2.514 | 0.2940 / 6.143 |
| 偏移（bias）| −0.13 vox | −1.11 vox |
| 常数偏移校正后 | 0.6959 / 2.406 | 0.3487 / 5.519 |
| **oracle 线性校正后** | **0.7355 / 2.196** | **0.3862 / 5.087** |
| GT 高度 std / 预测 std | 4.12 / 3.39 | **7.38 / 3.61** |
| GT p5–p95 幅度 / 预测幅度 | 13.2 / 12.0 | **23.6 / 11.6** |

两条硬结论：
1. **即使给 r68 一个用真值拟合的逐 crop 线性校正（上限、不可部署），within-3 也只到 0.386**。⇒ r68 的剩余误差**主体是结构性的**（形状画错），不是尺度/偏移能吸收的。这是「校准救不了 r68」的量化上界，比任何口头判断都硬。
2. r68 上模型输出幅度只有真值的一半（3.61 vs 7.38 vox），而 r67 只欠 1.24×。模型在 r68 上系统性**压平起伏**。

证据：`diag16_signed_error.json`。

#### 5.3 为什么「加数据/加幅度多样性」也不是现成解

`diag17_relief_ood.py` 统计训练池 2487 crop / 27 卷的高度场 `std`（均为稠密标签，与评测同口径）：

| 分位 | p1 | p5 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|---|---|
| 训练池 `h_std` (vox) | 2.78 | 4.30 | 8.73 | 14.03 | 21.48 | 31.38 | 38.53 |

评测卷真值幅度落在训练池的**低端**：r67 `h_std` 4.12（≈p4）、r68 7.38（≈p19），训练池 **81% 的 crop 起伏比 r68 更大**。
⇒ 「r68 起伏超出训练分布」这个假设**不成立**；模型不是在低幅度上外推失败，而是**在训练分布内部也没学到把陡峭起伏还原**（训练池中位 14 vox，模型两卷都欠幅度）。
这意味着剩余增益更可能在**输入条件化（CT 归一化/对比度与卷对应关系）**或**标签构造一致性**上，而不是再加同类数据或再加损失项。

#### 5.4 止损裁决（按 2026-12-30 GPT-6.3 复核给出的止损条件执行）

- 止损条件：若在 2026-12-31 前没有方案把 r68 `height_within_3` 推到 0.35 **且守住 r67**，就停止 surface 损失/加权类搜索。
- 现状：最好配置 r68 = 0.2999（TTA），oracle 校准上限 0.386（不可部署）；四条损失/归一化假设全部否证，且幅度假设已被数据否证。⇒ **触及止损条件**：surface 损失搜索**停止**。
- 转向（按同一复核结论执行）：**正式 Ink 推理的可复现性与完整覆盖验证**（fail-closed 默认策略 + canonical 全覆盖用例已端到端跑通），并把上述诊断作为「阅读路径中间产物的诚实边界记录」随提交材料公开。
- 权重冻结建议时点不变：2027-01-09。
### 6. 2026-12-30 第四次更新：两条新诊断（滚动归一化、目标空间结构）

止损之后只做零训练成本的诊断，目的是把 r68 的剩余差距归因清楚，而不是继续搜损失函数。两条都已闭合。

#### 6.1 diag18 逐卷（transductive）归一化上限 —— 负结果

`diag18_scroll_norm.py`：把每个卷**自己**所有 eval crop 的像素统计算出来（p1/p99 或 mean±2σ），
用该统计归一化该卷的每个 crop（卷在用之前本来就能看到，所以这不是不可部署的作弊），再跑 run4 step9000 EMA。

| 归一化 | 卷 | point within-3 | height within-3 | height MAE (vox) |
|---|---|---|---|---|
| 逐卷 p1/p99 | r67 | 0.8477 | 0.7018 | 2.355 |
| 逐卷 p1/p99 | r68 | 0.4304 | **0.2856** | 6.363 |
| 逐卷 mean±2σ | r67 | 0.8399 | 0.6917 | 2.404 |
| 逐卷 mean±2σ | r68 | 0.4333 | **0.2883** | 6.325 |
| run4（逐 crop MAD，参照） | r67 / r68 | 0.8295 / 0.4362 | 0.6770 / **0.2940** | 2.458 / 6.269 |

两点结论：
1. **逐卷归一化不解决问题**：r68 的 height within-3 从 0.2940 掉到 0.2856/0.2883（−0.006 ~ −0.008），
   r67 有 +0.025 的小幅提升。它不是杠杆。
2. **更重要：两卷的像素分布几乎一样** —— r67 p1/p99/mean/std = 23/172/85.2/38.4，r68 = 20/175/92.5/41.3。
   所以「r68 看起来更暗/更亮/对比更强」这类**外观解释被直接否证**：差的不是强度分布。

#### 6.2 diag19 目标高度场的空间结构 —— 作为判别器不成立，但暴露一个事实

`diag19_spatial_structure.py`：对掩码高度场沿两个平面轴算 lag-k 自相关，取 e-folding lag（体素）作为「起伏波长」。

| 集合 | crop | e-folding lag 中位（体素） | p25–p75 | 轴估计数 | 48 体素内未衰减数 |
|---|---|---|---|---|---|
| eval r67 | 30 | 36.2 | 31.6–43.0 | 60 | **48（80%）** |
| eval r68 | 30 | 26.7 | 25.6–27.7 | 60 | **58（97%）** |
| 训练池（采样 600 crop） | 600 | 31.7 | 26.9–41.7 | 1200 | **1140（95%）** |

读数方式必须照实写：**这张表只统计了「48 体素内确实衰减」的那一小部分轴估计**。
95% 的训练池估计、80%（r67）/97%（r68）的 eval 估计在 48 体素内根本没衰减到 e 折。
⇒ 这个诊断**不能**用来比较卷之间的波长（样本被系统性截短，中位数偏短），
所以**不作为「r68 波长超出感受野」的证据**，该假设既没被证实也没被推翻。

但它自己暴露了一个可用来解释 diag16 的事实：**这些卷的起伏被超低频成分主导** ——
在几乎是每一个卷里，相关长度都长于 48 体素（≈ 48 × 2.4 µm ≈ 115 µm）。
一个平面 128 格、深度 80 格、三次下采样的 3D U-Net，其有效感受野只能覆盖这个尺度的一小部分，
这与 diag16 的观测一致：r68 的 gt range 23.58 vox、模型 pred range 11.64 vox（压平约 2×）。
⇒ 新的可检验方向（**未测试，且按止损规则不在本轮开训**）：显式建模低频趋势（预测去趋势残差 + 卷级低频先验，
或给网络加一个全局池化/低分辨率分支），而不是继续在局部损失上试。

#### 6.3 本轮闭合的假设清单（累计 8 条）

| # | 假设 | 结果 | 证据 |
|---|---|---|---|
| 1 | 数据量不足 | 否（+预算 r68 −0.015） | run3/run4 |
| 2 | 光度/对比度分布差异 | 否（run5 增广更差；diag18 两卷像素分布近同） | run5、diag18 |
| 3 | 逆斜率/局部结构加权 | 否（run6 aggregate 0.6081 < 0.6329） | run6 |
| 4 | eval 逐 crop 输入归一化 | 否（run7 aggregate 0.5062） | run7 |
| 5 | 逐 crop 监督归一化 + ±3 vox hinge | 否（run8 r67 0.5847 / r68 0.2860） | run8 |
| 6 | 校准（尺度/偏移）问题 | 否（oracle 线性校正上限 0.3862） | diag16 |
| 7 | 起伏幅度分布外（OOD） | 否（r68 ≈ p19，81% 训练 crop 起伏更大） | diag17 |
| 8 | 逐卷归一化（transductive） | 否（r68 0.2856/0.2883） | diag18 |
| — | 空间波长超出感受野 | 未判定（diag19 样本偏短，不能比较）；但确认起伏由 >115 µm 超低频主导 | diag19 |

## 7. 2026-12-30 第四次更新：显式低频分支（run9）—— 第 9 条假设闭合（空结果）

### 7.1 假设与实现

`diag19` 确认起伏由 >48 体素（≈115 µm）超低频主导，`diag16` 显示模型把 R68 起伏压平约 2×，因此最后一条可测假设是：把低频趋势显式交给一个分支，让主网络只承担局部结构。

脚本 `train_surface_hreg_lowfreq.py`（在 `train_surface_hreg.py` 上打补丁，新增 `HRegLF`）：

- `zz = x.mean(dim=3)`（沿 height 轴塌陷）→ `avg_pool2d(4)` → 3 层 2D conv → `interpolate` 回全分辨率；
- 输出 = `base + lf_scale * h`，`lf_scale` 初始化为 **0**（step 0 与 run4 逐位一致），由梯度自行决定是否使用该分支。

评测端 `eval_hreg_lf.py`（自包含 HReg / HRegLF 定义，指标代码与 `eval_hreg.py` 同源；`--tta all` = 4 组翻转平均）。

### 7.2 结果（同一配方 `--sizes 80,128 --max-items 900 --lr 6e-4 --batch-size 2`、seed 20261226、TTA ×4、norm mad）

| 运行 | steps | r67 point w3 | r67 h w3 | r67 MAE | r68 point w3 | r68 h w3 | r68 MAE | all point w3 |
|---|---|---|---|---|---|---|---|---|
| run4（无分支，基线） | 9000 | 0.8274 | 0.7073 | 2.331 | 0.4238 | 0.2999 | 6.170 | 0.6256 |
| run9（低频分支） | 5000 | 0.8013 | 0.6749 | 2.464 | 0.4406 | 0.3227 | 5.792 | 0.6209 |
| run9b（低频分支） | 9000 | 0.8263 | 0.7096 | 2.330 | 0.4114 | 0.2784 | 6.262 | 0.6189 |

学到的趋势增益 `lf_scale`：5000 步 EMA **−0.0095** / model −0.0109；9000 步 EMA **+0.0160** / model +0.0164。

### 7.3 结论（空结果，照实写）

1. **训练后 `lf_scale` 仍 ≈ 0（|·| ≤ 0.02）**：优化器几乎完全关闭了显式趋势分支 —— 该分支在梯度下「可选但不被采用」。
2. **同预算对照（9000 步）**：run9b 与 run4 四列指标都在噪声内（r67 point 0.8263 vs 0.8274；h 0.7096 vs 0.7073；r68 point 0.4114 vs 0.4238 略低；MAE 6.262 vs 6.170）。
3. 由此，5000 步 run9 在 r68 上的改善（h w3 0.2999→0.3227、MAE 6.170→5.792）**不是低频分支机制带来的**（§7.6 用 `--zero-lf` 直接量出分支贡献 ≤0.005）；它属于不可拆分的训练轨迹差异（时长/日程/初始化 RNG 同时变化，单 seed），**不作因果归因**。
4. 「显式低频分支」作为**第 9 条假设闭合为否**：低频起伏已被主干（z-stem + U-Net）覆盖到同等程度，额外分支是冗余参数而非缺失容量。与 `diag19` 一致。
5. 止损规则保持不变（r68 未达 0.35 且 run9b 未守住更低 MAE）；本轮不再开新训练。

### 7.4 复现命令

```bash
cd /mnt/win/vesuvius/outputs/round150-20261226/sB_surface
unset LD_LIBRARY_PATH CUDA_HOME; export USE_CUDNN=0 OMP_NUM_THREADS=8
/mnt/win/vesuvius/.venv/bin/python -B train_surface_hreg_lowfreq.py \
  --include-dirs /mnt/win/vesuvius/outputs/3dink_train_20261224/stage8_atlas_expanded \
                 /mnt/win/vesuvius/outputs/3dink_train_20261224/stage8_atlas_data \
  --out-dir hreg_run9b_lf --steps 9000 --lr 6e-4 --batch-size 2 \
  --sizes 80,128 --max-items 900 --save-every 3000

/mnt/win/vesuvius/.venv/bin/python -B eval_hreg_lf.py \
  --ckpt hreg_run9b_lf/atlas_surface_hreg_s20261226_09000.pt \
  --out hreg_run9b_eval_9000_tta.json --norm mad --tta all
```

### 7.5 假设清单（累计 9 条）

| # | 假设 | 结果 | 证据 |
|---|---|---|---|
| 9 | 显式低频分支（可学习趋势增益） | 否（`lf_scale`≈0；同预算与 run4 无差异） | run9 / run9b / §7.2 |

边界：仍是 DEV 证据（公开标注 crop 上训练与外部卷评测），无保留区读字、无字母检测、无全卷推理、无官方评测。

### 7.6 事后审阅补充：把分支增益强制置零（`--zero-lf`）—— 分支在推理侧也是惰性的

外审意见（GPT-6.3）指出：`lf_scale` 的正负号变化本身不能证明分支「未被使用」，5000 步那次相对 run4 的差值也不能直接归因为 LR 日程（单 seed、时长与轨迹同时变化）。可做的**最便宜控制**是把训练好的权重里 `lf_scale` 强制置 0 再评测同一批输入，直接量出分支的推理侧贡献。

`eval_hreg_lf.py` 增加 `--zero-lf`（load 后 `m.lf_scale.data.zero_()`）。run9（5000 步）同权重两次评测：

| run9 @5000 步 | r67 point w3 | r67 h w3 | r67 MAE | r68 point w3 | r68 h w3 | r68 MAE | all point w3 |
|---|---|---|---|---|---|---|---|
| 原始（分支生效，`lf_scale`≈−0.0095） | 0.8013 | 0.6749 | 2.4635 | 0.4406 | 0.3227 | 5.7925 | 0.6209 |
| `--zero-lf`（分支输出置零） | 0.7979 | 0.6693 | 2.4941 | 0.4376 | 0.3185 | 5.7985 | 0.6177 |
| Δ | −0.0034 | −0.0042 | +0.031 | −0.0030 | −0.0042 | +0.006 | −0.0032 |

结论（替换 7.3 第 3 条的措辞）：

1. **分支在推理侧也基本惰性**：把 `lf_scale` 置零只改变 ≤0.005 的 within-3、≤0.03 vox 的 MAE —— 与噪声同量级。
2. 因此 run9（5000 步）相对 run4（9000 步）在 r68 上的 +0.023 改善**与这条分支无关**，来自主干网络的训练轨迹（时长/日程/初始化 RNG 共同变化，单 seed，不能拆开归因）。**不再写「归因于 LR 日程」这种因果表述**，只写「不可拆分的训练轨迹差异」。
3. 第 9 条假设的结论不变（同预算 9000 步与 run4 等价，分支可关掉），但表述收紧为「**操作层面闭合，不构成架构不可能性的证明**」。

## 8. 2026-12-30 第五次更新：指标复现审计 —— 第二套实现逐 crop 对齐（PASS）

外审第 3 条要求「独立重算六项指标并公布差异」。做法：把模型的输出落成**高度场 dump**（`dump_pred_hh.py`），再用一套**从指标定义重写**的实现（`verify_metrics.py`）重算，最后逐 crop 与 `hreg_run4_eval_9000.json` 对比。

### 8.1 两套实现的差异（为什么算独立）

| 指标 | 原实现（`eval_atlas_surface.py`） | 重写实现 |
|---|---|---|
| 点到预测表面的距离 | `scipy.spatial.cKDTree` 最近邻查询 | 反向 mask 上跑精确 3D **EDT**（`distance_transform_edt`），在 GT 点处取样 |
| 预测高度 | 从栅格化后的 mask 逐列求均值 | 直接读量化高度场，并断言「每列恰好 1 个体素」 |
| dice/precision/recall | 布尔运算 | 混淆计数后按定义计算 |

### 8.2 结果（60 crop 全覆盖）

| 卷 | within_3（点）我的/参考 | height within-3 我的/参考 | height MAE 我的/参考 | cells |
|---|---|---|---|---|
| R67 (30 crop) | 0.829532 / 0.829532 | 0.677022 / 0.677022 | 2.457771 / 2.457771 | 76,274 |
| R68 (30 crop) | 0.436225 / 0.436225 | 0.294024 / 0.294024 | 6.268874 / 6.268874 | 28,016 |

- 逐 crop 比对：**60/60 一致**，容差 1e-9；五项聚合量的 `max |diff|` 全部 **0.0**（浮点恒等）。
- 结论：**报告数字不是度量代码的产物**；剩余不确定性在评测支撑（稀疏 GT 点集），不在算术。

### 8.3 顺带暴露的一处口径问题（已写进证据）

`mask_metrics` 的 dice 宏平均是 **R67 0.055 / R68 0.010** —— 因为预测是**稠密高度场**（每个平面列一个体素），而 GT 是**稀疏点集**（R67 24.6% / R68 9.0% 列有标注）。这个 dice 不度量分割质量，不能引用为性能数字。原先 json 里留着该字段但正文未引用，此处正式标注。

### 8.4 复现命令

```bash
cd outputs/round150-20261226/sB_surface
python dump_pred_hh.py --ckpt hreg_run4/atlas_surface_hreg_s20261226_09000.pt --norm mad --out /tmp/run4_hh_dump.npz
python verify_metrics.py --dump /tmp/run4_hh_dump.npz --ref hreg_run4_eval_9000.json --out /tmp/metric_replication.json
```

证据：`evidence/metric_replication.json`（60 crop 的 per-crop 数值 + 差异上限 + 方法说明）。
### 8.5 顺带发现：`eval_hreg.py` 末尾打印的 gate 用错了口径

第 78 行打印 `gate: within_3>=0.65 both, height_mae<=3.0`，但代码判的是 **`within_3_mean`（点到预测表面的距离）**，而正文自门禁写的是 **`height_within_3`（逐列高度误差）**。两者数值不同（run4：r67 0.8295 vs 0.6770；r68 0.4362 vs 0.2940）。本轮两种口径下 r68 都是 FAIL，**结论不变**，但这一行措辞会造成误读，后续引用时应看 json 字段而不是那行打印。
## 9. 物理先验代理量：两条负面结果（2026-12-30）

外部独立判读（gpt-6.3-astra；其首选代理量为「局部法向层间距 d(x)」）认为物理先验可同时约束高度搜索与墨迹采样。本节记录按该判读做的两项直接实测，均为负面，且都带对照。

### 9.1 d(x) 不预测误差（`diag20_layer_spacing.py`）

d(x) 取法：沿高度轴强度剖面自相关（去 9 体素趋势 + Hann 窗），lag 4–40 内首个 >0.05 的局部极大。与 run4 step9000 EMA 逐平面列比对：

| 卷 | 单元数 | d 中位 | Spearman(d,|err|) | AUC(|err|>3) | within-3 |
|---|---|---|---|---|---|
| R67 | 76,274 | 8.0 vox | −0.011 | 0.495 | 0.684 |
| R68 | 28,016 | 9.0 vox | 0.021 | 0.497 | 0.288 |

⇒ 与翻转 TTA、跨 run 分歧一样，d(x) 与误差几乎正交（AUC≈0.50）。用它约束高度候选搜索没有可期望增益；按外部判读给出的否证线（R68 增益 < 2 个百分点）判定**该实验不必再花 2–4 h 去跑**。

### 9.2 片层点阵相位不含 d 信息（`diag21_lattice_phase.py`）

若真高度 ≈ 预测 + m·d，则相位 φ=(gt−pred)/d mod 1 应集中。以**打乱 d** 作阴性对照（50 次置换）：

| 卷 | 单元数 | R（实测） | R（打乱对照） | Rayleigh Z | within-3 |
|---|---|---|---|---|---|
| R67 | 313,344 | 0.193 | 0.192 | 577 | 0.668 |
| R68 | 313,344 | 0.078 | 0.070 | 103 | 0.294 |

⇒ 实测集中度与打乱对照几乎相同（R67 差 0.001），说明集中度来自残差是**整数格点**（预测量化整数、GT 浮点），**不含 d 信息**。大样本会把 Rayleigh Z 推到数百，所以必须看阴性对照，不能只看 Z。

### 9.3 裁决

- **表面侧**：物理先验在本季数据与算力上无可测增益；第 10、11 条假设闭合（累计 11 条）。
- **墨迹侧**：唯一未被否证的一段，需要官方墨迹标签映射回 crop 坐标 + 层距调制采样，预算 12–16 h 单卡；预注册否证条件 = 留卷 AUPRC 增益 <0.01 且等召回邻层误报降幅 <10%。
- 本文档不构成性能声明。

复现：

```bash
cd outputs/round150-20261226/sB_surface
python diag20_layer_spacing.py   # 需 /tmp/run4_hh_dump.npz（run4 step9000 EMA 高度场 dump）
python diag21_lattice_phase.py   # 同上；输出 /tmp/diag20.json、/tmp/diag21.json
```

## 10. 墨迹侧物理先验可行性闸门（2026-12-30，判「不可行」）

§9.3 留的唯一未否证段是「墨迹侧层距/纸面先验」。它只在**没有标签的列**才有意义——那里要用 CT 单通道估计纸面位置，再沿该位置放一条 ±2 vox 的薄带当监督。所以第一个问题不是「损失怎么写」，而是「CT 单通道能不能把纸面放准到 2 vox 以内」。这一节测的是后者，不是增益。

### 10.1 方法

- 标签映射**已存在，不需新建**：`stage2_multiscroll_data/scripts/build_npz_native.py` 把官方 2D ink / supervision / validation canvas 按 `label_canvas_ratio = s9/s2` 采样、沿 mesh 法向投影到 80x128x128 窗口，`HALF_THICKNESS = 2.0`（≈19 µm，行 45）；`label_method` 说明在行 341–345。产物 patch 字段：`image(80,128,128,uint8) / inklabels / supervision_mask / validation_mask / meta`。
- 闸门脚本 `diag23c_sheet_band_refined.py`：把 run4 step9000 EMA（表面高度场模型，训练池不含 PHerc. 0841B）跑在这些 ink patch 上，预测高度按训练目标约定反归一化（训练目标 `t = hm/(S-1)`，故 `z = pred*(Z-1)`），逐列量三个量：(a) 到**最近** supervision 体素的距离（是否命中任意纸层）；(b) 带厚 ≤4 vox（单层列）上的**质心**误差（无偏目标）；(c) 全场质心误差（**混杂**，多层层叠时质心不是纸面，仅作对照）。

### 10.2 结果（PHerc. 0841B，8 patch）

| 量 | 值 |
|---|---|
| 到最近纸层体素 距离 MAE | **10.96 vox** |
| 到最近纸层体素 within-2 | **23.9%** |
| 距离中位数 | 9.2 vox |
| supervision 带厚中位数 | 8.0 vox（多层层叠） |
| 单层列（厚 ≤4）质心 MAE | **25.72 vox** |

闸门容差 = `HALF_THICKNESS = 2.0` vox（带半厚）。实测最优口径（最近层）也是 **11 vox**，是容差的 5.5 倍；单层列质心口径 **26 vox**，13 倍。预测区间被压缩到 19–70 vox，而实际纸面铺满 0–79 vox，即模型在 80 厚 ink 窗口上没有跟住纸面起伏。

### 10.3 裁决

- **墨迹侧物理先验 = 不可行（在当前纸面估计精度上）**：先验薄带要放在纸面上，而 CT 单通道给的纸面位置本身就偏 11–26 vox；这样注入的是**错位监督**，不是信号。第 12 条假设闭合（累计 12 条）。
- 这不否定「纸层定位能降跨层墨迹误检」这一机制；它否定的是**用当前模型在无标签列替代标签**这条路。要重启，前提是先有一个在 ink 窗口上 within-2 ≥ 60% 的纸面估计器——那是另一个课题，不在本季预算内。
- 顺带记录一个此前未写的事实：`|grad|` 脊线检测器**不能当纸层**（`diag22`：AUC 0.249，低于打乱的 0.424）。
- 本文档不构成性能声明。

复现：

```bash
cd outputs/round150-20261226/sB_surface
python diag23_sheet_band_refined.py --patches 8   # 输出 /tmp/diag23c.json；约 40 s（含 import torch）
```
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

## 10. 墨迹侧物理先验：零样本替代路径闭合，机制本身未闭合（2026-12-30，修订版）

§9.3 留的唯一未否证段是「墨迹侧层距/纸面先验」。本节先测它的**前提**：无标签列里纸层位置只能由 CT 单通道给出，那么「沿纸层放 ±2 vox 薄带替代标签」在**当前模型**上能否成立。结论是不能；但**不能**由此推出「CT 单通道纸层定位不可行」——本节把被闭合的对象精确到实现，而不是机制。

### 10.1 方法与对象

- 标签映射**已存在，不需新建**：`stage2_multiscroll_data/scripts/build_npz_native.py` 把官方 2D ink / supervision / validation canvas 按 `label_canvas_ratio = s9/s2` 采样、沿 mesh 法向投影到 80x128x128 窗口，`HALF_THICKNESS = 2.0`（≈19 µm，行 45）；`label_method` 说明在行 341–345。patch 字段：`image(80,128,128,uint8) / inklabels / supervision_mask / validation_mask / meta`。
- **被测模型 = run4 step9000 EMA**：这是一个高度场回归头，训练监督是官方 surface 高度场（`height_map`），**不是墨迹检测模型**；它在本次测试里是**零样本**用在 ink 窗口上的，五卷**全部不在**它的训练池（`stage8_atlas_expanded/manifest.json` 的 13 卷，脚本内程序化比对，见表列 `seen`）。
- 预测高度按训练目标约定反归一化：训练目标 `t = hm/(S-1)` ⇒ `z = pred*(Z-1)`（首版漏了这步，得到 39.6 vox 的假结论，已作废）。
- 主指标 = **到最近 supervision 体素的距离**（是否命中任意纸层）：比质心口径**更宽松**，用于给「能不能把带子放在纸层附近」一个上界友好的读法；辅指标 = 单层列（带厚 ≤4）质心误差（无偏但混杂更少）。

### 10.2 跨卷结果（5 卷 × 4 patch，全部未见卷）

| scroll | seen | 列数 | 距离 MAE | within-2 | within-5 | within-10 | within-20 | 单层质心 MAE |
|---|---|---|---|---|---|---|---|---|
| PHerc. 0841B | N | 8,163 | 11.16 | **0.354** | 0.467 | 0.613 | 0.796 | 23.56 |
| PHerc0139 | N | 36,842 | 16.86 | 0.179 | 0.261 | 0.386 | 0.600 | 30.74 |
| PHerc0500P2 | N | 19,533 | 10.14 | 0.259 | 0.394 | 0.618 | 0.841 | 24.67 |
| PHerc0814 | N | 19,916 | 15.50 | 0.216 | 0.294 | 0.419 | 0.643 | 30.26 |
| PHerc1667 | N | 27,769 | 14.07 | 0.167 | 0.250 | 0.410 | 0.692 | 26.68 |

**容差曲线（关键）**：within-2 0.167–0.354、within-5 0.250–0.467、within-10 0.386–0.618、within-20 0.600–0.841。
即：**没有任何一卷在 ±5 vox 上过半**，最好一卷（PHerc. 0841B）within-5 也只有 0.467。要拿软先验做加权/掩膜，±5 覆盖率不到 50% 也不足以定向。

### 10.3 被闭合的到底是什么（12a 闭合 / 12b 保持开放）

- **12a（闭合，跨 5 卷稳健）**：*用 run4 step9000 EMA 这个高度头，零样本、以 ±2 vox 硬带替代标签*——不可行。依据是上表：最好一卷 within-2 0.354，最差 0.167，容差 2.0 vox。
- **12b（开放，未测）**：*专门训练一个纸层高度头，再决定它能到多准*。run4 本身已经是用 surface 高度场训练的头，但它（i）在 ink 窗口上属零样本、（ii）z 窗口契约不同（训练 80/128 双档 vs 此处 80）、（iii）归一化口径不同。要真正判 12b，需要在该窗口契约下**同域重训**并报出 within-2/5/10 曲线，而不是沿用本次零样本数字。
- **12c（闭合，见 10.6）**：*「先把层归属/配准修好，墨迹 AUROC 就能救回来」*——不成立。oracle z-平移上限在两卷难卷只有 0.32 / 0.44–0.58，且按中位偏移平移会让易卷从 0.837/0.809 掉到 0.581/0.421。层归属错误在概率体里表现为「argmax 落在另一结构」，不是可平移的错位。
- 判据改写（比首版更严格，也更可执行）：12b 的可用线定为 **within-5 ≥ 0.70**（软先验可用）而非 within-2 ≥ 0.60；因为软掩膜容忍 5 vox，硬约束才要求 2 vox。

### 10.4 三条必须写明的限定

1. **任务错配症状可见**：预测区间被压缩到约 10–86 vox（各卷不同），而纸面铺满 0–79/80 vox。这是「被训练做另一件事的模型被迫回归高度」的典型向均值收缩，不是「CT 里没有纸层信号」的证据。
2. **多层层叠使质心口径失真**：supervision 带厚中位数 8 vox，厚带列里质心不是纸面；因此主指标改用「到最近纸层」，质心口径只作为辅助列。
3. **单次实验，无超参搜索**：本轮只做了零样本一次前向，没有为纸层任务调过任何东西——所以它只能闭合 12a，不能闭合 12b。
### 10.5 冻结墨迹权重的跨卷行为（5 卷 × 2 patch，MAX 对照）

用 release 权重原样前向（p1/p99 归一化、80→128 边缘补、步长 2 网络、×2 上采样、裁回 80 窗口），在**五个不同卷**的官方 ink patch 上取三联图（CT 切片 / GT 墨迹 / p(ink) 热图），并逐 patch 报 AUROC：

| scroll | patch | AUROC | 峰–GT 中位偏移（vox） |
|---|---|---|---|
| PHerc. 1667 | p00 / p01 | 0.837 / 0.585 | +7.5 / +2.0 |
| PHerc. 1148 | p00 / p01 | 0.809 / 0.649 | −24.5 / −16.5 |
| PHerc0814 | p00 / p01 | 0.158 / 0.353 | −48.5 / −56.5 |
| PHerc. 0797 | p00 / p01 | 0.437 / 0.181 | −8.5 / −12.0 |
| PHerc. 0841B | p00 / p01 | n/a（该 patch 无正样本） | — |

图在 `outputs/round150-20261226/sB_ink_fig/`（10 张 PNG + `montage.json`，含权重 sha256 `a3986efb4733…`、`z_slice` 与逐 patch AUROC）。**这不是性能声明**：同一组冻结权重在 5 个不同卷上给出 0.16–0.84 的 AUROC 区间，就是它真实的跨卷离散度。

### 10.6 两个对照：子集零假设与 oracle 平移上限

**（a）右层子集 AUROC 不能当证据。** 把 AUROC 限制在「argmax_z 落在标注笔画 ±2 vox 内」的列，得 0.615–0.942，看似证明「信号在、只是选错层」。但同尺寸随机列子集（20 次抽样）的零假设是 0.393–0.724 —— 差距大部分来自子集构成（子集里正样本的基准率不同），**所以这条证据不成立，不能引用**。

**（b）oracle z-平移上限（不可部署，只测上限）。** 把概率体沿 z 整体平移 d∈[−12,+12] vox 后重算全 patch AUROC：

| patch | AUROC | 按中位偏移平移 | oracle 平移 | 最优 d |
|---|---|---|---|---|
| PHerc. 1667 p00 | 0.837 | 0.581 | **0.893** | −5 |
| PHerc. 1148 p00 | 0.809 | 0.421 | **0.882** | +4 |
| PHerc. 1148 p01 | 0.649 | 0.552 | 0.649 | 0 |
| PHerc0814 p00 | 0.158 | 0.268 | **0.322** | +12 |
| PHerc0814 p01 | 0.353 | 0.304 | **0.579** | +12 |
| PHerc1667 p00 | 0.437 | 0.379 | **0.599** | +12 |
| PHerc1667 p01 | 0.181 | 0.070 | **0.438** | +12 |

两条结论，都不依赖任何列选择：

1. **按中位偏移整体平移反而变差**（0.837→0.581、0.809→0.421）⇒ 那个「中位偏移」不是一个可以把整卷墨迹搬回去的平移量，argmax 落在**另一条结构**上，而不是同一结构错位。
2. **两卷难卷的 oracle 上限只有 0.32 / 0.44–0.58**（d 撞到搜索边界 +12 仍不收敛）⇒ 即使给一个完美的 z 配准，这两卷也到不了可用墨迹检测。所以缺口既不是「配准」也不是「±2 vox 容差」。

⇒ 连带闭合一条具体支线（12c）：**「先修 sheet identity / 层归属，AUROC 就能救回来」不成立**——层归属错误在这种模型里表现为「argmax 落在另一结构」，平移修不了它；要救只能换更强的定位机制或换监督。12b（专门训练的纸层高度头）因此仍然开放，但它的判据里必须包含「同域重训后 within-5 ≥ 0.70」，而不是拿本节的零样本数字。

### 10.7 附带事实与复现

- `|grad|` 脊线检测器**不能当纸层**：`diag22` 在 PHerc0841B ink patch 上 AUC 0.249（打乱对照 0.424），即反相关。
- 本文档不构成性能声明。

```bash
cd outputs/round150-20261226/sB_surface
python diag23d_tolerance_curve.py            # 5 卷容差曲线 → /tmp/diag23d.json（约 2 min，含 import torch）
python diag23c_sheet_band_refined.py --patches 8   # 单卷细目 → /tmp/diag23c.json
python make_ink_montage.py                  # 5 卷三联图 → sB_ink_fig/（约 1 min）
python diag24_sheet_misassignment.py       # 右层子集 AUROC + 峰偏移 → /tmp/diag24.json
python diag24b_subset_null.py              # 同尺寸随机子集零假设 → /tmp/diag24b.json
python diag25_shift_ceiling.py             # oracle z-平移上限 → /tmp/diag25.json
```

## 10.8 三条机制量测（2026-12-30 晚）：纸层可见性 ≠ 墨迹可见性

10.7 的结论（12a/12c 闭合、12b 开放）建立在「模型放不到纸层」这一现象上。为了不把检测器
的失败误读成物理上不可见，直接测了三个量：纸层在 CT 里**可见性**、**通用几何检测器**能否落位、
以及**原始强度**本身能否分开墨迹。四卷同根（`stage2_multiscroll_data`）、同 patch、同权重。

### 10.8.1 纸层是否在 CT 里有强度脊（diag27）
`diag27_lamina_contrast.py`：在标注墨迹质心（构造上就在纸面上）所在的列，量该点强度在
本列中的分位与相对列标准差的对比度。

| scroll | 对比度/列std（中位） | 极值分位占比 | 质心分位（中位） | 读法 |
|---|---|---|---|---|
| PHerc. 0139 | 0.491 | 0.299 | 0.638 | 中等 |
| PHerc. 0500P2 | 0.576 | 0.259 | 0.650 | 中等 |
| PHerc. 0814 | **0.077** | 0.207 | 0.525 | **几乎无脊** |
| PHerc. 1667 | **1.442** | **0.557** | 0.854 | **亮脊明确** |

### 10.8.2 通用 Hessian sheetness 能否落位（diag26）
`diag26_hessian_sheetness.py`：Frangi 式板状响应（σ=1.5/3.0，score=|λ3|·exp(−(|λ2|/|λ3|)²/2α²)，α=0.5），
逐列取 argmax z，与墨迹质心比。无学习、无标签。

| scroll | best σ | MAE (vox) | within-2 | within-5 |
|---|---|---|---|---|
| PHerc. 0139 | 1.5 | 15.6–38.7 | 0.09–0.25 | 0.14–0.44 |
| PHerc. 0500P2 | 3.0 | 21.4–25.3 | 0.03–0.11 | 0.08–0.21 |
| PHerc. 0814 | 1.5 | 29.6–30.8 | 0.035–0.04 | 0.21–0.22 |
| PHerc. 1667 | 1.5 | 14.1–18.5 | 0.23–0.25 | 0.42–0.46 |

⇒ 通用几何检测器**全面弱于**零样本高度头（头：within-5 0.250–0.467）与 12b 的 0.70 可用线；
且其好坏与 10.8.1 的对比度**同序**（0814 最差、1667 最好）。纸层可见性只解释了检测器，
解释不了墨迹。

### 10.8.3 原始强度能否分开墨迹（diag28）——信息天花板
`diag28_raw_ink_separability.py`：在 supervision 区内，把归一化 CT 强度当作唯一特征，算 ink vs 非 ink
的 AUC 与 d′。12 个 patch：**raw AUC 0.407–0.618，d′ −0.32…+0.57**。

| scroll | raw AUC (p00/p01) | 冻结权重 AUROC (p00/p01) |
|---|---|---|
| PHerc. 0139 | 0.618 / 0.500 | **0.837 / 0.585** |
| PHerc. 0500P2 | 0.462 / 0.407 | **0.809 / 0.649** |
| PHerc. 0814 | 0.438 / 0.525 | **0.158** / 0.353 |
| PHerc. 1667 | 0.562 / 0.582 | 0.437 / **0.181** |

### 10.8.4 三条量测合起来说什么（这条改写了 12b 的提法）
1. **单体素强度不含墨迹信息**（AUC≈0.5，d′≈0）。模型在 0139/0500P2 上做到 0.81–0.84，
   说明它的判别力来自**纸面内的介观纹理/几何上下文**，不是对比度。⇒ 3D 卷积不是奢侈，是必需。
2. **纸层可见性强弱不预测墨迹性能**：1667 脊最强（1.442）但模型 0.309；0814 脊最弱（0.077）
   模型 0.255。两者排序**不一致** ⇒ 「先把纸层找准就能读墨」这一因果链不成立。
3. **0814 的失效不是「没信号」而是「反号」**：raw AUC 0.44/0.53，模型 0.158/0.353 —— 模型在
   该卷低于随机。这是域偏移/特征反转，不是纯噪声地板。
4. ⇒ **12b 的提法要改**：有用的先验不是「用纸层高度带替代/裁剪体积」，而是「沿纸面做重采样
   /展开（unwarp），让 3D 上下文在同一层内连续」。硬带会丢掉承载信号的那部分上下文，
   这也解释了 12a 为什么必然失败（不是精度不够，是口径错）。
5. 新增可测的**13 号假设**：对 ink patch 做局部纸面法向对齐的重采样（narrow band → 沿法向拉直），
   在冻结权重上零训练评估。否证条件（预注册）：5 卷 mean AUROC 增益 < 0.02，或任一卷下降 > 0.05。
   预算 ≈ 1–2 h（纯重采样 + 前向，无训练）。

### 10.8.5 复现
```bash
cd /mnt/win/vesuvius/outputs/round150-20261226/sB_surface
python diag27_lamina_contrast.py     # → /tmp/diag27.json
python diag26_hessian_sheetness.py   # → /tmp/diag26.json
python diag28_raw_ink_separability.py# → /tmp/diag28.json
```

### 10.8.6 13 号假设的两个探针：都**无效**，但无效的方式给了新约束

- **diag29（所有墨迹体素拟合平面后整体滚动展开）**：AUROC Δ = 0139 **+0.015**、0500P2 **−0.216**、
  0814 **−0.178**、1667 **−0.078**（均值 −0.114）。看着像否证，但**拟合斜率 |a| 达 0.42–2.27 vox/vox**
  （≈23°–66°），一个压平窗口里的纸层不可能是这个倾角 ⇒ 该平面跟着「多层墨迹」跑，探针测的是
  「按错误平面滚动」，**不构成对 13 的检验**。
- **diag29b（只用单层墨迹列，<=3 vox 厚，迭代截尾鲁棒拟合）**：8 个 patch **全部被拟合拒绝**
  （斜率 > 0.35，或单层列不足 200）。单层列数 0–405；可拟合者中位残差 **0.45–1.45 vox**。

两条无效探针合起来的真实结论：
1. **在 80×128×128 窗口尺度上，承载墨迹的纸面不是单张平面**：即使用单层列，平面残差已达
   0.45–1.45 vox，需要 >0.35 的斜率。⇒ 全局仿射展开（unwarp by plane）这一实现形式**不成立**，
   13 号假设必须落在**逐列高度场**（12b 的形态）或带曲率的局部面片拟合上，不能靠平面。
2. 多个 patch 单层列数为 0：每个含墨列在 z 上跨度 >3 vox ⇒ 半厚 2 vox 契约下墨迹体素
   常跨两层 ⇒ 「哪一层承载这个字」在多层层叠处是**列级歧义**，这与 12c 的「argmax 落到另一条结构」
   互相印证。
3. 因此 13 号的下一步不是重采样探针，而是 **12b 的逐列高度头**（用官方 surface 高度场监督，
   在 80 z 窗口契约下重训），并把评估限制在**单层列子集**上（几何良定义处），再报 within-2/5/10。
   若单层列子集上 within-5 仍 <0.70，才能对机制本身闭合。

复现：`python diag29_sheet_unwarp_probe.py`（→ /tmp/diag29.json）、`python diag29b_unwarp_singlelayer.py`（→ /tmp/diag29b.json）。

### 10.8.7 12b 的廉价形态先做掉：逐列 1D 高度头在域内也学不到纸层（14 号闭合）

10.8.6 把 12b 定为「逐列高度头」。先用最便宜的形态检验它是否可能：每个含墨列取一条 z 向强度剖面
（归一化 + sigma=1/2.5/5 三个平滑尺度，逐列标准化），1D CNN（3x conv k=9, 32ch）输出 z 上的分布，
预测取 soft-argmax。**目标和评估列都是单层墨迹列**（<=3 vox 厚，几何良定义），
**留一卷交叉验证**（4 折，分类器从未见过被评卷）。

| 留出卷 | n 列（单层） | MAE (vox) | within-2 | within-5 | within-10 |
|---|---|---|---|---|---|
| PHerc. 0139 | 359/405/398 | 47.5-58.7 | 0.013-0.089 | **0.039-0.116** | 0.067-0.133 |
| PHerc. 0500P2 | 394/168/271 | 26.4-33.3 | 0.012-0.048 | **0.060-0.125** | 0.119-0.203 |
| PHerc. 0814 | 125/67/243 | 24.6-28.6 | 0.030-0.053 | **0.088-0.136** | 0.176-0.254 |
| PHerc. 1667 | 105/254/151 | 22.7-31.7 | 0.031-0.053 | **0.071-0.095** | 0.122-0.248 |

训练侧（diag30b，300 epoch，逐列标准化）：train SmoothL1 由 26.4 降到 **10.3 vox**，
预测 std 由 0.27 收敛到 **16.4**（目标 std 22.3）——**不是塌缩成常数**，是真的学到了某种响应，
但它**几乎不携带卷间可迁移的纸层位置**。

两条附带事实（同样是结论）：
1. **几何良定义的列极少**：单层列 435-1,162/卷，而含墨列 8k-37k/卷 ⇒ 可严格评的靶子只占墨迹列
   **约 3-9%**；其余列墨迹在 z 上跨 >3 vox（半厚 2 vox 契约下通常跨两层）。
2. 该形态的 within-5（0.022-0.136）**远差于**零样本高度头（0.250-0.467）。同一批列上，
   「专门在域内训练的 1D 剖面头」不如「在别的卷上训练的 3D 头」⇒ 纸层信息不在竖直剖面里，
   **必须在横向上下文里**。这与 10.8.4 第 1 条（单体素强度不含墨迹信息、模型靠介观纹理）同向。

**结论**：14 号假设（逐列 1D 剖面高度头）**闭合**；12b 收窄为「**必须用 3D 横向上下文**的高度头」，
其判据（单层列子集 within-5 >= 0.70）不变。这也解释了为什么任何「先纵向找层」的低成本方案在本项目上
反复失败——不是实现粗糙，而是信息不在那个方向上。

复现：`python diag30_sheet_head_inkcontract.py`（-> /tmp/diag30.json）、`python diag30b_sheet_head_v2.py`（-> /tmp/diag30b.json）。

## 11. 纸层定位的四条路线横向对照（2026-12-30，机制层结论）

10.8 把 12b 收窄成「必须用 3D 横向上下文的高度头」。这一节把它、以及此前三条更便宜的路线，
放在**同一批列**（单层墨迹列，≤3 vox，几何良定义）上横向量，并给出「哪一层瓶颈」的判定。

### 11.1 四条路线

| 路线 | 脚本 | 域内拟合 | 跨卷 within-5 | 说明 |
|---|---|---|---|---|
| 手工 Hessian 板状响应（argmax z） | diag26 | — | **0.011-0.458** | 逐列取 Frangi 板响应的最大 z |
| 逐列 1D 剖面 CNN | diag30 / diag30b | train SmoothL1 10.3 vox | **0.022-0.136** | 只用该列的 z 向强度剖面 |
| 3D U-Net 高度头（契约内监督，留一卷） | train_ink_sheet_h3d | train loss 0.021-0.023 ≈ **1.7 vox** | **0.134**（留 0814）/ **0.162**（留 0139） | 目标=单层墨迹列质心，sigmoid 有界回归 |
| run4 表面头零样本 + 校准上限 | diag32 | — | raw **0.163** / offset **0.298** / affine **0.224** | offset=逐 patch 去中位；affine=逐 patch 最小二乘（不可部署，只测上限） |

（以上全部是 60-80 体素窗、约 9 um 采样、24 fps 无关的静态体素；within-5 指 5 体素、约 45 um。）

### 11.2 三条读法

**1. 目标定义没问题，模型也确实学得会。** 3D 头在**域内**把单层墨迹列的层高拟合到**约 1.7 vox**
（train loss 0.021-0.023，归一化单位 ×79）。这说明「纸层位置」是一个良定义、可拟合的量，
10.8 里 1D 头的失败确实只是输入形态不够（竖直剖面不含横向纹理）。

**2. 跨卷几乎零迁移，且失败形态是「认错层」不是「糊了」。** 留一卷时 within-5 只有 0.134-0.162，
而**逐 patch 中位有符号误差 26-33 vox**、within-2 仅 0.07-0.09 —— 这不是「精度差一点」，
而是**预测落在另一层或另一圈的层上**（双峰分布）。同向证据：diag32 里去中位后 within-5 从 0.163 翻到
0.298，说明相当一部分误差就是一个整体偏移；但 oracle 仿射也只有 0.224 ⇒ 形状本身只部分共享。

**3. 便宜路线全部到不了可用线。** 12b 的判据是 within-5 >= 0.70；目前最好的**可部署**结果是
零样本 + 逐 patch 去中位 0.298，最好单卷 0.428（PHerc. 0500P2）。即使给 oracle 线性校准也停在 0.22-0.38。
⇒ **瓶颈不在头、不在目标、不在容差、也不在配准**，而在**跨卷外观**：
逐体素强度几乎不含纸层信息（diag28 raw AUC 0.407-0.618），网络靠的是介观纹理，
而介观纹理是**卷特异的**（纸层对比度 0.077-1.442，diag27）。

### 11.3 因此下一步该做什么（按性价比排序，均带预注册否证）

1. **顺序一致的层指派（结构化）**。证据 2 说失败是「认错层」：与其逐列回归，不如让模型/patch
   输出**单调的一叠层号**（z 序、连续、不交叉），墨迹列再指派到具体层号。这正是本项目
   「相邻层不交叉」这一物理先验该出现的地方。判据：单层列子集 within-5 >= 0.70，留一卷；
   预算 4-6 h。否证：若层号指派后 within-5 仍 < 0.4，说明跨卷外观差本身压死了，转第 3 条。
2. **测试时自适应（无标签）**。目标卷自身的 CT 无标签，但可自监督（预测高度场的局部平滑/
   与强度脊一致性）。判据：目标卷 within-5 提升 >= 0.10 且 0139 不回退；预算 2-4 h。
3. **上游对比度/分辨率**。80x128x128 窗、约 9 um 采样；官方 native 是 2.4 um。若纸层信息主要活在
   <9 um 尺度，任何头都救不回来。判据：同头、2x 上采样输入，within-5 增益 >= 5 pp；预算 3-5 h。

**这条链同时解释了读字侧的卷间差异**：墨迹检测 AUROC 在 0139/0500P2 是 0.81-0.84，在 0814/0797 掉到
0.16-0.44，而这两个卷恰好也是纸层定位最难迁移的卷。卷级外观是贯穿「墨迹检测」与「纸层定位」的同一个变量。

### 11.4 复现

```bash
cd /mnt/win/vesuvius/outputs/round150-20261226/sB_surface
# 3D 头（契约内监督，留一卷交叉验证）
/mnt/win/vesuvius/.venv/bin/python -B train_ink_sheet_h3d.py --holdout PHerc0814 --steps 4000
/mnt/win/vesuvius/.venv/bin/python -B train_ink_sheet_h3d.py --holdout PHerc0139 --steps 4000
# 零样本表面头 + 三种校准上限
/mnt/win/vesuvius/.venv/bin/python -B diag32_calibrated_sheet.py
```

**踩坑记录（重要，后续复现必看）**：
- `HReg(input_depth=1, stem_channels=16, base_channels=32, head_channels=64)`：**必须显式给全参数**。
  写 `HReg(1,1)` 会构造出 stem_channels=1、head 只输出 1 通道的退化网络，训练 loss 貌似正常（≈0.09）
  但其实是在拟合近常数，评估 pred_std=0.0。
- 头是**直接回归**（1 通道 = 归一化高度），不是 soft-argmax；照 `train_surface_hreg.py` 抄 forward 即可。
- 评估里**不要再乘一次 (S-1)**：第一次写时在 `e = pz[sel]*(S-1) - gt` 里重复缩放，MAE 直接虚高 79 倍
  （2969 vox），排查靠「MAE 不该超过窗高 79」这条常识。
- 监督掩码要用 `cnt<=3` 的**单层列**：用全部含墨列时，多圈墨迹的列质心落在两层之间，是错的监督，
  域内 loss 卡在 0.16-0.29 下不去；换成单层列后 4k 步内降到 0.021。
- 跨脚本 import 别 `from train_surface_hreg import HReg`：那个模块顶层跑 argparse，import 就会报
  `error: the following arguments are required: --include-dirs, --out-dir`。把类内联。

## 12. 2026-12-30 晚：误差被分解为「形状」与「平面」（零样本，4 卷 16 patch）

第 11 節把瓶颈归到跨卷外观。这一节把它再拆一层：**同一个零样本头（run4 step9000 EMA），误差里有多少是纸层的形状，多少只是深度坐标框架（平面）。**

| 处理 | within-5（GT 单层列） | 说明 |
|---|---|---|
| 原始预测 | **0.148** | diag32/34 同一基线 |
| 去单一标量偏移 | 0.325 | diag34 |
| per-patch 最优平移（±60 vox 稠密扫描） | 0.413 | diag34；最佳平移中位 **18.0 vox ≈ 一个层间距** |
| 拟合一条**误差平面**（3 参数，oracle） | **0.692** | diag36 |
| **预测与 GT 各自去自己的平面** | **0.683** | diag37；shape MAE **3.6–5.3 vox**，逐卷 0.666 / 0.698 / 0.688 / 0.779 |
| 输入自跟踪平面（无标签，邻列互相关积分） | 0.169 | diag38，**失败**：平面相关 0.738 但积分漂移，within-5 崩塌 |
| 从预测做岭回归去平面（无标签） | 0.016–0.417 | diag36 `ridge` / `plane_ridge`，**失败**：预测本身不含平面信息 |

读法（三条，按证据强度排序）：

1. **形状跨卷可迁移，平面不可。** 两场各自去平面后 within-5 从 0.148 升到 0.683，形状 MAE 只有 3.6–5.3 vox；而误差平面能解释 85% 方差、逐 patch 平面参数（c0 深度原点 + c1/c2 倾斜）差异很大（|Δc0| 中位 2.1–12.4 vox）。⇒ 头学到的是「纸层怎么起伏」，没学到「这窗在卷里的深度坐标」。
2. **平面不能从预测里读回来。** 用预测自身做特征回归平面（ridge/plane_ridge）全部退化到 0.0–0.42：预测是常量偏置的，没有可供估计的帧信息。⇒ 这一项必须由**输入侧注册**提供，不能靠后处理。
3. **朴素邻列互相关跟踪不够。** diag38 的 ±6 vox 逐步积分方案平面相关 0.738 但累积漂移；要真做得用经典层跟踪（分割 → 逐层拟合曲面 → 全局一致化），不是局部 xcorr 积分。

这条分解同时解释了此前几个负结果为什么必然失败：光度增广（run5）、per-crop 归一化（run8 `--per-crop-norm`）、逐 crop loss 归一化都在改「形状/外观」，而缺的是「帧」，所以再怎么调都不动 0.15 这个量级。

**下一个可执行动作（预注册）**：把输入侧的深度帧注册做成独立组件——在窗口内用层分割（z 向剖面的峰/谷 + 连通域）拟合 2–3 张平滑曲面，取「离墨迹带最近的那张」作为参考面，把预测整体减去该面再与 GT 比较。判据：若跟踪面能把 within-5 提到 ≥0.45，则说明帧可以从输入恢复，剩余差距才是真正的形状/外观问题；若仍 <0.30，则平面必须由外部几何（卷轴展开模型 / 相邻窗配准）提供。

复现命令：

```bash
cd /mnt/win/vesuvius/outputs/round150-20261226/sB_surface
/mnt/win/vesuvius/.venv/bin/python -B diag36_error_plane.py     # oracle 误差平面 0.692 / ridge 0.016
/mnt/win/vesuvius/.venv/bin/python -B diag37_shape_vs_plane.py   # 各自去平面 0.683
/mnt/win/vesuvius/.venv/bin/python -B diag38_plane_tracking.py --patches 2 --step 4  # 朴素跟踪 0.169（失败）
```

边界：全部为**零样本 + 无标签评估**在 4 个未见卷的 16 个 patch 上，GT 只用单层墨迹列（cnt≤3）计分，不参与拟合；平面类数字是上限/诊断，不是可提交的端到端指标。

## 13. 2026-12-30 深夜：帧的哪一半可恢复？——平面可部分恢复，绝对深度不可（含负结果）

第 12 节把误差拆成「形状 0.683 / 平面 0.148」。这一节按预注册方案实测**输入侧注册能否补上平面**，并把不可恢复的那一半定位到具体量。

**方法（diag39）**：z 向剖面平滑 → 每列局部极大（候选板层）→ 以窗口中心为种子做 **BFS 脊线生长**（邻列只接受 |Δz| ≤ 4 vox 的峰），得到**单一板层曲面 Z(y,x)**（覆盖率 **0.971**，不是 diag38 那种局部 lag 积分，因此不会漂移）→ 对 Z 拟合抗差平面 A → 把预测重参考到该帧：`rebuilt = pred − plane(pred) + A`。

| 处理 | within-5（GT 单层列，4 卷 16 patch） | 含义 |
|---|---|---|
| 原始预测 | 0.148 | 基线 |
| 重参考到跟踪平面 + **oracle 标量** | **0.405** | 逐卷 0.477 / 0.424 / 0.168 / 0.552；帧形状确实被跟踪到 |
| 重参考到跟踪平面 + **跨 patch 标量（可部署）** | **0.152** | 与原始无差别 ⇒ 标量不可由输入确定 |
| 重参考到跟踪**曲面**（非平面）+ oracle 标量 | 0.333 | 用整张板层曲面反而更差（追踪噪声进帧） |
| oracle 误差平面（上界，diag36） | 0.692 | 帧完全正确时的上限 |

**跟踪平面与误差平面的相关系数 = −0.885**（负号是约定：A 就是 GT 侧的帧，误差平面是它的相反数）⇒ 跟踪到的平面**是**正确的深度帧，只是平移量未知。

**不可恢复的那一半是什么（diag40）**：对每 patch 的误差去掉最优平面后，残差中位绝对值只有 **3.37 vox**（= 第 12 节的形状残差）；剩下的常数项 `c0` 中位 **10.66 vox**，除以该卷板层周期（10.5 / 11.0 / 13.0 / 15.0 vox）为 **0.12 / 0.88 / 1.11 / 1.24 个周期**，逐 patch 折叠到周期上的圆统计集中度 **R = 0.311**（1 = 完全量化，0 = 无结构）。

⇒ 结论（三条）：

1. **帧的倾斜/形状可以无标签恢复**（0.148 → 0.405），BFS 脊线生长是可行机制：覆盖率 97%，平面与真实帧相关 −0.885。
2. **帧的绝对深度不可由单个 crop 确定**：它约等于**一个板层周期**（10–15 vox），但只**部分**量化（R = 0.31），所以不能靠「吸附到最近板层」解决；换标量到 0.152 就是证明。
3. 因此这一项必须由**卷级几何**提供——即摊平（unrolling）阶段给出的全局深度模型 / 相邻窗配准，而不是逐 crop 推理或更强的头。这也解释了为什么所有「逐 crop」的招式（光度增广、per-crop 归一化、逐 crop loss、斜率加权、TTA、脊线帧）都停在 0.15–0.40 这一段。

**预注册的下一步（改口）**：不再追「crop 内注册」，改为**卷级帧配准**：① 同一卷相邻 crop 之间用板层曲面做链式拼接（脊线生长已可用，覆盖率 97%）；② 把整卷的相对深度累积成一个全局帧，再在本 crop 上取该帧的局部切片作参考面；③ 判据改为「卷级配准后 within-5 ≥ 0.55」。这是一个**摊平/建模层**的任务，属于本项目扫描→建模→展开的主干，而不是墨迹检测分支。

复现：

```bash
cd /mnt/win/vesuvius/outputs/round150-20261226/sB_surface
/mnt/win/vesuvius/.venv/bin/python -B diag39_ridge_plane.py --patches 4   # 0.405 oracle-scalar / 0.152 cross-patch
/mnt/win/vesuvius/.venv/bin/python -B diag40_period_quantisation.py --patches 4  # c0 10.66 vox, R 0.311
```

边界：零样本、无标签、4 个未见卷 16 patch；0.405 / 0.692 均为诊断数字（含 oracle 标量），**不是**可提交指标。

## 14. 2026-12-30 收尾：缺的那一半是「板层混叠（aliasing）」，不是帧记账

第 13 节留下一个问题：帧的绝对深度项（约一个板层周期）到底是（a）窗口坐标记账问题，还是（b）模型真的看错板层？这一节用 patch 自带的几何元数据直接排除（a）。

**数据侧事实（`stage2_multiscroll_data` 的 npz `meta`）**：每个 patch 带 `crop_bbox_zyx`、`flat_y0/flat_x0`、`voxel_um=9.596`、`volume_scale=2`；相邻 patch（如 0139 `p00`/`p01`）在 flat 空间平移 **64 vox**（128 窗口、50% 重叠），z 原点只差 **5 vox**。⇒ 窗口的原点信息**是已知的**，理论上可把局部高度换回全局。

**检验**：把第 13 节的逐 patch 常数 `d = median(cen − A)`（A = BFS 跟踪板层平面）与各自 patch 的 `crop_bbox_zyx[0]` 对齐（25 patch / 4 卷）：

| 量 | 值 |
|---|---|
| corr(d, z0) 全池 | **0.003** |
| d 全池 std | **23.86 vox** |
| 逐卷 d_std（0814 / 0139 / 0500P2 / 0841） | 10.96 / 27.74 / 9.80 / 29.04 vox |
| 逐卷 corr(d, z0)（6 patch 级） | −0.50 / −0.01 / −0.59 / −0.48 |

⇒ `d` 与窗口 z 原点**无关**（全池相关 0.003），所以这不是坐标记账能消掉的常数；它是**逐窗口约 1–2 个板层周期（10–29 vox）的、方向随窗口变**的错位。

**解释**：BFS 的种子取「离预测中位高最近的那条板层」，因此跟踪到的板层身份是**由预测自己选的**；即便如此 `d` 仍散开 ±24 vox ⇒ 说明**预测在不同窗口锁定到不同的板层**——这是**周期性纹理上的混叠（aliasing）**：纸层在 z 向近似周期序列（本池实测周期 10.5–15 vox），网络看到的是「某条板层」，但**无法确定是哪一条**；第 13 节的圆统计 R = 0.311 正对应「部分量化但不整齐」。

这解释了三件事：

1. 为什么形状项很好（3.4 vox）而绝对项很差（0.148）：形状是被纹理**调制**的，绝对相位不是。
2. 为什么所有「逐 crop」招式都停在 0.15–0.40：混叠是**信息缺失**，不是容量或正则问题；加数据、加增广、改损失都不会改变一个周期内的多解。
3. 为什么 TTA 只有 +0.03：翻转平均没有提供任何**新的相位信息**。

**两条出路（下一阶段预注册，按代价排序）**

| 方案 | 做法 | 判据 | 代价 |
|---|---|---|---|
| **A. 目标改成「相对板层」** | 标签从「窗口内绝对高度」改为 `cen − Z_track`（相对最近板层曲面的残差），预测在相对域学习，推理时再用跟踪面还原 | 留一卷 zero-shot within-5 ≥ 0.55（相对域 within-3 ≥ 0.7） | 预处理加 BFS 跟踪（0.75 s/patch），训练一次 |
| **B. 卷级全局帧** | 用 `crop_bbox` + 50% 重叠把相邻窗口的板层曲面链成整卷帧，取本窗口局部切片作参考 | 同上，且要求跨窗口一致（相邻窗口预测差 < 5 vox） | 需读整卷 zarr（算力/time 大） |

**结论（本轮最终）**：Progress 12 月轮可提交的诚实结论是——**表面高度分支的剩余误差已被定位为「周期性板层的相位混叠」，是信息缺失而非模型容量问题**；下一步按 A 方案（相对板层目标）实现，B 方案作为卷级兜底。本轮不宣称跨卷泛化已解决。

复现：

```bash
cd /mnt/win/vesuvius/outputs/round150-20261226/sB_surface
/mnt/win/vesuvius/.venv/bin/python -B diag41_scroll_calibration.py --patches 6  # 0.126 raw / 0.446 oracle / 0.114 per-scroll calib
/mnt/win/vesuvius/.venv/bin/python -B - <<'PY'   # d 与 z0 的相关性（§14 表）
import json,numpy as np,os
d=json.load(open('/tmp/diag41.json'))['patches']; root='/mnt/win/vesuvius/outputs/3dink_train_20261224/stage2_multiscroll_data'
rows=[(r['scroll'], r['d'], json.loads(str(np.load(os.path.join(root,r['scroll'],'npz','patches',r['patch']),allow_pickle=False)['meta']))['crop_bbox_zyx'][0]) for r in d]
print(np.corrcoef([x[1] for x in rows],[x[2] for x in rows])[0,1])
```

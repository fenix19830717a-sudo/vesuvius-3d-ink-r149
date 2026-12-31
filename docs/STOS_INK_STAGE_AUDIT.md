# 墨迹阶段（Ink Detection）审计 — 2026-12-31

范围：本机墨迹资产、官方 STOS 模型可用性、输入/输出契约、污染与评测可行性、带宽账本、下一步最小实验。
结论先行：**模型侧已可运行（官方 STOS，MIT，98 MiB，下载排队中）；监督数据侧不可用（本地标签是粗区域掩膜，官方笔画级标签在 HF buckets 需鉴权）；评测侧无未见卷墨迹标签。** ⇒ 墨迹阶段现在只能做「工具链打通 + 域内合理性检查」，不能产出跨卷泛化数字。

## 1. 本机墨迹资产盘点

| 路径 | 内容 | 判定 |
|---|---|---|
| `/mnt/win/vesuvius/ink-dataset/aligned/phercparis4-w01/phercparis4-w01_inklabels.zarr` | zarr v2，数组 `0` shape (21,12650,9100) uint8，chunks (21,128,128)，blosc-zstd；仅 channel 10 有数据 | **粗区域掩膜**（见 §2） |
| `/mnt/win/vesuvius/ink-dataset/phercparis4/_s3_2d_labels_backup_inklabels.zarr` | 2D 标签备份 | 未评估 |
| `/mnt/win/vesuvius/ink-dataset/phercparis4/_s3_2d_labels_backup_supervision_mask.zarr` | 监督掩膜 | 未评估 |
| `/mnt/win/vesuvius/ink-dataset/phercparis4/w00_20231016151002/{x,y,z}.tif + meta.json + volume_source.txt` | tifxyz 表面段 + 体积来源 | 可用于 `--tifxyz` 路径 |
| `/mnt/win/vesuvius/ink-dataset/0139/w016_2025010815/meta.json` | 仅元数据，无 tif | 不可用 |
| `/mnt/win/vesuvius/ref_ink/w025_official_1.129um_mrg20736.tif`、`w025_official_2.399um_autoresearch.tif`（+2 jpg，共 101 MB） | 官方 2D 墨迹图（Paris4 w025） | **唯一像样的墨迹标签**，待与体积坐标对齐 |
| `/mnt/win/vesuvius/cache/PHerc0009B/surface-9.362um-t2.zarr`、`PHerc0139/20250521125136-8.640um-1.2m-116keV-masked.zarr` | 表面/体积缓存 | 体积缓存可用于推理 |
| `/mnt/win/vesuvius/volume_cache/s3/vesuvius-challenge-open-data/PHercParis4/volumes/20260411134726-2.400um-0.2m-78keV-masked.zarr` | **只有 level 2**（9.6 µm），shape [18946,8174,8174]，chunks 128³，uint8，compressor null，1486 chunk（部分下载，2.9 GB） | 可直接被 `try_open_raw_zarr` 打开，但**分辨率与 STOS 训练不匹配**（见 §4） |
| `/mnt/win/vesuvius/lexicon`（26 MB）、`label_web`（412K）、`unfold_real`（1.7 MB） | 词典/标签/展开工具 | 与墨迹训练无直接关系 |

## 2. 本地 aligned 标签语义：**不是笔画级墨迹**（证伪）

- 标签 zarr 磁盘总计仅 **598 KB**，99×72=7128 个 chunk 全在但绝大多数为空；非零 chunk **131 个**，ink 像素 **1,030,124**。
- 覆盖率分布（非零 chunk 内）：min 0.09 / p25 0.40 / 中位 0.49 / p75 0.59 / max 0.78 —— 这是**大面积实心区域**的统计特征，笔画级墨迹覆盖率通常 ≪0.1。
- attrs：`format=aligned-public-level2-zmean4-21slice-v1`，`output_resolution_um_zyx=[9.6,9.6,9.6]`，`source_resolution_um_zyx=[2.4,9.6,9.6]`，`source_shape_zyx=[109,12650,9100]`，`source_z_slice=[13,97]`，z_pool=「21 complete means of 4 source planes」，`source_surface_volume_level=2`，`online_validation=false`。
- **ASCII 定性**：非零 chunk 呈现大块实心区域 + 平滑边界（12_48 覆盖 0.78、13_48 覆盖 0.49、3_59 是覆盖 0.09 的对角线），无笔画/字形结构。
- **对齐探针 inconclusive**：12_48（ink_frac 0.775）体对比度峰在 z=43/44/103/104（负），14_35（0.759）峰在 z=22–26（正），方向不一致 ⇒ 无法用「标签区 = 高对比度」建立对应关系。
- 其余 20 个通道全 0（输入体数据从未下载）。

⇒ **判定：本地 aligned 标签是粗区域/生长带掩膜，不能当笔画级监督**。墨迹阶段的可信标签只剩 `/mnt/win/vesuvius/ref_ink/` 的官方 2D 图（Paris4 w025）。

## 3. 官方 STOS 模型（关键发现）

- HF `scrollprize/stos`（**MIT**，public，2026-12-05）：`stos-25.57m-linear-fs4.pt` **102,396,684 B**（EMA teacher，25.57M 参数，residual 3D U-Net + linear ink head，`field_stride=4`，`update=100000`），附 `SHA256SUMS`。
- 训练数据 = **6 卷公开卷**：PHerc1667 / PHerc0139 / PHercParis4 / PHerc0814 / PHerc0009B / **PHerc0500P2**；标签为 3D scribble + grown-region，位于 `https://huggingface.co/buckets/scrollprize/datasets/tree/stos`（`stos_ink_labels.parquet` 294 MiB / 19,094 行、`manifest.json`）。
- **污染警告**：**PHerc0500P2 = 我们的 R67 评测卷** ⇒ 任何基于 STOS 的墨迹结果在 R67 上**不是未见卷**；**R68（PHerc0841B）不在 STOS 训练集**，是合法未见卷。
- 标签可访问性：`scrollprize/datasets` HF API **401（需鉴权）**，`scrollprize.s3.amazonaws.com/datasets/stos/...` **404** ⇒ 官方笔画级标签当前**取不到**。
- 官方推理：`python -m vesuvius.ink_detection.stos.infer --checkpoint … --volume <zarr URL> --bbox z0 y0 x0 z1 y1 x1 --out pred.ome.zarr`（`--output-stride 4` 写 CT level-2 网格）；或 `--tifxyz <segment> --out pred.tif`。微调需 8 GPU torchrun（`--updates 100000`）。

## 4. 本机推理栈与输入契约

- `import vesuvius` → `/mnt/win/vesuvius/villa/vesuvius/src/vesuvius/__init__.py`；`vesuvius.ink_detection.stos` 与 `…stos.infer` **import OK**。torch 2.10.0+cu129 / zarr 3.4.2 / numpy 2.5.5；**无 uv、venv 内无 pip**（不能按官方 `uv run --extra models` 走，直接用 `.venv/bin/python -m`）。
- `infer.py` 关键行为：`--bbox` 与 `--tifxyz` **必须二选一**（`ValueError("pass exactly one of --bbox or --tifxyz")`）；`--output-stride` 仅 bbox 路径可用；`--precision` 默认 **bfloat16**；输出 `.npz` 存 `prob_DHW/bbox_zyx/output_stride`，否则写 4 层 OME-Zarr。
- `try_open_raw_zarr(path, resolution)`（`stos/data.py:333`）只接受**本地路径**，要求 `<path>/<resolution>/.zarray` 满足：zarr_format=2、compressor=None、filters=None/[]、order=C、dimension_separator=`/`、fill_value∈{0,0.0,None}。**本机 Paris4 level-2 存储全部满足**（compressor null、separator `/`、fill_value 0、dtype `|u1`）。
- 模型 `view_side=128`、`field_stride=4`；官方示例输入是 **2.399 µm 全分辨率卷（level 0）**，`--output-stride 4` 才落到 level-2 网格 ⇒ **喂 level-2（9.6 µm）体素等于把物理尺度放大 4×，模型看到的纸层厚度从 ~4 体素变成 ~1 体素，结果不可信**。
- **V100 约束（sm70，无 bf16 硬件）⇒ 必须 `--precision float32`**，否则 autocast bf16 走不通/退化。

## 5. 带宽账本（本机出口实测 ~0.5 MB/s，并发不提升总速率）

| 项目 | 大小 | 估算 |
|---|---|---|
| STOS 权重 `stos-25.57m-linear-fs4.pt` | 98 MiB | ~3.5 min（已排队，等 backbone 结束） |
| level-0 bbox 256³（8 chunk × 2,097,152 B） | 16.8 MB | ~35 s |
| level-0 bbox 512³（64 chunk） | 134 MB | ~4.5 min |
| 官方 `stos_ink_labels.parquet` | 294 MiB | ~10 min（**但 401，取不到**） |
| backbone（atlas-mini-h，下载中） | ~2.41 GB | ETA≈16:27 |

## 6. 评测可行性（诚实结论）

- **R67**：有我们自己的表面 GT，但**在 STOS 训练集内** ⇒ 墨迹数字只能读作域内拟合。
- **R68**：STOS 未见，但**本机没有 R68 的墨迹标签** ⇒ 无法做墨迹阶段的未见卷评测。
- **本地标签**：粗区域掩膜（§2）⇒ 不能作为墨迹真值。
- ⇒ 墨迹阶段目前**没有任何一个可报告的跨卷泛化数字**；能做的只有工具链打通 + 域内合理性（Paris4 w025 官方 2D 图 vs STOS 概率投影）。

## 7. 表面阶段与墨迹阶段的交叉事实（供报告引用）

- ATLAS meta scan：14,678 行，per_scroll 含 **PHerc0841: 541**（= R68 的卷）、**不含 PHerc0500P2**（R67 的卷）。
- R68 与 ATLAS 的盒重叠（`b1_atlas_mini_h/results/r68_atlas_overlap.json`）：**30 crop 中 11 个 seen / 19 个 unseen**；seen = r68_00/01/09/13/14/15/19/20/27/28/29；最高重叠 best=1.0（r68_09 8 hits、r68_13 7 hits、r68_19 7 hits、r68_20 4 hits），seen 组平均 best 0.358。
- ⇒ atlas-mini-h 在 R68 上的数字**必须按 seen/unseen 拆分报告**；R67 对 ATLAS 完全未见。

## 8. 遗留风险

1. STOS 权重未落盘前，所有墨迹结论都是计划而非结果。
2. 官方笔画级标签 401 —— 若要真正训练墨迹模型，需要 YG 提供 HF token 或手动下载 `stos_ink_labels.parquet`。
3. 本机 level-0（2.4 µm）体数据**一份都没有**，任何真实推理都要先抓 chunk；带宽与 backbone/STOS 下载竞争。
4. 若最终用 STOS 在 R67 上报数，必须标注「R67 在 STOS 训练集内」。
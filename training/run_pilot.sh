#!/usr/bin/env bash
# ============================================================
# 纯 CT 单通道 Pilot 完整运行脚本
# Phase 0: CPU Dry-run (数据加载验证)
# Phase 1: 单步前向/反向/优化器 (合成张量，随机初始化) - 固定 seed 复现
# Phase 2: Checkpoint 首层适配 (ckpt_012000 → 单通道)
# Phase 3: V100 短跑 (加载适配权重，50 步 FP32) - 依赖可用 GPU
# ============================================================
set -euo pipefail
# 系统 CUDA 12.8 的 LD_LIBRARY_PATH 会遮蔽 torch cu129 自带库，统一清理
unset LD_LIBRARY_PATH CUDA_HOME || true

# 使用 clean venv (含 torch，CUDA 可访问 V100)
# 注意: <VESUVIUS_ROOT>/.venv 存在 NVML 不可用问题，已禁用
PY="/tmp/vesuvius_r12_clean_venv/bin/python"
TRAIN_PY="<VESUVIUS_ROOT>/.venv/bin/python"  # 含 vc_reader/numba/accelerate，Phase 3 专用
export NUMBA_CACHE_DIR="/tmp/numba_cache"
export NUMBA_DISABLE_JIT=0
mkdir -p /tmp/numba_cache

# 使用本地缓存避免 NTFS sqlite 问题
export VC_READER_CACHE_DIR="/tmp/vc_reader_cache"
mkdir -p /tmp/vc_reader_cache

ROOT="<HOME>/aitech/vesuvius_3d_ink"
WORKDIR="${ROOT}/outputs/round149-20261219/train2"
cd "${WORKDIR}"

LOG="test.log"
STATUS="STATUS.md"
CKPT_SRC="<VESUVIUS_ROOT>/runs/ink_full3d/ckpt_012000.pth"
CKPT_ADAPTED="pilot/ckpt_012000_adapted.pth"
CONFIG="pure_ct_pilot.json"
VILLA_SRC="<VESUVIUS_ROOT>/release/vesuvius_3d_ink/vendor/villa/vesuvius/src"

echo "===== $(date) Pilot 启动 =====" | tee -a "${LOG}"
echo "Python: ${PY}" | tee -a "${LOG}"
echo "VILLA_SRC: ${VILLA_SRC}" | tee -a "${LOG}"

# ------------------------------------------------------------
# Phase 0: CPU Dry-run (配置解析 + 模型实例化验证)
# 跳过完整数据加载（S3/NTFS sqlite 问题），改为验证配置与模型架构
# ------------------------------------------------------------
echo "===== Phase 0: CPU Dry-run (配置/模型验证) =====" | tee -a "${LOG}"
"${PY}" -c "
import sys
sys.path.insert(0, '${VILLA_SRC}')
from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.models.model import make_model
import json

with open('${CONFIG}') as f:
    cfg = json.load(f)

# 验证配置关键字段
assert cfg['mode'] == 'full_3d', f'mode 应为 full_3d, 实际: {cfg[\"mode\"]}'
assert cfg['in_channels'] == 1, f'in_channels 应为 1, 实际: {cfg[\"in_channels\"]}'
assert cfg['patch_size'] == [80, 128, 128], f'patch_size 不匹配: {cfg[\"patch_size\"]}'
assert cfg['batch_size'] == 1, f'batch_size 应为 1, 实际: {cfg[\"batch_size\"]}'
assert cfg['mixed_precision'] == 'no', f'mixed_precision 应为 no (accelerate FP32), 实际: {cfg[\"mixed_precision\"]}'
print('✅ 配置关键字段验证通过')

# 完整 InkConfig 解析
ink_config = InkConfig.from_mapping(cfg)
print(f'模型类型: {ink_config.model.model_type}')
print(f'模型 in_channels: {ink_config.model.in_channels}')

# 验证模型实例化 (in_channels=1)
model = make_model(ink_config)
print(f'模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M')

# 验证首层输入通道
first_conv = None
for name, module in model.named_modules():
    if hasattr(module, 'in_channels') and module.in_channels == 1:
        first_conv = (name, module)
        break
if first_conv:
    print(f'✅ 首层卷积: {first_conv[0]} (in_channels={first_conv[1].in_channels})')
else:
    print('⚠️  未找到 in_channels=1 的首层卷积')

# 验证数据配置解析 (不实例化 Dataset，避免 S3/NTFS 问题)
print(f'数据配置 mode: {ink_config.data.mode}')
print(f'数据配置 datasets 数量: {len(ink_config.data.datasets)}')
print('✅ Phase 0 通过: 配置解析正常，模型架构正确 (in_channels=1)')
" 2>&1 | tee -a "${LOG}"

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "❌ Phase 0 失败" | tee -a "${LOG}"
    exit 1
fi

# ------------------------------------------------------------
# Phase 1: 单步前向/反向/优化器 (CPU，合成张量，固定 seed 复现)
# 关键修正: 模型返回 dict {'ink': logits}，需正确提取
# 固定 seed: torch.manual_seed(42) 确保 loss 可复现
# ------------------------------------------------------------
echo "===== Phase 1: 单步前向/反向/优化器 (CPU, seed=42) =====" | tee -a "${LOG}"
"${PY}" -c "
import torch
import sys
sys.path.insert(0, '${VILLA_SRC}')
from vesuvius.ink_detection.config import InkConfig
from vesuvius.ink_detection.models.model import make_model
import json

# 固定 seed 确保可复现
torch.manual_seed(42)

with open('${CONFIG}') as f:
    cfg = json.load(f)

# 完整 InkConfig 解析
ink_config = InkConfig.from_mapping(cfg)

# 验证模型实例化 (in_channels=1)
model = make_model(ink_config)
model.train()

# 优化器
opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)

# 简化损失: BCEWithLogitsLoss (target 形状需与 logits 匹配)
# target: [B, 1, D, H, W] 或 [B, D, H, W] (自动广播)
loss_fn = torch.nn.BCEWithLogitsLoss()

# 合成 batch
B, C, D, H, W = 1, 1, 80, 128, 128
image = torch.randn(B, C, D, H, W)
target = torch.zeros(B, 1, D, H, W)
target[:, :, 30:50, 40:80, 40:80] = 1.0  # 中心区域有标注

# 前向: 模型返回 dict {'ink': logits}，需提取
output = model(image)
logits = output['ink'] if isinstance(output, dict) else output
print(f'Logits 形状: {logits.shape}, Target 形状: {target.shape}')

# 验证形状匹配
assert logits.shape == target.shape, f'形状不匹配: logits {logits.shape} vs target {target.shape}'

loss = loss_fn(logits, target)
print(f'Loss: {loss.item():.6f}')
assert torch.isfinite(loss), 'Loss 非有限值'

# 反向
opt.zero_grad()
loss.backward()

# 检查梯度
grad_finite = True
for name, param in model.named_parameters():
    if param.grad is not None:
        if not torch.isfinite(param.grad).all():
            print(f'❌ 梯度非有限: {name}')
            grad_finite = False
if not grad_finite:
    raise RuntimeError('存在非有限梯度')

# 优化器步进
opt.step()
print('✅ Phase 1 通过: forward/backward/step 均正常，Loss 有限，梯度有限')
" 2>&1 | tee -a "${LOG}"

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "❌ Phase 1 失败" | tee -a "${LOG}"
    exit 1
fi

# ------------------------------------------------------------
# Phase 2: 适配 checkpoint 首层权重
# ------------------------------------------------------------
echo "===== Phase 2: 适配 checkpoint (ckpt_012000) =====" | tee -a "${LOG}"
if [ ! -f "${CKPT_SRC}" ]; then
    echo "❌ 源 checkpoint 不存在: ${CKPT_SRC}" | tee -a "${LOG}"
    exit 1
fi

"${PY}" adapt_checkpoint.py "${CKPT_SRC}" "${CKPT_ADAPTED}" --verify 2>&1 | tee -a "${LOG}"

if [ ${PIPESTATUS[0]} -ne 0 ]; then
    echo "❌ Phase 2 失败" | tee -a "${LOG}"
    exit 1
fi

# ------------------------------------------------------------
# Phase 3: V100 短跑 (50 步 FP32，batch=1)
# 依赖 clean venv 可访问 V100；若 GPU 不可用则标记跳过
# ------------------------------------------------------------
echo "===== Phase 3: V100 短跑 50 步 (FP32 真实标签, PHercParis4 w00) =====" | tee -a "${LOG}"

if [ ! -x "${TRAIN_PY}" ]; then
    echo "❌ Phase 3 训练 Python 不存在: ${TRAIN_PY}" | tee -a "${LOG}"
    echo "GPU_TRAIN_FAILED" >> "${STATUS}"
else
    # 记录起止 GPU 状态
    nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv,noheader | tee -a "${LOG}" || true

    # 关键环境修复: 系统 LD_LIBRARY_PATH 指向 CUDA 12.8，会遮蔽 torch cu129 自带驱动库，
    # 导致 ImportError / NVML 错误。清掉后 .venv 可正常访问 V100。
    set +e
    env -u LD_LIBRARY_PATH -u CUDA_HOME         CUDA_VISIBLE_DEVICES=0         NUMBA_CACHE_DIR="${NUMBA_CACHE_DIR}"         VC_READER_CACHE_DIR="${VC_READER_CACHE_DIR}"         PYTHONPATH="${VILLA_SRC}"         "${TRAIN_PY}" -B run_phase3_v100.py "${CONFIG}" 2>&1 | tee -a "${LOG}"
    TRAIN_EXIT=${PIPESTATUS[0]}
    set -e

    nvidia-smi --query-gpu=timestamp,name,memory.used,memory.total,utilization.gpu --format=csv,noheader | tee -a "${LOG}" || true

    if [ ${TRAIN_EXIT} -ne 0 ]; then
        echo "❌ Phase 3 训练退出码: ${TRAIN_EXIT}" | tee -a "${LOG}"
    elif grep -q "PHASE3_V100_OK" "${LOG}"; then
        echo "✅ Phase 3 完成" | tee -a "${LOG}"
    else
        echo "❌ Phase 3 未输出完成标记" | tee -a "${LOG}"
    fi
fi

# ------------------------------------------------------------
# 生成 STATUS.md
# ------------------------------------------------------------
echo "===== 生成 STATUS.md =====" | tee -a "${LOG}"
cat > "${STATUS}" << EOF
# Pilot 执行状态

## 环境
- 日期: $(date)
- 工作目录: ${WORKDIR}
- 配置: ${CONFIG}
- 源 Checkpoint: ${CKPT_SRC}
- 适配后 Checkpoint: ${CKPT_ADAPTED}
- Python (Phase 0-2): ${PY} (clean venv)
- Python (Phase 3): ${TRAIN_PY} (含 vc_reader/numba/accelerate，启动前清空 LD_LIBRARY_PATH/CUDA_HOME)

## 阶段结果
EOF

# 追加各阶段结果
echo "### Phase 0 (CPU Dry-run)" >> "${STATUS}"
if grep -q "✅ Phase 0 通过" "${LOG}"; then
    echo "- ✅ 通过" >> "${STATUS}"
else
    echo "- ❌ 失败" >> "${STATUS}"
fi

echo "### Phase 1 (单步前向/反向/优化器, seed=42)" >> "${STATUS}"
if grep -q "✅ Phase 1 通过" "${LOG}"; then
    echo "- ✅ 通过 (Loss 可复现，梯度有限)" >> "${STATUS}"
else
    echo "- ❌ 失败" >> "${STATUS}"
fi

echo "### Phase 2 (Checkpoint 适配, strict load 验证)" >> "${STATUS}"
if grep -q "strict load 成功" "${LOG}"; then
    echo "- ✅ 通过 (missing=0, unexpected=0)" >> "${STATUS}"
else
    echo "- ❌ 失败" >> "${STATUS}"
fi

echo "### Phase 3 (V100 短跑 50步, FP32 真实标签)" >> "${STATUS}"
if grep -q "✅ Phase 3 完成" "${LOG}"; then
    echo "- ✅ 通过 (PHercParis4 w00 真实标签, batch=1, seed=42, 适配权重 weights_only)" >> "${STATUS}"
elif grep -q "GPU_TRAIN_FAILED\|PHASE3_GPU_UNAVAILABLE" "${LOG}"; then
    echo "- ❌ 失败 (GPU 不可用或训练失败)" >> "${STATUS}"
else
    echo "- ❌ 失败或未完成" >> "${STATUS}"
fi

# 关键指标提取
echo "" >> "${STATUS}"
echo "## 关键指标" >> "${STATUS}"
if grep -q "Loss:" "${LOG}"; then
    grep "Loss:" "${LOG}" | tail -3 >> "${STATUS}"
fi
if grep -q "PHASE3_RESULT" "${LOG}"; then
    grep "PHASE3_RESULT" "${LOG}" | tail -1 >> "${STATUS}"
fi
if grep -q "PHASE3_ARTIFACTS" "${LOG}"; then
    grep "PHASE3_ARTIFACTS" "${LOG}" | tail -1 >> "${STATUS}"
fi
python3 - "${LOG}" >> "${STATUS}" <<'PYSTAT'
import re, sys, math
txt = open(sys.argv[1], encoding='utf-8', errors='ignore').read()
# tqdm refreshes with carriage returns; dedupe by step, keep last loss for each step.
by_step = {}
for line in txt.replace('\r', '\n').splitlines():
    m = re.search(r'(\d+)/50 .*?loss=(-?[0-9]+\.[0-9]+)', line)
    if m:
        by_step[int(m.group(1))] = float(m.group(2))
steps = sorted(by_step)
if steps:
    vals = [by_step[k] for k in steps]
    finite = all(math.isfinite(v) for v in vals)
    print(f"Phase3 tqdm finite loss samples (unique steps n={len(vals)}, range={steps[0]}..{steps[-1]}, all_finite={finite}): first={vals[0]:.6f} last={vals[-1]:.6f} min={min(vals):.6f} max={max(vals):.6f}")
else:
    print("Phase3 tqdm finite loss samples: none")
PYSTAT
if grep -q "AUROC\|auroc" "${LOG}"; then
    grep -i "auroc" "${LOG}" | tail -3 >> "${STATUS}"
fi

echo "" >> "${STATUS}"
echo "## 产物路径" >> "${STATUS}"
ls -la pilot/ 2>/dev/null | head -20 >> "${STATUS}" || echo "pilot/ 目录不存在" >> "${STATUS}"

# ------------------------------------------------------------
# 生成 SHA256SUMS (覆盖全部交付文件除自身)
# ------------------------------------------------------------
echo "===== $(date) Pilot 结束 =====" | tee -a "${LOG}"
echo "===== 生成 SHA256SUMS ====="
SHA_FILE="SHA256SUMS"
> "${SHA_FILE}"
for f in \
    "${CONFIG}" \
    "adapt_checkpoint.py" \
    "run_pilot.sh" \
    "run_phase3_v100.py" \
    "DATA_ADMISSION_R149.json" \
    "DATA_ADMISSION_R149.md" \
    "D1_DESIGN.md" \
    "${LOG}" \
    "${STATUS}" \
    "pilot/ckpt_012000_adapted.pth" \
    "pilot/gradient_health.json" \
    pilot/ckpt_*.pth \
; do
    if [ -f "${f}" ]; then
        sha256sum "${f}" >> "${SHA_FILE}" 2>/dev/null || true
    fi
done
sort -k2 -u "${SHA_FILE}" -o "${SHA_FILE}"
cat "${SHA_FILE}"
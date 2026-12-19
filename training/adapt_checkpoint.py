#!/usr/bin/env python3
"""
纯 CT 单通道 Pilot：从双通道 checkpoint 适配首层权重
策略：Slice CT Channel (weight[:, 0:1]) —— 保留预训练 CT 特征提取能力
需同时切片两个键：shared_encoder.stem.convs.0.conv.weight 和 shared_encoder.stem.convs.0.all_modules.0.weight
用法：python adapt_checkpoint.py <input_ckpt> <output_ckpt> [--dry-run]
"""

import argparse
import sys
import torch
from pathlib import Path


def find_first_conv_weights(state_dict):
    """找到首层 3D 卷积权重键：5D tensor [C_out, C_in, kZ, kY, kX] 且 C_in=2"""
    targets = [
        "shared_encoder.stem.convs.0.conv.weight",
        "shared_encoder.stem.convs.0.all_modules.0.weight",
    ]
    found = {}
    for k in targets:
        if k in state_dict and state_dict[k].ndim == 5 and state_dict[k].shape[1] == 2:
            found[k] = state_dict[k].shape
    return found


def adapt_checkpoint(input_path, output_path, dry_run=False):
    print(f"[适配] 读取: {input_path}")
    checkpoint = torch.load(input_path, map_location="cpu")

    # 支持两种常见格式：直接是 state_dict，或包含在 'model'/'state_dict' 键下
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
        has_wrapper = True
        wrapper_key = "model"
    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]
        has_wrapper = True
        wrapper_key = "state_dict"
    else:
        state_dict = checkpoint
        has_wrapper = False
        wrapper_key = None

    print(f"[适配] state_dict 键数: {len(state_dict)}")

    weight_keys = find_first_conv_weights(state_dict)
    if not weight_keys:
        print("[适配] ❌ 未找到 C_in=2 的首层 3D 卷积权重，可能已是单通道或结构不同")
        return False

    for key, shape in weight_keys.items():
        weight = state_dict[key]
        print(f"[适配] 首层权重键: {key}")
        print(f"[适配] 原始形状: {tuple(shape)}  (C_out={shape[0]}, C_in={shape[1]})")

        # 切片：取 CT 通道 (索引 0)
        new_weight = weight[:, 0:1].contiguous()
        print(f"[适配] 切片后形状: {tuple(new_weight.shape)}  (C_out={new_weight.shape[0]}, C_in={new_weight.shape[1]})")

        # 同步 bias（如存在）
        bias_key = key.replace(".weight", ".bias")
        if bias_key in state_dict:
            bias = state_dict[bias_key]
            print(f"[适配] 发现 bias: {bias_key} 形状 {tuple(bias.shape)} (保持不变)")

        if not dry_run:
            state_dict[key] = new_weight

    if dry_run:
        print("[适配] --dry-run 模式，不写入文件")
        return True

    # 写回
    if has_wrapper:
        checkpoint[wrapper_key] = state_dict
        torch.save(checkpoint, output_path)
    else:
        torch.save(state_dict, output_path)

    print(f"[适配] ✅ 已写入: {output_path}")
    return True


def verify_adapted(output_path):
    """验证适配后的 checkpoint 能被纯 CT 模型 strict 加载"""
    print(f"[验证] 加载适配后 checkpoint: {output_path}")
    checkpoint = torch.load(output_path, map_location="cpu")
    state_dict = checkpoint["model"] if "model" in checkpoint else checkpoint

    import sys
    sys.path.insert(0, '<VESUVIUS_ROOT>/release/vesuvius_3d_ink/vendor/villa/vesuvius/src')
    from vesuvius.ink_detection.config import InkConfig
    from vesuvius.ink_detection.models.model import make_model
    import json

    with open('../train2/pure_ct_pilot.json') as f:
        cfg = json.load(f)

    ink_config = InkConfig.from_mapping(cfg)
    model = make_model(ink_config)

    # 尝试 strict load
    try:
        missing, unexpected = model.load_state_dict(state_dict, strict=True)
        print(f"[验证] ✅ strict load 成功: missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print(f"[验证] Missing keys: {missing[:5]}")
        if unexpected:
            print(f"[验证] Unexpected keys: {unexpected[:5]}")
        return True
    except Exception as e:
        print(f"[验证] ❌ strict load 失败: {e}")
        # 尝试非 strict 看看哪些键有问题
        missing, unexpected = model.load_state_dict(state_dict, strict=False)
        print(f"[验证] 非 strict: missing={len(missing)}, unexpected={len(unexpected)}")
        if missing:
            print(f"[验证] Missing: {missing[:10]}")
        if unexpected:
            print(f"[验证] Unexpected: {unexpected[:10]}")
        return False


def main():
    parser = argparse.ArgumentParser(description="双通道 → 单通道首层权重适配")
    parser.add_argument("input", help="输入 checkpoint 路径 (.pth)")
    parser.add_argument("output", help="输出 checkpoint 路径 (.pth)")
    parser.add_argument("--dry-run", action="store_true", help="仅打印适配信息，不写文件")
    parser.add_argument("--verify", action="store_true", help="适配后验证 strict load")
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)

    if not in_path.exists():
        print(f"[错误] 输入文件不存在: {in_path}")
        sys.exit(1)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    ok = adapt_checkpoint(in_path, out_path, dry_run=args.dry_run)
    if ok and args.verify:
        ok = verify_adapted(out_path)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
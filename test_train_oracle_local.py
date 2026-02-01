#!/usr/bin/env python3
"""
本地测试版本 - train_oracle_npy.py
用于测试权重迁移是否能在本地运行
"""

import torch
import torch.nn as nn
import numpy as np
import sys
import os
from pathlib import Path
import copy

# --- 1. 强制使用本地修改过的 ultralytics ---
ROOT = Path(__file__).resolve().parents[0]
LOCAL_ULTRALYTICS = ROOT / "src" / "ultralytics"
if str(LOCAL_ULTRALYTICS) not in sys.path:
    sys.path.insert(0, str(LOCAL_ULTRALYTICS))

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

# --- 全局配置（本地路径）---
# 如果没有预训练权重，这个文件可以不存在，会从头训练
CLEAR_WEIGHTS = "F:/Paper/runs/detect/yolov11_baseline/best.pt"

# --- 2. 通用工具函数：把 Batch 变成 4 通道 ---
def process_batch_with_heatmap(batch):
    """
    通用逻辑：读取 batch 中的图片路径，加载对应的 .npy 热图，拼接到第4通道。
    适用于 Train 和 Val 阶段。
    """
    current_images = batch['img']
    batch_size, _, h, w = current_images.shape
    device = current_images.device

    image_paths = batch['im_file']
    heatmap_list = []

    for img_path in image_paths:
        # --- 路径逻辑 ---
        # Foggy数据集格式: F:\Paper\datasets\Foggy\images\train\aachen\xxx_leftImg8bit.png
        # 对应npy文件: xxx_leftImg8bit.npy
        npy_path = str(img_path).replace('.png', '.npy')

        # --- 加载逻辑 ---
        if os.path.exists(npy_path):
            try:
                unc_arr = np.load(npy_path)
                unc_tensor = torch.from_numpy(unc_arr).float()

                # 尺寸对齐
                if unc_tensor.shape != (h, w):
                    unc_tensor = unc_tensor.unsqueeze(0).unsqueeze(0)
                    unc_tensor = torch.nn.functional.interpolate(
                        unc_tensor, size=(h, w), mode='bilinear', align_corners=False
                    )
                    unc_tensor = unc_tensor.squeeze()
            except:
                print(f"Warning: Failed to load {npy_path}, using zeros")
                unc_tensor = torch.zeros((h, w))
        else:
            # 如果找不到uncertainty文件，使用零张量
            unc_tensor = torch.zeros((h, w))

        heatmap_list.append(unc_tensor)

    # 堆叠
    heatmap_batch = torch.stack(heatmap_list).unsqueeze(1).to(device)

    # 【核心修复】强制转换热图的 dtype，使其与 RGB 图片一致
    heatmap_batch = heatmap_batch.to(dtype=current_images.dtype)

    # 拼接 (现在两个 tensor 类型一致了)
    batch['img'] = torch.cat([current_images, heatmap_batch], dim=1)

    return batch

# --- 3. 自定义 Validator ---
class NpyOracleValidator(DetectionValidator):
    def preprocess(self, batch):
        batch = super().preprocess(batch)
        batch = process_batch_with_heatmap(batch)
        return batch

# --- 4. 自定义 Trainer ---
class NpyOracleTrainer(DetectionTrainer):

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        batch = process_batch_with_heatmap(batch)
        return batch

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return NpyOracleValidator(
            self.test_loader, save_dir=self.save_dir, args=copy.copy(self.args)
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        # Note: pretrained parameter is passed through trainer overrides, not here
        model = super().get_model(cfg=cfg, weights=None, verbose=verbose)

        # 强制修改结构（在模型创建后立即修改）
        first_layer = model.model[0]
        if hasattr(first_layer, 'conv') and isinstance(first_layer.conv, nn.Conv2d):
            old_conv = first_layer.conv
            if old_conv.in_channels == 3:
                print(f"🔧 Modifying model structure: Layer 0 in_channels 3 -> 4")

                # 创建4通道卷积
                new_conv = nn.Conv2d(
                    in_channels=4,
                    out_channels=old_conv.out_channels,
                    kernel_size=old_conv.kernel_size,
                    stride=old_conv.stride,
                    padding=old_conv.padding,
                    bias=old_conv.bias is not None
                )

                # 复制权重：前3个通道复制，第4通道初始化为0
                with torch.no_grad():
                    new_conv.weight[:] = 0  # 先清零
                    new_conv.weight[:, :3, :, :] = old_conv.weight  # 复制前3通道
                    # 第4通道保持为0初始化

                if old_conv.bias is not None:
                    new_conv.bias = old_conv.bias

                first_layer.conv = new_conv
                print(f"✅ Successfully modified Layer 0: {old_conv.in_channels} -> {new_conv.in_channels} channels")

        # 权重加载（如果有预训练权重）
        if os.path.exists(CLEAR_WEIGHTS):
            print(f"🔪 Surgery: Loading weights from {CLEAR_WEIGHTS}")
            ckpt = torch.load(CLEAR_WEIGHTS, map_location='cpu')
            if isinstance(ckpt, dict):
                sd = ckpt['ema'].float().state_dict() if 'ema' in ckpt and ckpt['ema'] else (ckpt['model'].float().state_dict() if 'model' in ckpt else ckpt)
            else:
                sd = ckpt.float().state_dict()

            target_key = 'model.0.conv.weight' if 'model.0.conv.weight' in sd else '0.conv.weight'

            if target_key in sd:
                w = sd[target_key]
                if w.shape[1] == 3:
                    # 取RGB三通道的平均值作为第4通道初始化
                    new_ch = torch.mean(w, dim=1, keepdim=True)
                    new_w = torch.cat([w, new_ch], dim=1)
                    sd[target_key] = new_w
                    print(f"✅ Weight transfer: 3 channels -> 4 channels")

            try:
                model.load_state_dict(sd, strict=False)
                print("✅ Surgical weights loaded!")
            except Exception as e:
                print(f"⚠️  Load Warning: {e}")
                try:
                    new_sd = {k.replace('model.', ''): v for k, v in sd.items()}
                    model.load_state_dict(new_sd, strict=False)
                    print("✅ Surgical weights loaded (retry)!")
                except Exception as e2:
                    print(f"❌ Weight loading failed: {e2}")
        else:
            print(f"ℹ️  No pretrained weights found at {CLEAR_WEIGHTS}")
            print("ℹ️  Training from scratch with random initialization")

        return model

# --- 5. 主程序 ---
def main():
    MODEL_YAML = "F:/Paper/uncertainty-yolo/yolo11l_oracle_4ch.yaml"
    DATA_YAML = "F:/Paper/uncertainty-yolo/dataset_cityscapes_foggy_local.yaml"

    print("=" * 80)
    print("本地测试 - NpyOracleTrainer (带权重迁移)")
    print("=" * 80)
    print(f"\n配置:")
    print(f"  模型: {MODEL_YAML}")
    print(f"  数据集: {DATA_YAML}")
    print(f"  预训练权重: {CLEAR_WEIGHTS if os.path.exists(CLEAR_WEIGHTS) else '不存在（从头训练）'}")
    print("=" * 80)

    # 训练参数（快速测试）
    train_kwargs = dict(
        model=MODEL_YAML,
        data=DATA_YAML,
        project="F:/Paper/uncertainty-yolo/runs/detect",
        name="test_oracle_local",

        # 快速测试参数
        epochs=2,  # 只训练2个epoch测试
        imgsz=640,  # 使用640加快速度
        batch=4,
        device="0",
        workers=4,

        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        weight_decay=0.0005,
        pretrained=False,
        freeze=0,

        # 数据增强（简化）
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,

        patience=10,
        amp=True,
        val=True,
        plots=True,
        cache="disk"
    )

    print(f"\n[1/2] 初始化训练器...")
    trainer = NpyOracleTrainer(overrides=train_kwargs)

    print(f"\n[2/2] 开始训练...")
    try:
        trainer.train()
        print("\n✅ 训练成功完成!")

        # 显示结果
        if hasattr(trainer, 'validator'):
            metrics = trainer.validator.metrics
            print(f"\n最终指标:")
            print(f"  mAP50: {metrics.box.map50:.4f}")
            print(f"  mAP50-95: {metrics.box.map:.4f}")

    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
        return None

    return trainer

if __name__ == "__main__":
    trainer = main()

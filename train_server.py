#!/usr/bin/env python3
"""
服务器端训练脚本 - 用于AutoDL等云服务器环境
适用于4通道YOLO模型（RGB + Uncertainty）
"""

import sys
import os
from pathlib import Path

# 添加ultralytics到路径
sys.path.insert(0, str(Path(__file__).parent / "src" / "ultralytics"))

from ultralytics import YOLO

def main():
    # ========== 配置参数 ==========
    # 模型配置
    MODEL_CFG = "yolo11l_oracle_4ch.yaml"
    DATA_CFG = "dataset_cityscapes_foggy.yaml"

    # 训练参数
    EPOCHS = 100
    BATCH_SIZE = 4
    IMAGE_SIZE = 1024  # 或640以获得更快速度
    WORKERS = 8
    CACHE = "disk"  # 或"ram"如果内存充足

    # 设备配置
    DEVICE = 0  # GPU ID，或"cpu"

    # 项目设置
    PROJECT = "runs/detect"
    NAME = "foggy_yolo11l_oracle_server"

    # 训练策略
    PRETRAINED = False  # 4通道模型从头训练
    OPTIMIZER = "AdamW"
    LR0 = 0.001  # 初始学习率
    WEIGHT_DECAY = 0.0005

    print("=" * 80)
    print("YOLO11 4-Channel Oracle Model Training - Server Edition")
    print("=" * 80)
    print(f"\n配置信息:")
    print(f"  模型: {MODEL_CFG}")
    print(f"  数据集: {DATA_CFG}")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch Size: {BATCH_SIZE}")
    print(f"  Image Size: {IMAGE_SIZE}")
    print(f"  Workers: {WORKERS}")
    print(f"  Cache: {CACHE}")
    print(f"  Device: {DEVICE}")
    print("=" * 80)

    # ========== 创建模型 ==========
    print(f"\n[1/3] 创建模型...")
    model = YOLO(MODEL_CFG)

    # ========== 训练 ==========
    print(f"\n[2/3] 开始训练...")
    print(f"输出目录: {PROJECT}/{NAME}")

    results = model.train(
        data=DATA_CFG,
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        workers=WORKERS,
        cache=CACHE,
        device=DEVICE,
        project=PROJECT,
        name=NAME,

        # 优化器设置
        optimizer=OPTIMIZER,
        lr0=LR0,
        weight_decay=WEIGHT_DECAY,

        # 预训练设置
        pretrained=PRETRAINED,

        # 数据增强
        augment=True,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        fliplr=0.5,
        mosaic=1.0,

        # 其他设置
        save=True,
        save_period=10,  # 每10个epoch保存一次
        plots=True,
        verbose=True,

        # 早停
        patience=50,
    )

    # ========== 完成 ==========
    print(f"\n[3/3] 训练完成!")
    print(f"最佳模型保存在: {PROJECT}/{NAME}/weights/best.pt")
    print(f"训练结果:")
    print(f"  - mAP50: {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    print(f"  - mAP50-95: {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")

    return results

if __name__ == "__main__":
    try:
        results = main()
        print("\n✅ 训练成功完成!")
    except Exception as e:
        print(f"\n❌ 训练出错: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

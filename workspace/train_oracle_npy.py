import os
import sys
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from typing import Optional

# --- 1) 强制使用本地 ultralytics 源码 ---
ROOT = Path(__file__).resolve().parents[1]
LOCAL_ULTRALYTICS = ROOT / "src" / "ultralytics"
sys.path.insert(0, str(LOCAL_ULTRALYTICS))

from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

# --- 2) 配置 ---
# 预训练权重，可留空跳过
CLEAR_WEIGHTS = "F:/Paper/yolo11l.pt"


def resolve_npy_path(img_path: str) -> Optional[str]:
    """根据实际命名规则寻找不确定性 npy."""
    stem, ext = os.path.splitext(img_path)
    candidates = [
        stem + ".npy",
        stem + "_full.npy",
        stem.replace("_foggy_", "_uncertainty_") + ".npy",
        stem.replace("_foggy_", "_uncertainty_") + "_full.npy",
    ]
    for p in candidates:
        if os.path.exists(p):
            return p
    return None


def process_batch_with_heatmap(batch):
    """把 batch 变成 4 通道 (RGB + 不确定图)."""
    current_images = batch["img"]
    # 若被增强成 1/2 通道，先恢复到 3 通道
    if current_images.shape[1] == 1:
        current_images = current_images.repeat(1, 3, 1, 1)
    elif current_images.shape[1] == 2:
        pad = torch.zeros(
            (current_images.shape[0], 1, current_images.shape[2], current_images.shape[3]),
            device=current_images.device,
            dtype=current_images.dtype,
        )
        current_images = torch.cat([current_images, pad], dim=1)
    batch_size, _, h, w = current_images.shape
    device = current_images.device

    image_paths = batch["im_file"]
    heatmap_list = []

    for img_path in image_paths:
        npy_path = resolve_npy_path(img_path)
        if npy_path and os.path.exists(npy_path):
            try:
                unc_arr = np.load(npy_path)
                if unc_arr.ndim == 2:
                    unc_arr = unc_arr[None, None, ...]  # (1,1,H,W)
                elif unc_arr.ndim == 3:
                    unc_arr = unc_arr[None, ...]        # (1,C,H,W) 或 (1,H,W,C)
                unc_tensor = torch.from_numpy(unc_arr).float()
                # 若是 HWC，转换为 CHW
                if unc_tensor.shape[-1] == h or unc_tensor.shape[-1] == w:
                    if unc_tensor.shape[1] not in (1, 3):
                        unc_tensor = unc_tensor.permute(0, 3, 1, 2)
                # 插值到目标尺寸
                if unc_tensor.shape[-2:] != (h, w):
                    unc_tensor = torch.nn.functional.interpolate(
                        unc_tensor, size=(h, w), mode="bilinear", align_corners=False
                    )
                # 多通道取均值压成 1 通道
                if unc_tensor.shape[1] > 1:
                    unc_tensor = unc_tensor.mean(1, keepdim=True)
                unc_tensor = unc_tensor.squeeze(0).squeeze(0)  # -> (H, W)
            except Exception:
                unc_tensor = torch.zeros((h, w))
        else:
            unc_tensor = torch.zeros((h, w))

        heatmap_list.append(unc_tensor)

    heatmap_batch = torch.stack(heatmap_list).unsqueeze(1).to(device)
    heatmap_batch = heatmap_batch.to(dtype=current_images.dtype)
    batch["img"] = torch.cat([current_images, heatmap_batch], dim=1)
    return batch


class NpyOracleValidator(DetectionValidator):
    def preprocess(self, batch):
        batch = super().preprocess(batch)
        # 如果已经有4通道（上游已拼过），直接返回，防止重复追加
        if batch["img"].shape[1] >= 4:
            return batch
        batch = process_batch_with_heatmap(batch)
        return batch


class NpyOracleTrainer(DetectionTrainer):
    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        # 如果已经有4通道（上游已拼过），直接返回，防止重复追加
        if batch["img"].shape[1] >= 4:
            return batch
        batch = process_batch_with_heatmap(batch)
        return batch

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        return NpyOracleValidator(
            self.test_loader, save_dir=self.save_dir, args=copy.copy(self.args)
        )

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
        # 强制首层改 4 通道
        first_layer = model.model[0]
        if hasattr(first_layer, "conv") and isinstance(first_layer.conv, nn.Conv2d):
            old_conv = first_layer.conv
            if old_conv.in_channels == 3:
                print("🔧 Modifying model structure: Layer 0 in_channels 3 -> 4")
                new_conv = nn.Conv2d(
                    in_channels=4,
                    out_channels=old_conv.out_channels,
                    kernel_size=old_conv.kernel_size,
                    stride=old_conv.stride,
                    padding=old_conv.padding,
                    bias=old_conv.bias is not None,
                )
                # 初始化第四通道为 RGB 平均
                with torch.no_grad():
                    new_conv.weight[:, :3, :, :] = old_conv.weight
                    new_conv.weight[:, 3:4, :, :] = old_conv.weight.mean(dim=1, keepdim=True)
                    if old_conv.bias is not None:
                        new_conv.bias.copy_(old_conv.bias)
                first_layer.conv = new_conv

        # 载入预训练（可选）
        if CLEAR_WEIGHTS and os.path.exists(CLEAR_WEIGHTS):
            print(f"🔁 Loading weights from {CLEAR_WEIGHTS}")
            ckpt = torch.load(CLEAR_WEIGHTS, map_location="cpu")
            if isinstance(ckpt, dict):
                sd = (
                    ckpt["ema"].float().state_dict()
                    if "ema" in ckpt and ckpt["ema"]
                    else (ckpt["model"].float().state_dict() if "model" in ckpt else ckpt)
                )
            else:
                sd = ckpt.float().state_dict()

            target_key = "model.0.conv.weight" if "model.0.conv.weight" in sd else "0.conv.weight"
            if target_key in sd and sd[target_key].shape[1] == 3:
                w = sd[target_key]
                new_ch = torch.mean(w, dim=1, keepdim=True)
                sd[target_key] = torch.cat([w, new_ch], dim=1)

            try:
                model.load_state_dict(sd, strict=False)
                print("✅ Surgical weights loaded!")
            except Exception as e:
                print(f"⚠️ Load Warning: {e}")
                new_sd = {k.replace("model.", ""): v for k, v in sd.items()}
                model.load_state_dict(new_sd, strict=False)
                print("✅ Surgical weights loaded (retry)!")

        return model


def run_oracle_experiment():
    MODEL_YAML = "F:/Paper/uncertainty-yolo/yolo11l_oracle_4ch.yaml"
    DATA_YAML = "F:/Paper/uncertainty-yolo/dataset_cityscapes_foggy.yaml"

    if not CLEAR_WEIGHTS:
        print(f"ℹ️ No preload weights used (CLEAR_WEIGHTS='{CLEAR_WEIGHTS}')")

    print("--> Initializing NpyOracleTrainer Local ...")

    train_kwargs = dict(
        model=MODEL_YAML,
        data=DATA_YAML,
        project="F:/Paper/uncertainty-yolo/runs/detect",
        name="foggy_yolo11l_oracle_pure_local",
        epochs=5,
        imgsz=640,
        batch=8,
        device="0",
        workers=8,
        optimizer="AdamW",
        lr0=0.0005,
        lrf=0.01,
        weight_decay=0.001,
        dropout=0.1,
        pretrained=False,
        freeze=0,
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.6,
        degrees=5.0,
        translate=0.1,
        scale=0.6,
        mixup=0.15,
        copy_paste=0.3,
        close_mosaic=10,
        patience=30,
        amp=True,
        val=True,
        plots=True,
        cache="disk",
    )

    trainer = NpyOracleTrainer(overrides=train_kwargs)
    trainer.train()


if __name__ == "__main__":
    run_oracle_experiment()

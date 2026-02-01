# 服务器训练文件清单

## ✅ 必须上传的文件

### 1. 模型配置
- `yolo11l_oracle_4ch.yaml` - 4通道YOLO模型定义

### 2. 数据集配置
- `dataset_cityscapes_foggy.yaml` - 数据集配置（**需要修改路径**）

### 3. 训练脚本
- `train_server.py` - 服务器训练脚本（需要创建）

### 4. 自定义模块
- `src/ultralytics/` - 修改后的ultralytics库

### 5. 工具脚本
- `workspace/train_oracle_npy.py` - 带权重迁移的训练脚本
- `workspace/fine_tuning.py` - 微调脚本

## ⚠️ 配置文件修改

### dataset_cityscapes_foggy.yaml 路径修改
```yaml
# 本地路径：
path: F:\Paper\datasets\Cityscapes_Uncertainty_Foggy
physics_uncertainty_root: F:\Paper\datasets\Cityscapes_Uncertainty_Foggy\images

# 服务器路径：
path: /root/autodl-tmp/datasets/Cityscapes_Uncertainty_Foggy
physics_uncertainty_root: /root/autodl-tmp/datasets/Cityscapes_Uncertainty_Foggy/images
```

## 📋 服务器环境要求

### 硬件
- GPU: NVIDIA GPU (至少8GB VRAM)
- 内存: 至少16GB
- 存储: 至少50GB（数据集+缓存）

### 软件环境
```bash
# conda环境
conda create -n foggy_yolo python=3.9
conda activate foggy_yolo

# PyTorch (根据GPU版本选择)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 依赖
pip install ultralytics opencv-python numpy pillow pyyaml
pip install scikit-image albumentations
pip install tqdm tensorboard
```

## 🚀 训练命令

### 基础训练（从头开始）
```bash
cd /root/uncertainty-yolo
python train_server.py
```

### 带权重迁移的训练
```bash
cd /root/uncertainty-yolo/workspace
python train_oracle_npy.py
```

### 微调训练
```bash
cd /root/uncertainty-yolo/workspace
python fine_tuning.py
```

## ⚙️ 训练参数说明

### 推荐配置（快速验证）
```yaml
epochs: 50
batch: 8
imgsz: 640
workers: 8
cache: disk
```

### 推荐配置（最佳效果）
```yaml
epochs: 100
batch: 4
imgsz: 1024
workers: 8
cache: ram  # 如果有足够内存
```

## 📊 训练监控

### TensorBoard
```bash
tensorboard --logdir=runs/detect --port=6006
```

### 日志查看
```bash
# 查看训练输出
tail -f training.log

# GPU监控
watch -n 1 nvidia-smi
```

## 🔧 常见问题

### 1. GPU内存不足
```bash
# 降低batch size
batch: 2

# 或降低image size
imgsz: 640
```

### 2. 数据加载慢
```bash
# 增加workers
workers: 8

# 使用RAM缓存
cache: ram
```

### 3. 预训练权重问题
```bash
# 从头训练（设置 pretrained=False）
pretrained: False

# 或使用权重迁移脚本
python workspace/train_oracle_npy.py
```

## 📝 .gitignore 配置
```
# 大文件和缓存
runs/
*.pyc
__pycache__/
*.log

# 数据集（不要上传）
datasets/
Cityscapes/

# 权重文件（可选）
*.pt
weights/
```

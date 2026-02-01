# 服务器训练快速指南

## 快速开始

### 1. 上传文件到服务器
```bash
# 在本地git仓库执行
git add yolo11l_oracle_4ch.yaml
git add dataset_cityscapes_foggy.yaml
git add train_server.py
git add src/
git commit -m "Add training files for server"
git push
```

### 2. 服务器端设置
```bash
# 克隆代码
git clone <your-repo-url>
cd uncertainty-yolo

# 创建conda环境
conda create -n foggy_yolo python=3.9 -y
conda activate foggy_yolo

# 安装依赖
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install ultralytics opencv-python pillow pyyaml
pip install scikit-image albumentations tqdm
```

### 3. 修改数据集路径
编辑 `dataset_cityscapes_foggy.yaml`:
```yaml
path: /root/autodl-tmp/datasets/Cityscapes_Uncertainty_Foggy
physics_uncertainty_root: /root/autodl-tmp/datasets/Cityscapes_Uncertainty_Foggy/images
```

### 4. 开始训练
```bash
# 基础训练
python train_server.py

# 或使用workspace中的高级脚本
cd workspace
python train_oracle_npy.py  # 带权重迁移
```

## 训练监控

### TensorBoard
```bash
tensorboard --logdir=runs/detect --port=6006
# 浏览器访问: http://localhost:6006
```

### 查看GPU使用
```bash
watch -n 1 nvidia-smi
```

## 配置说明

### 快速验证（imgsz=640）
修改 `train_server.py`:
```python
IMAGE_SIZE = 640
BATCH_SIZE = 8
EPOCHS = 50
```

### 最佳效果（imgsz=1024）
```python
IMAGE_SIZE = 1024
BATCH_SIZE = 4
EPOCHS = 100
```

## 输出文件

训练完成后，模型保存在：
```
runs/detect/<NAME>/weights/
├── best.pt      # 最佳模型
├── last.pt      # 最后一个epoch
└── ...
```

## 常见问题

**Q: GPU内存不足**
```python
BATCH_SIZE = 2  # 降低batch size
IMAGE_SIZE = 640  # 或降低image size
```

**Q: 训练太慢**
```python
IMAGE_SIZE = 640  # 使用更小的image size
CACHE = "ram"  # 如果内存充足，使用RAM缓存
```

**Q: 预训练权重怎么用？**
```bash
# 使用workspace中的脚本，会自动处理权重迁移
cd workspace
python train_oracle_npy.py
```

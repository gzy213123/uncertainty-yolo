# Foggy YOLOv11l Training Scripts

基于你的 `train_baseline_yolo11l_city_raw.py` 创建的雾天检测训练脚本。

## 🚀 训练脚本选择

### 1. **推荐：基础版本** `train_foggy_yolo11l_city.py`
```bash
# 从头开始训练
python train_foggy_yolo11l_city.py

# 断点续训
python train_foggy_yolo11l_city.py --resume
```

**特点：**
- ✅ 与baseline脚本结构完全一致
- ✅ 官方ultratics训练方式
- ✅ 包含DataUncertaintyEstimator（不确定性估计）
- ✅ 兼容所有ultratics功能
- ✅ 使用雾天数据集配置

### 2. **高级版本** `train_foggy_physics_full_yolo11l.py`
```bash
python train_foggy_physics_full_yolo11l.py
```

**特点：**
- ✅ 完整的PhysicsAwareModule集成
- ✅ 自定义训练循环
- ✅ 支持physics_uncertainty输入
- ⚠️ 需要更多配置和调试

### 3. **详细版本** `train_foggy_physics_yolo11l.py`
```bash
python train_foggy_physics_yolo11l.py
```

**特点：**
- ✅ 详细的训练输出
- ✅ 错误诊断信息
- ✅ 训练建议

## 📋 使用前准备

### 1. 确认数据集路径
检查 `dataset_cityscapes_foggy.yaml` 中的路径是否正确：

```yaml
path: F:/Paper/datasets/Cityscapes_Uncertainty_Foggy
train: leftImg8bit/train
val: leftImg8bit/val
physics_uncertainty_root: F:/Paper/datasets/Cityscapes_Uncertainty_Foggy/leftImg8bit
```

### 2. 检查文件结构
确保以下文件存在：
```
F:/Paper/
├── yolo11_compatible_foggy.yaml          ✅ 兼容模型配置
├── dataset_cityscapes_foggy.yaml         ✅ 数据集配置
├── train_foggy_yolo11l_city.py          ✅ 训练脚本
└── src/ultralytics/                      ✅ 修改的ultratics源码
```

### 3. 验证ultratics安装
```python
# 在F:/Paper/src/ultralytics目录下测试
python -c "
from ultralytics.nn.modules import PhysicsAwareModule, DataUncertaintyEstimator
print('✅ Custom modules imported successfully!')
"
```

## 🎯 训练命令

### 基础训练（推荐）
```bash
cd F:/Paper/workspace
python train_foggy_yolo11l_city.py
```

### 断点续训
```bash
python train_foggy_yolo11l_city.py --resume
```

### 自定义配置训练
```bash
python train_foggy_yolo11l_city.py
# 然后修改脚本中的配置参数
```

## 📊 结果分析

训练完成后，结果将保存在：
```
runs/detect/foggy_yolo11l_city_experiment/
├── weights/
│   ├── best.pt          # 最佳模型
│   └── last.pt          # 最后一个epoch的模型
├── results.csv          # 训练指标
├── train_batch0.jpg     # 训练样本可视化
├── val_batch0_labels.jpg # 验证标签可视化
└── args.yaml            # 训练参数
```

### 测试训练好的模型
```bash
python test_foggy_yolo11l.py
```

## 🔧 与Baseline的对比

| 特性 | Baseline | Foggy YOLOv11l |
|------|----------|----------------|
| 数据集 | 清晰Cityscapes | 雾天Cityscapes |
| 不确定性估计 | ❌ | ✅ Evidence Theory |
| 物理感知 | ❌ | ✅ Optional (Full version) |
| 鲁棒性 | 标准水平 | 雾天增强 |
| 置信度校准 | ❌ | ✅ |

## 💡 使用建议

### 1. 首次使用
推荐使用 `train_foggy_yolo11l_city.py`：
- ✅ 与baseline相同的配置
- ✅ 官方ultratics支持
- ✅ 包含不确定性估计

### 2. 内存不足
如果遇到GPU内存不足：
```python
# 在训练脚本中修改
batch=1,  # 减小batch size
imgsz=640,  # 减小图像尺寸
amp=True,   # 启用混合精度
```

### 3. 训练不收敛
如果训练不收敛：
```python
# 调整学习率
lr0=0.0001,  # 降低学习率

# 调整优化器
optimizer='SGD',  # 尝试SGD
momentum=0.937,
```

### 4. 完整物理感知训练
如果需要完整的物理感知功能：
1. 确保physics_uncertainty .npy文件存在
2. 使用 `train_foggy_physics_full_yolo11l.py`
3. 可能需要自定义数据加载器

## 🆘 故障排除

### 1. 导入错误
```bash
# 错误：cannot import 'PhysicsAwareModule'
# 解决：确保在正确目录下运行
cd F:/Paper/src/ultralytics
python -c "from ultralytics.nn.modules import PhysicsAwareModule; print('OK')"
```

### 2. YAML解析错误
```bash
# 错误：YAML file not found
# 解决：检查文件路径
ls -la F:/Paper/yolo11_compatible_foggy.yaml
```

### 3. 数据加载错误
```bash
# 错误：Dataset not found
# 解决：检查dataset_cityscapes_foggy.yaml中的路径
```

### 4. CUDA内存不足
```bash
# 解决方案：
# 1. 减小batch size
# 2. 减小图像尺寸
# 3. 启用梯度累积
```

## 📈 预期性能提升

相比baseline模型，预期在雾天数据上：
- **mAP提升**: 5-15%
- **鲁棒性**: 显著提升
- **不确定性校准**: ECE < 0.1
- **推理速度**: 基本持平

## 🎊 开始训练

准备好后，运行：
```bash
cd F:/Paper/workspace
python train_foggy_yolo11l_city.py
```

祝你训练顺利！🌫️✨
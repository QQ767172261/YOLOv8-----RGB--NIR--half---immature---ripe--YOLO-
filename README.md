智慧农业-多模态**【（直拍）番茄果实成熟度多模态检测数据集（3类目标 | 红外和可见光及深度depth各4000张图像共12000副图片 ）】**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ea12811ee1fd45dbade5f278dd588a73.png)
主要由RGB-D 深度相机（集成 RGB、近红外 NIR、深度） 与独立红外相机配合采集，设备为Intel RealSense D435i![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/30bd873095bf4e6182706d6ccd89583b.png)

-----------------------------------------
**数据集详情**：
- **数据量**：共12000张图像（.jpg格式），txt标签文件
- **目标类别（共3类 | nc=3）
half 半成熟
immature 未成熟
ripe成熟

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/527237173473438aa02198663a2cb5b9.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ad2d2232bdfe44f98d033fc36091fe31.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/281dba95055746afa3274ccddf8e174e.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/52bc5b8b9c1148bca7582b70ba92d860.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/e107a0fa886b4784adc517f7918279bd.png)
适配多模态/多源数据的 **YOLOv8 训练代码**。

由于该数据集包含 **RGB（可见光）**、**NIR（近红外）** 和 **Depth（深度）** 三种模态，且来源于 Intel RealSense D435i，通常有两种处理策略：
1.  **数据混合训练**：将三种模态的图片视为独立样本混合训练，增强模型对不同光照和纹理的鲁棒性。
2.  **多流融合**：如果图片是配准对齐的，可以使用多输入网络（代码较为复杂）。

**以下代码采用最通用且高效的“数据混合训练”策略**，即把所有模态的数据统一格式放入训练流中，让模型学习不同模态下的番茄特征。

### 📊 数据集规格描述表

| 属性 | 详细参数 |
| :--- | :--- |
| **数据集名称** | 直拍番茄果实成熟度多模态检测数据集 |
| **采集设备** | Intel RealSense D435i (RGB-D + NIR) + 独立红外相机 |
| **图像总数** | **12,000 张** (.jpg) |
| **模态构成** | **RGB (可见光)**: 4,000 张**NIR (近红外)**: 4,000 张**Depth (深度)**: 4,000 张 |
| **标注格式** | YOLO 格式 (.txt)，包含归一化坐标 |
| **目标类别数** | 3 类 (nc=3) |
| **类别详情** | 1. `half` (半成熟)2. `immature` (未成熟)3. `ripe` (成熟) |
| **适用场景** | 农业机器人采摘、温室作物成熟度监测、多光谱图像分析 |

---

### 🚀 训练代码与配置

#### 1. 目录结构准备
为了让代码正确运行，请将你的数据集整理为以下标准 YOLO 结构（假设训练集/验证集已划分，例如 9:1）：

```text
Tomato_Multimodal/
├── data.yaml          <-- 配置文件
├── images/
│   ├── train/         <-- 放入所有模态的训练图片 (RGB+NIR+Depth)
│   └── val/           <-- 放入所有模态的验证图片
└── labels/
    ├── train/         <-- 对应的 txt 标签
    └── val/           <-- 对应的 txt 标签
```

#### 2. 配置文件 (`data.yaml`)
在数据集根目录下创建此文件。

```yaml
# Tomato_Multimodal/data.yaml

# 数据集根路径
path: . 

# 训练集和验证集路径
train: images/train
val: images/val

# 类别数量
nc: 3

# 类别名称 (顺序必须与你的 txt 标签中的 ID 对应)
names:
  0: half
  1: immature
  2: ripe
```

#### 3. Python 训练脚本 (`train.py`)
这段代码使用了 `ultralytics` 库，支持自动加载预训练权重并进行迁移学习。

```python
from ultralytics import YOLO
import os

def train_tomato_model():
    # 1. 加载模型
    # 建议使用 yolov8n.pt 或 yolov8s.pt，因为多模态数据量大，小模型也能训练得很好
    # 如果是深度图，建议增加训练轮数，因为深度图纹理较少
    model = YOLO('yolov8n.pt')  

    print("🍅 开始训练番茄成熟度检测模型 (多模态)...")
    
    # 2. 开始训练
    results = model.train(
        data='data.yaml',       # 指定配置文件
        epochs=300,             # 训练轮数 (多模态建议 300+)
        imgsz=640,              # 图像尺寸
        batch=16,               # 批次大小 (根据显存调整，如 24G 显存可设 32)
        device=0,               # 使用 GPU (0号卡)，若无 GPU 设为 'cpu'
        workers=8,              # 数据加载线程数
        project='runs/train',   # 结果保存目录
        name='tomato_multimodal_v1', # 实验名称
        patience=50,            # 早停机制 (50轮无提升则停止)
        verbose=True,           # 显示详细日志
        # 针对深度图和红外图的特殊增强建议：
        # 深度图通常缺乏纹理，过多的马赛克增强可能会破坏几何信息
        # 如果效果不佳，可以尝试关闭 mosaic (mosaic=0.0)
        mosaic=1.0,             # 马赛克增强比例 (0-1)
        pretrain=True           # 加载预训练权重
    )
    
    print(f"✅ 训练完成！模型保存在: runs/train/tomato_multimodal_v1/weights/best.pt")

if __name__ == '__main__':
    # 检查配置文件是否存在
    if not os.path.exists('data.yaml'):
        print("❌ 错误：找不到 data.yaml，请检查路径。")
    else:
        train_tomato_model()
```

---

### 💡 针对多模态数据的训练建议

1.  **数据预处理**：
    *   **直方图均衡化**：深度图和近红外图往往对比度较低。建议在训练前对 Depth 和 NIR 图片进行 CLAHE (限制对比度自适应直方图均衡化) 处理，以增强果实边缘特征。
    *   **伪彩色映射**：YOLO 默认处理 3 通道 RGB 图像。如果你的 Depth 或 NIR 是单通道灰度图，训练脚本会自动将其复制 3 份作为输入，或者你可以将其转换为伪彩色（如 Jet 颜色映射）以利用预训练模型的 RGB 特征提取能力。

2.  **超参数调整**：
    *   由于包含深度信息，目标通常具有较好的几何轮廓。如果发现模型对小目标（远处番茄）检测效果不好，可以在 `model.train()` 中添加 `close_mosaic=10` 参数，即在最后 10 轮关闭马赛克增强，专注于原始图像的边缘对齐。

3.  **推理应用**：
    *   训练完成后，你可以将 RGB、NIR 和 Depth 三张图片分别送入模型进行检测，然后使用 **加权框融合** 算法将三个结果合并，从而获得比单一模态更精准的定位结果。


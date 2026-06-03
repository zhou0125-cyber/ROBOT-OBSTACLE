# 基于 YOLO11n 与 YOLO-World 对比的四足机器人室内视觉避障感知系统

本仓库整理了四足机器人室内视觉避障感知系统中的数据集标注规则、训练脚本、测试脚本、后处理代码、关键实验结果以及 YOLO-World 复现实验内容。

本项目的核心目标不是简单识别“箱子、鞋子、电线”等具体物体名称，而是根据四足机器人室内避障需求，将障碍物划分为与机器人运动策略直接相关的三类：刚性障碍物、柔性/易缠绕障碍物、低矮可跨越障碍物。

---

## 1. 项目背景

四足机器人在室内环境中运行时，会遇到多种类型的障碍物，例如箱子、凳子、桌腿、电线、塑料袋、袜子、地垫和体重秤等。传统目标检测通常关注“图像中是什么物体”，但机器人避障更关心“遇到该物体后应该采取什么运动策略”。

因此，本项目采用 action-driven taxonomy，即面向机器人动作策略的障碍物分类方式，将室内障碍物分为三类：

| 类别                   | 含义                      | 机器人动作策略          |
| -------------------- | ----------------------- | ---------------- |
| rigid_obstacle       | 刚性障碍物，如箱子、凳子、桌腿、硬质鞋类    | Absolute Evasion |
| flexible_obstacle    | 柔性或易缠绕障碍物，如电线、塑料袋、袜子、布料 | High-Risk Alert  |
| traversable_obstacle | 低矮可跨越障碍物，如地垫、体重秤、薄纸板    | Gait Adjustment  |

---


## 2. 最终主模型

最终选择的主检测模型为：

```text
YOLO11n-512 fullbox + post-processing
```

选择原因：

1. 在测试集上取得最高的综合 mAP50 和 mAP50-95；
2. 相比 640 输入尺寸，512 计算量更低，更适合实时避障；
3. 相比 YOLO11s，大模型没有带来性能提升；
4. 相比 YOLO-World fine-tune，YOLO11n-512 更适合本项目的三类动作策略标签；
5. 后处理规则能够减少墙皮、阴影、异常大框等误检，使结果更符合机器人避障逻辑。

---

## 3. 测试集性能对比

所有定量对比均基于同一测试集。

| 模型 / 方法              | 输入尺寸 | all mAP50 | all mAP50-95 | rigid mAP50 | flexible mAP50 | traversable mAP50 | 结论       |
| -------------------- | ---: | --------: | -----------: | ----------: | -------------: | ----------------: | -------- |
| YOLO11n-512 fullbox  |  512 |     0.669 |        0.433 |       0.584 |          0.598 |             0.825 | 最终主模型    |
| YOLO11n-640 fullbox  |  640 |     0.621 |        0.366 |       0.589 |          0.533 |             0.739 | baseline |
| YOLOv8n-640 fullbox  |  640 |     0.574 |        0.356 |       0.583 |          0.332 |             0.808 | 跨版本对比    |
| YOLO11s-640 fullbox  |  640 |     0.560 |        0.364 |       0.553 |          0.409 |             0.718 | 大模型未提升   |
| YOLO-World fine-tune |  512 |     0.219 |        0.130 |       0.372 |          0.137 |             0.147 | 不作为主模型   |

---

## 4. 仓库结构

```text
configs/        配置文件，包括数据配置、后处理配置和类别映射
scripts/        训练、测试、推理和 YOLO-World 复现实验脚本
docs/           报告、PPT、数据集说明、标注规范和实验总结
experiments/    关键实验结果、PR 曲线、混淆矩阵和测试指标
assets/         Demo 图、错误案例图、YOLO-World 样例图
weights/        最终模型权重和权重说明
dataset/        数据集说明和少量样例数据
```

---

## 5. 环境安装

推荐使用 Python 3.10 环境。

```bash
pip install -r requirements.txt
```

主要依赖包括：

```text
ultralytics
opencv-python
numpy
pandas
matplotlib
pyyaml
torch
torchvision
```

---

## 6. 数据集说明

数据集采用 YOLO 检测格式：

```text
class_id x_center y_center width height
```

其中坐标均为归一化坐标，范围为 0 到 1。

完整数据集结构如下：

```text
dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

本仓库仅提供少量样例图片和标签：

```text
dataset/sample_images/
dataset/sample_labels/
```

```text
通过网盘分享的文件：dataset_v3_expanded.zip
链接: https://pan.baidu.com/s/1LWmpD3Uu0ibdllD_9S-CdQ?pwd=qp5m 提取码: qp5m 
--来自百度网盘超级会员v4的分享
```
---

## 7. 训练 YOLO11n-512 主模型

```bash
python scripts/train_yolo11n_512.py
```

训练配置：

| 项目         | 配置                    |
| ---------- | --------------------- |
| 模型         | YOLO11n               |
| 输入尺寸       | 512 × 512             |
| 训练轮次       | 120 epochs            |
| Batch size | 8                     |
| 数据集        | final fullbox dataset |
| 设备         | RTX 3050 Laptop 4GB   |

---

## 8. 测试最终模型

```bash
python scripts/eval_yolo11n_test.py
```

测试结果会保存到：

```text
runs/eval/yolo11n_512_fullbox_test/
```

---

## 9. 运行最终后处理推理

```bash
python scripts/predict_exp14_filtered_final.py
```

后处理包括：

1. 低阈值候选框生成；
2. 类别差异化阈值；
3. 几何过滤；
4. 同类别 NMS；
5. 安全优先融合。

类别阈值设置：

| 类别                   | 置信度阈值 | 原因         |
| -------------------- | ----: | ---------- |
| rigid_obstacle       |  0.18 | 避免刚性障碍漏检   |
| flexible_obstacle    |  0.18 | 缠绕风险高，优先召回 |
| traversable_obstacle |  0.25 | 减少低矮类误检    |

安全优先级：

```text
flexible_obstacle > rigid_obstacle > traversable_obstacle
```

---

## 10. YOLO-World 复现实验

本项目完成了 YOLO-World 的三类实验：

### 10.1 Zero-shot prompt 实验

不重新训练 YOLO-World，只通过不同文本 prompt 测试开放词汇检测能力。

| Prompt 方案            | Prompt 内容                                                 | 观察结果       |
| -------------------- | --------------------------------------------------------- | ---------- |
| Action prompts       | rigid obstacle / flexible obstacle / traversable obstacle | 检测效果较差     |
| Basic object prompts | cable / plastic bag / box / floor mat                     | 召回有所提升     |
| Expanded prompts     | wire / shopping bag / chair leg / scale 等                 | 覆盖更广，但误检增加 |

### 10.2 Object-to-Action Mapping

先让 YOLO-World 检测具体物体词，再通过规则映射到三类机器人动作标签。

| YOLO-World 检测词                     | 映射类别                 |
| ---------------------------------- | -------------------- |
| cable / wire / sock / plastic bag  | flexible_obstacle    |
| box / chair leg / table leg / shoe | rigid_obstacle       |
| floor mat / scale / cardboard      | traversable_obstacle |

### 10.3 YOLO-World Fine-tune

在本项目三分类数据集上对 YOLO-World 进行微调，测试集结果为：

| 模型                   | all mAP50 | all mAP50-95 |
| -------------------- | --------: | -----------: |
| YOLO11n-512 fullbox  |     0.669 |        0.433 |
| YOLO-World fine-tune |     0.219 |        0.130 |

实验说明，YOLO-World 更适合开放词汇补充分析，不适合直接替代本项目的 YOLO11n-512 主检测模型。

---

## 11. 实验结果文件

关键实验结果保存在：

```text
experiments/
├── yolo11n_512_fullbox/
│   ├── test/PR_curve.png
│   ├── test/confusion_matrix_normalized.png
│   └── test_metrics.txt
│
└── yolo_world_finetune/
    ├── results.png
    ├── PR_curve.png
    ├── confusion_matrix_normalized.png
    └── test_metrics.txt
```

---

## 12. 结论

实验结果表明：

1. YOLO11n-512 fullbox 在测试集上取得最高综合性能；
2. 512 输入尺寸在精度和实时性之间更加均衡；
3. Fullbox 完整目标框标注提升了 rigid 类目标学习的稳定性；
4. 后处理规则能够减少背景纹理、墙皮、阴影和异常大框误检；
5. YOLO-World 复现实验表明，开放词汇检测适合作为补充分析，但不适合作为本项目主检测器。

最终系统采用：

```text
YOLO11n-512 fullbox + class-specific threshold + geometry filtering + NMS + safety-priority fusion
```

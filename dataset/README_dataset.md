# Dataset Description

## 1. Overview

This dataset is a self-built indoor obstacle dataset for quadruped robot visual obstacle perception.

The images were collected from indoor low-view scenes and include:

* rigid obstacles;
* flexible entanglement-risk obstacles;
* traversable low-flat obstacles;
* mixed obstacle scenes;
* background scenes.

The purpose of this dataset is not to classify object names such as `shoe`, `box`, `wire`, or `plastic bag`, but to classify obstacles according to robot action strategies.

In other words, this dataset follows an **action-driven taxonomy**:

```text
What should the robot do when it sees this obstacle?
```

rather than:

```text
What is the object name?
```

---

## 2. Class Definitions

| ID | Class                  | Description                                                                                                                     | Robot Action     |
| -: | ---------------------- | ------------------------------------------------------------------------------------------------------------------------------- | ---------------- |
|  0 | `rigid_obstacle`       | Hard obstacles such as boxes, stools, chair legs, table legs, rigid shoes, and rigid containers                                 | Absolute Evasion |
|  1 | `flexible_obstacle`    | Flexible or entanglement-risk obstacles such as cables, wires, socks, plastic bags, cloth, and curtain edges                    | High-Risk Alert  |
|  2 | `traversable_obstacle` | Low and flat obstacles such as floor mats, scales, thin cardboard, and other low objects that can be crossed by gait adjustment | Gait Adjustment  |

---

## 3. Annotation Format

The dataset uses YOLO bounding box annotation format.

Each image corresponds to a `.txt` label file with the same file name.

Example:

```text
images/test/example_001.jpg
labels/test/example_001.txt
```

Each line in a label file follows this format:

```text
class_id x_center y_center width height
```

All coordinates are normalized to the range `[0, 1]`.

Example label content:

```text
0 0.5123 0.6345 0.2211 0.3088
1 0.4321 0.7120 0.1500 0.0800
```

Meaning:

* `0` means `rigid_obstacle`;
* `1` means `flexible_obstacle`;
* `2` means `traversable_obstacle`.

---

## 4. Annotation Strategy

### 4.1 rigid_obstacle

Rigid obstacles are hard objects that may cause collision and should be avoided.

Examples:

* box;
* stool;
* chair leg;
* table leg;
* hard shoes;
* rigid containers.

Final annotation rule:

* independent rigid objects are annotated with full visible bounding boxes;
* large background structures such as walls or cabinets are not fully annotated;
* only low regions that may directly affect robot movement are annotated when necessary.

This project finally adopts **Fullbox annotation** for independent rigid objects.

Fullbox annotation means:

```text
Annotate the complete visible object instead of only the local collision area.
```

For example:

* a stool should be annotated as the complete visible stool, not only the stool legs;
* a box should be annotated as the complete visible box, not only its bottom part;
* a hard shoe should be annotated as the complete visible shoe.

### 4.2 flexible_obstacle

Flexible obstacles are soft, deformable, or entanglement-risk objects.

Examples:

* cable;
* wire;
* power cord;
* sock;
* plastic bag;
* cloth;
* curtain edge.

Annotation rule:

* annotate the visible flexible object area;
* use a tight bounding box around the flexible object;
* do not include unrelated background as much as possible;
* if a transparent plastic bag contains shoes or other objects, annotate the visible plastic bag as `flexible_obstacle`, because the outer flexible material is the main risk source for the robot.

### 4.3 traversable_obstacle

Traversable obstacles are low and flat objects that can be crossed by gait adjustment.

Examples:

* floor mat;
* scale;
* thin cardboard;
* other low-flat objects.

Annotation rule:

* annotate the complete visible low-flat object;
* if the object is high or not suitable for crossing, it should be annotated as `rigid_obstacle` instead.

---

## 5. Annotation Strategy Revision

Early annotations used local collision-region boxes for rigid obstacles. For example, only the lower part of a stool or table leg was annotated.

However, this strategy caused several problems:

1. unstable bounding box scale;
2. inconsistent annotations for the same object type;
3. low confidence for `rigid_obstacle`;
4. missed detections in complex scenes.

Therefore, the final dataset uses Fullbox annotation for independent rigid objects.

This helps the model learn more stable object-level visual features and improves the consistency of rigid obstacle detection.

---

## 6. Full Dataset Structure

The full dataset is not directly stored in this GitHub repository.

After downloading the complete dataset, place it in the following structure:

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

The root `data.yaml` file in this repository assumes the above structure:

```yaml
path: ./dataset

train: images/train
val: images/val
test: images/test

nc: 3

names:
  0: rigid_obstacle
  1: flexible_obstacle
  2: traversable_obstacle
```

---

## 7. Sample Data in This Repository

This repository only provides a small number of sample images and labels:

```text
dataset/sample_images/
dataset/sample_labels/
```

These sample files are used to demonstrate:

* image format;
* YOLO label format;
* class definition;
* annotation style.

They are **not** the complete training dataset.

A typical sample structure is:

```text
dataset/
├── sample_images/
│   ├── sample_001.jpg
│   ├── sample_002.jpg
│   └── ...
└── sample_labels/
    ├── sample_001.txt
    ├── sample_002.txt
    └── ...
```

Each sample image should have a corresponding label file with the same base name.

Example:

```text
sample_images/sample_001.jpg
sample_labels/sample_001.txt
```

For background images without target objects, the label file may be empty.

---

## 8. Dataset Statistics

The independent test set used in the experiments contains:

| Split | Images | Instances |
| ----- | -----: | --------: |
| test  |     88 |       132 |

Class distribution in the test set:

| Class                  | Instances |
| ---------------------- | --------: |
| `rigid_obstacle`       |        98 |
| `flexible_obstacle`    |        24 |
| `traversable_obstacle` |        10 |

The test set is relatively small, so test results may have some fluctuation. Therefore, quantitative metrics are analyzed together with PR curves, confusion matrices, and qualitative prediction examples.

---

## 9. Full Dataset Access

Due to file size considerations, the complete dataset is provided separately.

Full dataset download link:

```text
通过网盘分享的文件：dataset_v3_expanded.zip
链接: https://pan.baidu.com/s/1LWmpD3Uu0ibdllD_9S-CdQ?pwd=qp5m 提取码: qp5m 
--来自百度网盘超级会员v4的分享
```

After downloading the complete dataset, extract it and place the `images/` and `labels/` folders under:

```text
dataset/
```

The final structure should become:

```text
dataset/
├── images/
├── labels/
├── sample_images/
├── sample_labels/
└── README_dataset.md
```

Then training and evaluation scripts can directly use:

```text
data.yaml
```

---

## 10. Notes

1. Some background images may have empty label files or no label file. This means that no target object exists in the image.

2. The full dataset should not be directly committed to the Git repository unless Git LFS or another large-file storage solution is used.

3. The sample images and labels in this repository are only used to demonstrate the dataset format and annotation rules.

4. For reproducible training and testing, please download the full dataset and place it under the expected directory structure before running the scripts.

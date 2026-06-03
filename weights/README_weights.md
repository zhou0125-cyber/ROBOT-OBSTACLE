# Model Weights

This folder stores the model weight files used in this project.

## 1. Final Main Model Weight

The final main detection model is:

```text
YOLO11n-512 fullbox
```

The corresponding weight file is:

```text
weights/yolo11n_512_fullbox_exp14_best.pt
```

This model is selected as the final detector because it achieves the best overall performance on the test set among all compared models.

---

## 2. Test Performance

The test-set performance of the final main model is:

| Class | Precision | Recall | mAP50 | mAP50-95 |
|---|---:|---:|---:|---:|
| all | 0.703 | 0.624 | 0.669 | 0.433 |
| rigid_obstacle | 0.711 | 0.571 | 0.584 | 0.391 |
| flexible_obstacle | 0.527 | 0.625 | 0.598 | 0.315 |
| traversable_obstacle | 0.871 | 0.676 | 0.825 | 0.592 |

---

## 3. How to Use

Run test evaluation:

```bash
python scripts/eval_yolo11n_test.py
```

Run final prediction with post-processing:

```bash
python scripts/predict_exp14_filtered_final.py
```

The post-processing pipeline includes:

1. low-confidence candidate generation;
2. class-specific confidence thresholds;
3. geometry filtering;
4. same-class NMS;
5. safety-priority fusion.

---

## 4. Weight File Naming

| Weight File | Description |
|---|---|
| `yolo11n_512_fullbox_exp14_best.pt` | Final YOLO11n-512 fullbox model weight |

---

## 5. YOLO-World Weights

The YOLO-World pretrained weight is not stored in this folder.

The YOLO-World experiments use:

```text
yolov8s-worldv2.pt
```

This file can be automatically downloaded by Ultralytics when running YOLO-World scripts, or it can be manually placed in the project root directory.

YOLO-World is only used for:

1. zero-shot prompt comparison;
2. object-to-action mapping;
3. fine-tuning comparison.

It is not selected as the final main detector.

---

## 6. Notes

- The final YOLO11n weight is relatively small and can be stored in this repository.
- Large pretrained weights, exported models, or temporary training weights are not included.
- `last.pt`, intermediate checkpoints, and full `runs/` directories are not stored here to keep the repository clean.
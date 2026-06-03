from pathlib import Path
import cv2
from ultralytics import YOLO


# =========================================================
# 1. 路径配置
# =========================================================

MODEL_PATH = r"E:\LAIO_Project\v2\runs\detect\runs_robot_obstacle\exp14_yolo11n_fullbox_512\weights\best.pt"

# 可以是单张图片，也可以是图片文件夹
SOURCE = Path(r"E:\LAIO_Project\v2\demo_images_final")

OUT_DIR = Path(r"E:\LAIO_Project\v2\final_system\outputs\exp14_demo_filtered")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# =========================================================
# 2. 类别、阈值、显示颜色
# =========================================================

CLASS_NAMES = {
    0: "rigid_obstacle",
    1: "flexible_obstacle",
    2: "traversable_obstacle",
}

# 最终显示阈值，不是 YOLO 原始 predict 阈值
CLASS_THRESHOLDS = {
    0: 0.18,  # rigid_obstacle
    1: 0.18,  # flexible_obstacle
    2: 0.25,  # traversable_obstacle
}

ROBOT_ACTIONS = {
    0: "Absolute Evasion",
    1: "High-Risk Alert",
    2: "Gait Adjustment",
}

# OpenCV 使用 BGR，不是 RGB
CLASS_COLORS = {
    0: (255, 0, 0),      # rigid: blue
    1: (255, 255, 0),    # flexible: cyan
    2: (0, 255, 0),      # traversable: green
}


# =========================================================
# 3. IoU / NMS / 融合函数
# =========================================================

def iou_xyxy(box_a, box_b):
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0, ix2 - ix1)
    ih = max(0, iy2 - iy1)
    inter = iw * ih

    area_a = max(0, ax2 - ax1) * max(0, ay2 - ay1)
    area_b = max(0, bx2 - bx1) * max(0, by2 - by1)

    union = area_a + area_b - inter
    if union <= 0:
        return 0.0

    return inter / union


def same_class_nms(detections, iou_thres=0.5):
    """
    同类别 NMS：
    同一个类别中，如果两个框高度重叠，只保留置信度更高的框。
    """
    kept = []

    for cls_id in CLASS_NAMES.keys():
        cls_dets = [d for d in detections if d["cls_id"] == cls_id]
        cls_dets = sorted(cls_dets, key=lambda d: d["conf"], reverse=True)

        while cls_dets:
            best = cls_dets.pop(0)
            kept.append(best)

            remain = []
            for det in cls_dets:
                if iou_xyxy(best["box"], det["box"]) < iou_thres:
                    remain.append(det)

            cls_dets = remain

    return kept


def safety_priority_fusion(detections, iou_thres=0.75):
    """
    跨类别安全优先融合：
    如果不同类别的框高度重叠，按照安全风险优先级保留。

    优先级：
    flexible_obstacle > rigid_obstacle > traversable_obstacle
    """
    priority = {
        1: 3,  # flexible: highest risk
        0: 2,  # rigid
        2: 1,  # traversable
    }

    detections = sorted(
        detections,
        key=lambda d: (priority.get(d["cls_id"], 0), d["conf"]),
        reverse=True
    )

    kept = []

    for det in detections:
        keep = True

        for kept_det in kept:
            if iou_xyxy(det["box"], kept_det["box"]) >= iou_thres:
                keep = False
                break

        if keep:
            kept.append(det)

    return kept


# =========================================================
# 4. 几何过滤规则
# =========================================================

def geometry_filter(det, image_w, image_h):
    """
    面向机器人地面避障的几何后处理规则。

    目的：
    1. 去掉极小噪声框；
    2. 减少墙皮、裂缝、阴影、墙面纹理误检；
    3. 保留高置信度的大塑料袋/软袋等真实 flexible_obstacle；
    4. 过滤明显不在地面避障区域的框。
    """
    cls_id = det["cls_id"]
    conf = det["conf"]
    x1, y1, x2, y2 = det["box"]

    box_w = max(0, x2 - x1)
    box_h = max(0, y2 - y1)

    area_ratio = (box_w * box_h) / max(1, image_w * image_h)
    width_ratio = box_w / max(1, image_w)
    height_ratio = box_h / max(1, image_h)

    top_ratio = y1 / image_h
    bottom_ratio = y2 / image_h
    left_ratio = x1 / image_w
    right_ratio = x2 / image_w

    # 1. 极小噪声框过滤
    if area_ratio < 0.0005:
        return False

    # 2. flexible 超大墙面型误检过滤
    # 典型特征：
    # - 面积很大
    # - 宽度很大
    # - 高度很大
    # - 贴近图像顶部
    # - 贴近左右边界
    # - 底部没有真正接近图像最下方
    #
    # 主要用于删除：
    # 墙皮剥落、墙面裂缝、墙面纹理、大片阴影被误检成 flexible 的情况。
    if cls_id == 1:
        if (
            area_ratio > 0.65
            and width_ratio > 0.80
            and height_ratio > 0.60
            and top_ratio < 0.08
            and (left_ratio < 0.05 or right_ratio > 0.95)
            and bottom_ratio < 0.90
        ):
            return False

    # 3. flexible 大框不能一刀切删除
    # 只删除“大面积 + 低置信度”的 flexible 框。
    # 这样可以保留高置信度的大塑料袋、软袋、窗帘等真实柔性障碍物。
    if cls_id == 1 and area_ratio > 0.60 and conf < 0.50:
        return False

    # 4. 低置信度的大 rigid 框，常见于把墙面/背景吞进去
    if cls_id == 0 and area_ratio > 0.45 and conf < 0.35:
        return False

    # 5. traversable 一般应在地面附近
    if cls_id == 2 and bottom_ratio < 0.45:
        return False

    # 6. rigid 如果完全在图像上半部，通常不是地面避障目标
    if cls_id == 0 and bottom_ratio < 0.30:
        return False

    return True


# =========================================================
# 5. 图片读取与绘制
# =========================================================

def get_image_paths(source):
    source = Path(source)

    if source.is_file():
        if source.suffix.lower() not in IMG_EXTS:
            raise ValueError(f"Unsupported image type: {source}")
        return [source]

    if source.is_dir():
        return sorted([
            p for p in source.iterdir()
            if p.is_file() and p.suffix.lower() in IMG_EXTS
        ])

    raise FileNotFoundError(f"Source not found: {source}")


def draw_detections(image, detections):
    canvas = image.copy()

    for det in detections:
        cls_id = det["cls_id"]
        conf = det["conf"]
        x1, y1, x2, y2 = det["box"]

        name = CLASS_NAMES[cls_id]
        action = ROBOT_ACTIONS[cls_id]
        color = CLASS_COLORS[cls_id]

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{name} {conf:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

        action_label = action
        cv2.putText(
            canvas,
            action_label,
            (x1, min(y2 + 24, canvas.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    return canvas


# =========================================================
# 6. 主推理流程
# =========================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model = YOLO(MODEL_PATH)
    image_paths = get_image_paths(SOURCE)

    if not image_paths:
        raise RuntimeError(f"No images found in {SOURCE}")

    print(f"Model: {MODEL_PATH}")
    print(f"Source: {SOURCE}")
    print(f"Images found: {len(image_paths)}")
    print(f"Output: {OUT_DIR}")

    summary_lines = []

    for img_path in image_paths:
        image = cv2.imread(str(img_path))

        if image is None:
            print(f"Failed to read image: {img_path}")
            continue

        image_h, image_w = image.shape[:2]

        # 低阈值只用于生成候选框，不直接作为最终输出
        results = model.predict(
            source=str(img_path),
            imgsz=512,
            conf=0.05,
            iou=0.5,
            device=0,
            verbose=False,
        )

        result = results[0]
        detections = []

        if result.boxes is not None:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if cls_id not in CLASS_THRESHOLDS:
                    continue

                # 类别差异化阈值过滤
                if conf < CLASS_THRESHOLDS[cls_id]:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                det = {
                    "cls_id": cls_id,
                    "class_name": CLASS_NAMES[cls_id],
                    "conf": conf,
                    "box": [x1, y1, x2, y2],
                    "robot_action": ROBOT_ACTIONS[cls_id],
                }

                # 几何规则过滤
                if not geometry_filter(det, image_w, image_h):
                    continue

                detections.append(det)

        # 同类别 NMS
        detections = same_class_nms(detections, iou_thres=0.5)

        # 跨类别安全优先融合
        detections = safety_priority_fusion(detections, iou_thres=0.75)

        output = draw_detections(image, detections)

        out_path = OUT_DIR / img_path.name
        cv2.imwrite(str(out_path), output)

        summary_lines.append(f"\n{img_path.name}")

        if detections:
            for d in detections:
                summary_lines.append(
                    f"  {d['cls_id']} {d['class_name']} "
                    f"conf={d['conf']:.3f} "
                    f"box={d['box']} "
                    f"action={d['robot_action']}"
                )
        else:
            summary_lines.append("  No detections kept.")

    summary_path = OUT_DIR / "summary.txt"
    summary_path.write_text("\n".join(summary_lines), encoding="utf-8")

    print("Done.")
    print(f"Visual results saved to: {OUT_DIR}")
    print(f"Summary saved to: {summary_path}")


if __name__ == "__main__":
    main()
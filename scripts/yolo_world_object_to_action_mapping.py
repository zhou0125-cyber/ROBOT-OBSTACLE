from pathlib import Path
import csv
import cv2
from ultralytics import YOLOWorld


# =========================================================
# 1. 路径配置
# =========================================================

SOURCE_DIR = Path(r"E:\LAIO_Project\v2\yolo_world_object_mapping\images")
OUT_DIR = Path(r"E:\LAIO_Project\v2\yolo_world_object_mapping\outputs\object_to_action_mapping")

# 如果自动下载 yolov8s-worldv2.pt 失败，可以手动下载后改成：
# MODEL_PATH = r"E:\LAIO_Project\v2\yolov8s-worldv2.pt"
MODEL_PATH = "yolov8s-worldv2.pt"

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# 为避免 YOLO-World set_classes 后出现 cuda/cpu mismatch，默认用 CPU。
# 图片不多，CPU 可以接受。
DEVICE = "cpu"

# YOLO-World 基础推理阈值
BASE_CONF = 0.03

# 最终保留阈值。YOLO-World 在 hard cases 上置信度通常偏低，先不要设太高。
KEEP_CONF = 0.05

IMG_SIZE = 640


# =========================================================
# 2. YOLO-World 具体物体词 prompt
# =========================================================

WORLD_CLASSES = [
    # flexible candidates
    "wire",
    "cable",
    "power cord",
    "charging cable",
    "sock",
    "plastic bag",
    "shopping bag",
    "cloth",
    "curtain",

    # rigid candidates
    "box",
    "chair leg",
    "table leg",
    "chair",
    "stool",
    "shoe",
    "slipper",
    "umbrella",

    # traversable candidates
    "floor mat",
    "scale",
    "cardboard",
    "flat cardboard",

    # optional background / false-positive related words
    # 用于观察 YOLO-World 是否会把墙皮、裂缝等识别成非障碍背景类。
    "wall crack",
    "peeling wall",
    "shadow",
    "tile seam",
]


# =========================================================
# 3. 物体词到三类动作标签的映射
# =========================================================

ACTION_MAPPING = {
    # flexible_obstacle
    "wire": "flexible_obstacle",
    "cable": "flexible_obstacle",
    "power cord": "flexible_obstacle",
    "charging cable": "flexible_obstacle",
    "sock": "flexible_obstacle",
    "plastic bag": "flexible_obstacle",
    "shopping bag": "flexible_obstacle",
    "cloth": "flexible_obstacle",
    "curtain": "flexible_obstacle",

    # rigid_obstacle
    "box": "rigid_obstacle",
    "chair leg": "rigid_obstacle",
    "table leg": "rigid_obstacle",
    "chair": "rigid_obstacle",
    "stool": "rigid_obstacle",
    "shoe": "rigid_obstacle",
    "slipper": "rigid_obstacle",
    "umbrella": "rigid_obstacle",

    # traversable_obstacle
    "floor mat": "traversable_obstacle",
    "scale": "traversable_obstacle",
    "cardboard": "traversable_obstacle",
    "flat cardboard": "traversable_obstacle",

    # background / ignore
    "wall crack": "background",
    "peeling wall": "background",
    "shadow": "background",
    "tile seam": "background",
}


ROBOT_ACTIONS = {
    "rigid_obstacle": "Absolute Evasion",
    "flexible_obstacle": "High-Risk Alert",
    "traversable_obstacle": "Gait Adjustment",
    "background": "Ignore",
    "unknown": "Unknown",
}


# OpenCV 使用 BGR
COLORS = {
    "rigid_obstacle": (255, 0, 0),        # blue
    "flexible_obstacle": (255, 255, 0),   # cyan
    "traversable_obstacle": (0, 255, 0),  # green
    "background": (128, 128, 128),        # gray
    "unknown": (255, 255, 255),
}


# =========================================================
# 4. 工具函数
# =========================================================

def get_image_paths(source_dir: Path):
    if not source_dir.exists():
        raise FileNotFoundError(f"Source directory not found: {source_dir}")

    return sorted([
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ])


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


def same_mapped_class_nms(detections, iou_thres=0.5):
    """
    对映射后的三类做 NMS。
    例如 wire 和 cable 都映射为 flexible_obstacle，
    如果两个框重叠，就只保留置信度更高的。
    """
    kept = []

    mapped_classes = sorted(set(d["mapped_class"] for d in detections))

    for mapped_class in mapped_classes:
        cls_dets = [d for d in detections if d["mapped_class"] == mapped_class]
        cls_dets = sorted(cls_dets, key=lambda d: d["confidence"], reverse=True)

        while cls_dets:
            best = cls_dets.pop(0)
            kept.append(best)

            remain = []
            for det in cls_dets:
                if iou_xyxy(best["bbox"], det["bbox"]) < iou_thres:
                    remain.append(det)

            cls_dets = remain

    return kept


def safety_priority_fusion(detections, iou_thres=0.75):
    """
    跨类别高度重叠时，按照机器人安全优先级保留：
    flexible > rigid > traversable > background
    """
    priority = {
        "flexible_obstacle": 4,
        "rigid_obstacle": 3,
        "traversable_obstacle": 2,
        "background": 1,
        "unknown": 0,
    }

    detections = sorted(
        detections,
        key=lambda d: (priority.get(d["mapped_class"], 0), d["confidence"]),
        reverse=True
    )

    kept = []

    for det in detections:
        keep = True

        for kept_det in kept:
            if iou_xyxy(det["bbox"], kept_det["bbox"]) >= iou_thres:
                keep = False
                break

        if keep:
            kept.append(det)

    return kept


def draw_detections(image, detections):
    canvas = image.copy()

    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        word = det["world_class"]
        mapped = det["mapped_class"]
        conf = det["confidence"]
        action = det["robot_action"]

        color = COLORS.get(mapped, (255, 255, 255))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        label = f"{word}->{mapped} {conf:.2f}"
        cv2.putText(
            canvas,
            label,
            (x1, max(20, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            color,
            2,
            cv2.LINE_AA,
        )

        cv2.putText(
            canvas,
            action,
            (x1, min(y2 + 22, canvas.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            color,
            2,
            cv2.LINE_AA,
        )

    return canvas


# =========================================================
# 5. 主流程
# =========================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    image_paths = get_image_paths(SOURCE_DIR)
    if not image_paths:
        raise RuntimeError(f"No images found in {SOURCE_DIR}")

    print(f"Images found: {len(image_paths)}")
    print(f"Model: {MODEL_PATH}")
    print(f"Device: {DEVICE}")
    print(f"Output: {OUT_DIR}")

    model = YOLOWorld(MODEL_PATH)
    model.set_classes(WORLD_CLASSES)

    summary_rows = []
    summary_txt = []

    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Failed to read image: {img_path}")
            continue

        result = model.predict(
            source=str(img_path),
            imgsz=IMG_SIZE,
            conf=BASE_CONF,
            iou=0.5,
            device=DEVICE,
            verbose=False,
        )[0]

        detections = []

        summary_txt.append(f"\n{img_path.name}")

        if result.boxes is not None and len(result.boxes) > 0:
            for box in result.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])

                if conf < KEEP_CONF:
                    continue

                if cls_id < 0 or cls_id >= len(WORLD_CLASSES):
                    continue

                world_class = WORLD_CLASSES[cls_id]
                mapped_class = ACTION_MAPPING.get(world_class, "unknown")
                robot_action = ROBOT_ACTIONS.get(mapped_class, "Unknown")

                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                det = {
                    "image": img_path.name,
                    "world_class": world_class,
                    "mapped_class": mapped_class,
                    "confidence": conf,
                    "bbox": [x1, y1, x2, y2],
                    "robot_action": robot_action,
                }

                detections.append(det)

        if detections:
            detections = same_mapped_class_nms(detections, iou_thres=0.5)
            detections = safety_priority_fusion(detections, iou_thres=0.75)

        if detections:
            for det in detections:
                summary_txt.append(
                    f"  {det['world_class']} -> {det['mapped_class']} "
                    f"conf={det['confidence']:.3f} "
                    f"box={det['bbox']} "
                    f"action={det['robot_action']}"
                )

                summary_rows.append({
                    "image": det["image"],
                    "world_class": det["world_class"],
                    "mapped_class": det["mapped_class"],
                    "confidence": f"{det['confidence']:.4f}",
                    "bbox": det["bbox"],
                    "robot_action": det["robot_action"],
                })
        else:
            summary_txt.append("  No detections kept.")

            summary_rows.append({
                "image": img_path.name,
                "world_class": "",
                "mapped_class": "",
                "confidence": "",
                "bbox": "",
                "robot_action": "No detection",
            })

        canvas = draw_detections(image, detections)

        out_path = OUT_DIR / img_path.name
        cv2.imwrite(str(out_path), canvas)

    # 保存 txt
    summary_txt_path = OUT_DIR / "object_to_action_summary.txt"
    summary_txt_path.write_text("\n".join(summary_txt), encoding="utf-8")

    # 保存 csv
    summary_csv_path = OUT_DIR / "object_to_action_summary.csv"
    with summary_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "image",
                "world_class",
                "mapped_class",
                "confidence",
                "bbox",
                "robot_action",
            ],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print("Done.")
    print(f"Visual results saved to: {OUT_DIR}")
    print(f"TXT summary saved to: {summary_txt_path}")
    print(f"CSV summary saved to: {summary_csv_path}")


if __name__ == "__main__":
    main()
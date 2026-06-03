from pathlib import Path
import cv2
from ultralytics import YOLOWorld


SOURCE_DIR = Path(r"E:\LAIO_Project\v2\yolo_world_repro\images")
OUT_ROOT = Path(r"E:\LAIO_Project\v2\yolo_world_repro\outputs\prompt_ablation")

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


PROMPT_SETS = {
    "A_action_classes": [
        "rigid obstacle",
        "flexible obstacle",
        "traversable obstacle",
    ],

    "B_basic_objects": [
        "wire",
        "cable",
        "sock",
        "plastic bag",
        "shoe",
        "chair leg",
        "table leg",
        "box",
        "floor mat",
        "scale",
    ],

    "C_expanded_objects": [
        "wire",
        "cable",
        "power cord",
        "charging cable",
        "sock",
        "plastic bag",
        "shopping bag",
        "cloth",
        "curtain",
        "slipper",
        "shoe",
        "sneaker",
        "chair leg",
        "table leg",
        "box",
        "cardboard",
        "floor mat",
        "scale",
    ],
}


ACTION_MAPPING = {
    "rigid obstacle": "rigid_obstacle",
    "flexible obstacle": "flexible_obstacle",
    "traversable obstacle": "traversable_obstacle",

    "wire": "flexible_obstacle",
    "cable": "flexible_obstacle",
    "power cord": "flexible_obstacle",
    "charging cable": "flexible_obstacle",
    "sock": "flexible_obstacle",
    "plastic bag": "flexible_obstacle",
    "shopping bag": "flexible_obstacle",
    "cloth": "flexible_obstacle",
    "curtain": "flexible_obstacle",

    "shoe": "rigid_obstacle",
    "slipper": "rigid_obstacle",
    "sneaker": "rigid_obstacle",
    "chair leg": "rigid_obstacle",
    "table leg": "rigid_obstacle",
    "box": "rigid_obstacle",

    "cardboard": "traversable_obstacle",
    "floor mat": "traversable_obstacle",
    "scale": "traversable_obstacle",
}


COLORS = {
    "rigid_obstacle": (255, 0, 0),        # blue in BGR
    "flexible_obstacle": (255, 255, 0),   # cyan in BGR
    "traversable_obstacle": (0, 255, 0),  # green
    "unknown": (255, 255, 255),
}


def get_images(source_dir: Path):
    return sorted([
        p for p in source_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    ])


def draw_one(canvas, box_xyxy, label, mapped_class):
    x1, y1, x2, y2 = box_xyxy
    color = COLORS.get(mapped_class, (255, 255, 255))

    cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
    cv2.putText(
        canvas,
        label,
        (x1, max(20, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        color,
        2,
        cv2.LINE_AA,
    )


def run_prompt_set(model, prompt_name, world_classes, image_paths):
    out_dir = OUT_ROOT / prompt_name
    out_dir.mkdir(parents=True, exist_ok=True)

    model.set_classes(world_classes)

    summary_lines = []
    summary_lines.append(f"Prompt set: {prompt_name}")
    summary_lines.append(f"World classes: {world_classes}")
    summary_lines.append("")

    total_kept = 0
    image_with_detection = 0

    for img_path in image_paths:
        image = cv2.imread(str(img_path))
        if image is None:
            print(f"Failed to read image: {img_path}")
            continue

        result = model.predict(
            source=str(img_path),
            imgsz=640,
            conf=0.03,
            iou=0.5,
            device="cpu",
            verbose=False,
        )[0]

        canvas = image.copy()
        kept_count = 0

        summary_lines.append(f"\n{img_path.name}")

        if result.boxes is None or len(result.boxes) == 0:
            summary_lines.append("  No raw detections.")
            cv2.imwrite(str(out_dir / img_path.name), canvas)
            continue

        for box in result.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])

            # 复现实验中保留较低阈值，便于观察漏检和误检
            if conf < 0.05:
                continue

            word = world_classes[cls_id]
            mapped = ACTION_MAPPING.get(word, "unknown")

            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

            label = f"{word}->{mapped} {conf:.2f}"
            draw_one(canvas, [x1, y1, x2, y2], label, mapped)

            kept_count += 1
            total_kept += 1

            summary_lines.append(
                f"  {word} -> {mapped}, conf={conf:.3f}, box={[x1, y1, x2, y2]}"
            )

        if kept_count == 0:
            summary_lines.append("  No detections kept after conf filter.")
        else:
            image_with_detection += 1

        cv2.imwrite(str(out_dir / img_path.name), canvas)

    summary_lines.append("\n========== Summary ==========")
    summary_lines.append(f"Images total: {len(image_paths)}")
    summary_lines.append(f"Images with detections: {image_with_detection}")
    summary_lines.append(f"Total kept detections: {total_kept}")

    (out_dir / "summary.txt").write_text(
        "\n".join(summary_lines),
        encoding="utf-8"
    )

    print(f"Done: {prompt_name}")
    print(f"Output: {out_dir}")


def main():
    OUT_ROOT.mkdir(parents=True, exist_ok=True)

    image_paths = get_images(SOURCE_DIR)
    if not image_paths:
        raise RuntimeError(f"No images found in {SOURCE_DIR}")

    print(f"Images found: {len(image_paths)}")

    model = YOLOWorld("yolov8s-worldv2.pt")

    for prompt_name, world_classes in PROMPT_SETS.items():
        run_prompt_set(model, prompt_name, world_classes, image_paths)


if __name__ == "__main__":
    main()
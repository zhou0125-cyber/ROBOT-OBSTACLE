from ultralytics import YOLO


def main():
    model = YOLO("weights/yolo11n_512_fullbox_exp14_best.pt")

    model.val(
        data="data.yaml",
        split="test",
        imgsz=512,
        batch=8,
        device=0,
        project="runs/eval",
        name="yolo11n_512_fullbox_test",
    )


if __name__ == "__main__":
    main()
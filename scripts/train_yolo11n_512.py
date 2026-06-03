from ultralytics import YOLO


def main():
    model = YOLO("yolo11n.pt")

    model.train(
        data="data.yaml",
        epochs=120,
        imgsz=512,
        batch=8,
        workers=2,
        device=0,
        cache=False,
        close_mosaic=10,
        project="runs/detect",
        name="exp14_yolo11n_512_fullbox",
    )


if __name__ == "__main__":
    main()
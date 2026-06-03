from multiprocessing import freeze_support
from ultralytics import YOLOWorld


def main():
    model = YOLOWorld("yolov8s-worldv2.pt")

    model.train(
        data=r"E:\LAIO_Project\v2\dataset_v3_expanded\data_world.yaml",
        epochs=80,
        imgsz=512,
        batch=1,
        patience=20,
        workers=0,
        device=0,
        cache=False,
        close_mosaic=10,
        lr0=0.001,
        project=r"E:\LAIO_Project\v2\runs\detect\runs_robot_obstacle",
        name="exp_world_finetune_512_b1",
    )


if __name__ == "__main__":
    freeze_support()
    main()
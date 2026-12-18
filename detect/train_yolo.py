"""Train a YOLOv8 leaf + disease detector on PlantDoc, on the GPU.
run from the repo folder:  env\\Scripts\\python.exe detect\\train_yolo.py   (re-run to resume after a crash)
dashboard:          env\\Scripts\\tensorboard.exe --logdir detect\\runs  ->  http://localhost:6006"""
from pathlib import Path

from ultralytics import YOLO, settings

RUNS = Path(__file__).resolve().parent / "runs"
LAST = RUNS / "plantdoc" / "weights" / "last.pt"


def main():
    settings.update({"tensorboard": True})
    if LAST.exists():
        YOLO(str(LAST)).train(resume=True)
        return
    YOLO("yolov8s.pt").train(data=str(Path("plantdoc_yolo/data.yaml").resolve()), epochs=80, patience=20,
                             imgsz=640, batch=16, device=0, workers=2, project=str(RUNS), name="plantdoc",
                             exist_ok=True, seed=42)


if __name__ == "__main__":
    main()

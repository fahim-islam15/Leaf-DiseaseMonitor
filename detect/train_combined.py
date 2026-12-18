"""Fine-tune the PlantDoc detector on PlantDoc + your photos (32 classes), on the GPU.
run from the repo folder:  env\\Scripts\\python.exe detect\\train_combined.py"""
from pathlib import Path

from ultralytics import YOLO

RUNS = Path(__file__).resolve().parent / "runs"


def main():
    YOLO(str(RUNS / "plantdoc" / "weights" / "best.pt")).train(
        data=str(Path("combined_yolo/data.yaml").resolve()), epochs=40, patience=15, imgsz=640, batch=16,
        device=0, workers=2, project=str(RUNS), name="combined", exist_ok=True, seed=42)


if __name__ == "__main__":
    main()

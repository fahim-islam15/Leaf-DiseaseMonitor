"""PlantDoc + the hand-checked clean subset of 'my dataset' -> one YOLO dataset (32 classes).
run from the repo folder:  env\\Scripts\\python.exe detect\\build_combined.py"""
import shutil
from pathlib import Path

PD, MY, OUT = Path("plantdoc_yolo"), Path("mydata_yolo"), Path("combined_yolo")
pd_names = [l.split(": ", 1)[1] for l in (PD / "data.yaml").read_text().splitlines() if l.startswith("  ")]
NEW = ["healthy leaf", "damaged leaf", "dry leaf"]
names = pd_names + NEW

# photo number -> label, checked by eye (all boxes in the photo get this label)
CLEAN = {17: 0, 18: 0, 19: 0, 20: 0, 23: 0, 28: 0,
         11: 1, 12: 1, 16: 1,
         32: 2, 34: 2, 36: 2, 37: 2, 38: 2, 39: 2, 50: 2}
HOLD_OUT = {16, 28, 50}  # one per label, kept for testing
REPEAT = 15  # small set: repeat it so it isn't drowned out by PlantDoc's 2,334 photos

shutil.rmtree(OUT, ignore_errors=True)
for split in ("train", "val"):
    (OUT / "images" / split).mkdir(parents=True)
    (OUT / "labels" / split).mkdir(parents=True)
    for img in (PD / "images" / split).iterdir():
        shutil.copy(img, OUT / "images" / split / img.name)
        shutil.copy(PD / "labels" / split / f"{img.stem}.txt", OUT / "labels" / split / f"{img.stem}.txt")

n_boxes = {0: 0, 1: 0, 2: 0}
for k, cls in CLEAN.items():
    stem = f"my_{k:03d}"
    lines = [l for l in (MY / "labels" / f"{stem}.txt").read_text().splitlines() if l.strip()]
    lines = [f"{len(pd_names) + cls} " + l.split(" ", 1)[1] for l in lines]
    n_boxes[cls] += len(lines)
    copies = [("val", stem)] if k in HOLD_OUT else [("train", f"{stem}_r{r:02d}") for r in range(REPEAT)]
    for split, name in copies:
        shutil.copy(MY / "images" / f"{stem}.jpg", OUT / "images" / split / f"{name}.jpg")
        (OUT / "labels" / split / f"{name}.txt").write_text("\n".join(lines))

yaml = [f"path: {OUT.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
(OUT / "data.yaml").write_text("\n".join(yaml) + "\n")
print(f"{len(names)} classes; your boxes: healthy {n_boxes[0]}, damaged {n_boxes[1]}, dry {n_boxes[2]}")
print("train images:", len(list((OUT / "images/train").iterdir())), "| val images:", len(list((OUT / "images/val").iterdir())))

"""Leaf crops + background crops -> tinyml/data/{train,val}/{no_leaf,healthy,diseased}/*.jpg (112x112).
run from the repo folder:  env\\Scripts\\python.exe tinyml\\build_dataset.py"""
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

random.seed(0)
OUT, SIZE = Path("tinyml/data"), 112
PD, MY = Path("plantdoc_yolo"), Path("mydata_yolo")
names = [l.split(": ", 1)[1] for l in (PD / "data.yaml").read_text().splitlines() if l.startswith("  ")]
HEALTHY = {i for i, n in enumerate(names) if not any(w in n.lower() for w in
           ("scab", "rust", "spot", "blight", "mildew", "virus", "mold", "mites", "rot"))}
CLEAN = {17: "healthy", 18: "healthy", 19: "healthy", 20: "healthy", 23: "healthy", 28: "healthy",
         11: "diseased", 12: "diseased", 16: "diseased",
         32: "diseased", 34: "diseased", 36: "diseased", 37: "diseased", 38: "diseased", 39: "diseased", 50: "diseased"}
HOLD_OUT = {16, 28, 50}
count = {}


def save(img, split, cls):
    d = OUT / split / cls
    d.mkdir(parents=True, exist_ok=True)
    k = count[(split, cls)] = count.get((split, cls), 0) + 1
    img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR).save(d / f"{k:05d}.jpg", quality=92)


def square(img, cx, cy, side):
    side = min(side, img.width, img.height)
    x = min(max(0, cx - side / 2), img.width - side)
    y = min(max(0, cy - side / 2), img.height - side)
    return img.crop((int(x), int(y), int(x + side), int(y + side)))


def green_share(img):
    h, s, v = np.asarray(img.convert("HSV").resize((48, 48))).transpose(2, 0, 1).astype(int)
    return float(((h > 30) & (h < 110) & (s > 50) & (v > 40)).mean())


def boxes_of(label_file, w, h):
    out = []
    for line in label_file.read_text().split("\n"):
        if line.strip():
            c, x, y, bw, bh = line.split()
            x, y, bw, bh = float(x) * w, float(y) * h, float(bw) * w, float(bh) * h
            out.append((int(c), x - bw / 2, y - bh / 2, x + bw / 2, y + bh / 2))
    return out


def backgrounds(img, boxes, split, n):
    for _ in range(n * 6):
        if n == 0:
            break
        side = random.uniform(0.2, 0.5) * min(img.size)
        x, y = random.uniform(0, img.width - side), random.uniform(0, img.height - side)
        inter = sum(max(0, min(x + side, b[3]) - max(x, b[1])) * max(0, min(y + side, b[4]) - max(y, b[2])) for b in boxes)
        crop = img.crop((int(x), int(y), int(x + side), int(y + side)))
        if inter < 0.02 * side * side and green_share(crop) < 0.12:
            save(crop, split, "no_leaf"); n -= 1


shutil.rmtree(OUT, ignore_errors=True)
# 1) PlantDoc leaf boxes (+ background patches from the same photos)
for split in ("train", "val"):
    for f in sorted((PD / "images" / split).iterdir()):
        img = Image.open(f).convert("RGB")
        boxes = boxes_of(PD / "labels" / split / f"{f.stem}.txt", *img.size)
        for c, x1, y1, x2, y2 in boxes:
            if min(x2 - x1, y2 - y1) >= 48:
                save(square(img, (x1 + x2) / 2, (y1 + y2) / 2, 1.1 * max(x2 - x1, y2 - y1)), split,
                     "healthy" if c in HEALTHY else "diseased")
        backgrounds(img, boxes, split, 3)
# 2) PlantDoc classification folders (train/ and test/)
for folder, split in ((Path("train"), "train"), (Path("test"), "val")):
    for d in folder.iterdir():
        cls = "healthy" if d.name.lower().endswith("_leaf") and d.name.lower().count("_") <= 2 and not any(
            w in d.name.lower() for w in ("scab", "rust", "spot", "blight", "mildew", "virus", "mold", "rot")) else "diseased"
        for f in d.iterdir():
            try:
                img = Image.open(f).convert("RGB")
            except Exception:
                continue
            save(square(img, img.width / 2, img.height / 2, min(img.size)), split, cls)
# 3) your own photos (hand-checked subset) + their backgrounds
for k, cls in CLEAN.items():
    f = MY / "images" / f"my_{k:03d}.jpg"
    img = Image.open(f).convert("RGB")
    boxes = boxes_of(MY / "labels" / f"my_{k:03d}.txt", *img.size)
    split = "val" if k in HOLD_OUT else "train"
    for _ in range(1 if split == "val" else 5):
        for c, x1, y1, x2, y2 in boxes:
            j = 1 if split == "val" else random.uniform(1.0, 1.3)
            save(square(img, (x1 + x2) / 2, (y1 + y2) / 2, j * max(x2 - x1, y2 - y1)), split, cls)
    backgrounds(img, boxes, split, 6)
# 4) ESP32 camera frames with no leaf (room, walls, hands)
frames = sorted(Path("tinyml/esp_noleaf").glob("*.jpg")) + sorted(Path("detect/samples").glob("pipeline_cam_frame*.jpg"))
random.shuffle(frames)
for i, f in enumerate(frames):
    img, split = Image.open(f).convert("RGB"), "val" if i % 6 == 0 else "train"
    for _ in range(8 if split == "val" else 45):
        side = random.uniform(0.35, 1.0) * min(img.size)
        save(square(img, random.uniform(side / 2, img.width - side / 2), random.uniform(side / 2, img.height - side / 2), side), split, "no_leaf")
for k in sorted(count):
    print(k, count[k])

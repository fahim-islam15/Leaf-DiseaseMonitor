"""Demo dataset (4 classes) for the pothos demo leaves -> tinyml/data_demo/ (separate from tinyml/data).
  base/{train,val}/{no_leaf,healthy,sick,dry}   PlantDoc crops, your houseplant photos, ESP32 room frames
  demo/<photo>/{train,test}/<class>/            crops of each demo photo, kept apart so a photo can be held out
run from the repo folder:  env\\Scripts\\python.exe tinyml\\build_demo.py"""
import io
import json
import random
import shutil
from pathlib import Path

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter, ImageOps

random.seed(0)
OUT, SIZE = Path("tinyml/data_demo"), 112
PD, MY, DEMO = Path("plantdoc_yolo"), Path("mydata_yolo"), Path("Project demo leafs")
names = [l.split(": ", 1)[1] for l in (PD / "data.yaml").read_text().splitlines() if l.startswith("  ")]
SICK_WORDS = ("scab", "rust", "spot", "blight", "mildew", "virus", "mold", "mites", "rot")
HEALTHY = {i for i, n in enumerate(names) if not any(w in n.lower() for w in SICK_WORDS)}
MINE = {17: "healthy", 18: "healthy", 19: "healthy", 20: "healthy", 23: "healthy", 28: "healthy",
        11: "sick", 12: "sick", 16: "sick",
        32: "dry", 34: "dry", 36: "dry", 37: "dry", 38: "dry", 39: "dry", 50: "dry"}
MINE_VAL = {16, 28, 50}
# the 11 demo photos (sorted by file name), labels checked by you
DEMO_LABELS = ["sick", "healthy", "healthy", "sick", "sick", "dry", "sick", "healthy", "healthy", "sick", "sick"]
count = {}


def save(img, folder):
    folder.mkdir(parents=True, exist_ok=True)
    k = count[folder] = count.get(folder, 0) + 1
    img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR).save(folder / f"{k:05d}.jpg", quality=92)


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


def backgrounds(img, boxes, folder, n):
    for _ in range(n * 6):
        if n == 0:
            break
        side = random.uniform(0.2, 0.5) * min(img.size)
        x, y = random.uniform(0, img.width - side), random.uniform(0, img.height - side)
        inter = sum(max(0, min(x + side, b[3]) - max(x, b[1])) * max(0, min(y + side, b[4]) - max(y, b[2])) for b in boxes)
        crop = img.crop((int(x), int(y), int(x + side), int(y + side)))
        if inter < 0.02 * side * side and green_share(crop) < 0.12:
            save(crop, folder); n -= 1


def esp32_look(img):
    """Make a phone photo look like the ESP32 camera: low resolution, softer, duller colours, JPEG artefacts."""
    small = img.resize((random.randint(90, 160),) * 2, Image.BILINEAR).filter(ImageFilter.GaussianBlur(random.uniform(0, 0.8)))
    small = ImageEnhance.Color(small).enhance(random.uniform(0.55, 1.0))
    small = ImageEnhance.Brightness(small).enhance(random.uniform(0.8, 1.2))
    b = io.BytesIO(); small.save(b, "JPEG", quality=random.randint(35, 75))
    return Image.open(b).convert("RGB")


shutil.rmtree(OUT, ignore_errors=True)
base = OUT / "base"
# 1) PlantDoc leaf boxes + background patches
for split in ("train", "val"):
    for f in sorted((PD / "images" / split).iterdir()):
        img = Image.open(f).convert("RGB")
        boxes = boxes_of(PD / "labels" / split / f"{f.stem}.txt", *img.size)
        for c, x1, y1, x2, y2 in boxes:
            if min(x2 - x1, y2 - y1) >= 48:
                save(square(img, (x1 + x2) / 2, (y1 + y2) / 2, 1.1 * max(x2 - x1, y2 - y1)),
                     base / split / ("healthy" if c in HEALTHY else "sick"))
        backgrounds(img, boxes, base / split / "no_leaf", 3)
# 2) PlantDoc classification folders
for folder, split in ((Path("train"), "train"), (Path("test"), "val")):
    for d in folder.iterdir():
        n = d.name.lower()
        cls = "healthy" if n.endswith("_leaf") and n.count("_") <= 2 and not any(w in n for w in SICK_WORDS) else "sick"
        for f in d.iterdir():
            try:
                img = Image.open(f).convert("RGB")
            except Exception:
                continue
            save(square(img, img.width / 2, img.height / 2, min(img.size)), base / split / cls)
# 3) your houseplant photos: healthy / sick / dry (dry is its own class here)
for k, cls in MINE.items():
    img = Image.open(MY / "images" / f"my_{k:03d}.jpg").convert("RGB")
    boxes = boxes_of(MY / "labels" / f"my_{k:03d}.txt", *img.size)
    split = "val" if k in MINE_VAL else "train"
    for _ in range(1 if split == "val" else (25 if cls == "dry" else 8)):  # dry is rare: repeat it more
        for c, x1, y1, x2, y2 in boxes:
            j = 1 if split == "val" else random.uniform(1.0, 1.35)
            crop = square(img, (x1 + x2) / 2, (y1 + y2) / 2, j * max(x2 - x1, y2 - y1))
            save(crop if split == "val" else esp32_look(crop), base / split / cls)
    backgrounds(img, boxes, base / split / "no_leaf", 6)
# 4) ESP32 room frames (no leaf)
frames = sorted(Path("tinyml/esp_noleaf").glob("*.jpg"))
random.shuffle(frames)
for i, f in enumerate(frames):
    img, split = Image.open(f).convert("RGB"), "val" if i % 6 == 0 else "train"
    for _ in range(8 if split == "val" else 45):
        side = random.uniform(0.35, 1.0) * min(img.size)
        save(square(img, random.uniform(side / 2, img.width - side / 2), random.uniform(side / 2, img.height - side / 2), side),
             base / split / "no_leaf")
# 5) the 11 demo photos: many varied crops for training, 5 plain centre crops for testing
photos = sorted(DEMO.glob("*.jpg"))
assert len(photos) == len(DEMO_LABELS), "demo folder changed: update DEMO_LABELS"
for p, (f, cls) in enumerate(zip(photos, DEMO_LABELS), 1):
    img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    img.thumbnail((1200, 1200))
    w, h = img.size
    d = OUT / "demo" / f"{p:02d}"
    for _ in range(120):  # like holding the leaf in front of the camera: off-centre, nearer / farther, tilted
        side = random.uniform(0.55, 1.0) * min(w, h)
        crop = square(img, w / 2 + random.uniform(-0.15, 0.15) * w, h / 2 + random.uniform(-0.12, 0.12) * h, side)
        crop = crop.rotate(random.uniform(-25, 25), Image.BILINEAR)
        m = int(crop.width * 0.15)  # cut away the black corners the rotation leaves
        crop = crop.crop((m, m, crop.width - m, crop.height - m))
        save(esp32_look(crop), d / "train" / cls)
    for s in (0.6, 0.7, 0.8, 0.9, 1.0):  # what the camera sees with the leaf held in the middle
        save(esp32_look(square(img, w / 2, h / 2, s * min(w, h))), d / "test" / cls)
    for _ in range(15):  # background-only corners of the demo photos (floor tiles, pot) as extra no-leaf
        side = random.uniform(0.2, 0.35) * min(w, h)
        crop = img.crop((0, 0, int(side), int(side))) if random.random() < 0.5 else img.crop((w - int(side), h - int(side), w, h))
        if green_share(crop) < 0.12:
            save(esp32_look(crop), d / "train" / "no_leaf")

(OUT / "demo_labels.json").write_text(json.dumps({f"{p:02d}": [f.name, c] for p, (f, c) in enumerate(zip(photos, DEMO_LABELS), 1)}, indent=1))
for k in sorted(count, key=str):
    print(k, count[k])

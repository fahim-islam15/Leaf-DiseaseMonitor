"""Give each OWLv2 box a draft label (healthy / damaged / dry) from its colours, and export YOLO label files
for all photos, so they can be checked or corrected (e.g. imported into makesense.ai).
run from the repo folder:  env\\Scripts\\python.exe detect\\label_mydata.py"""
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

SRC, OUT = Path("my dataset"), Path("mydata_yolo")
CLASSES = ["healthy leaf", "damaged leaf", "dry leaf"]
boxes = json.loads(Path("detect/mydata_boxes.json").read_text())


def health(img, box):
    """Colour rule: green share vs yellow/brown share inside the box (background-like grey/white ignored)."""
    hsv = np.asarray(img.crop(box).resize((96, 96)).convert("HSV")).reshape(-1, 3).astype(int)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    plant = (s > 45) & (v > 35)
    if plant.sum() < 50:
        return None, 0, 0
    green = ((h >= 26) & (h <= 70) & plant).sum() / plant.sum()       # ~37-100 degrees
    brown = ((h >= 4) & (h <= 25) & plant).sum() / plant.sum()        # ~6-35 degrees: yellow/orange/brown
    if green < 0.15 and brown > 0.4:
        return 2, green, brown
    if brown > 0.12:
        return 1, green, brown
    return 0, green, brown


(OUT / "images").mkdir(parents=True, exist_ok=True)
(OUT / "labels").mkdir(parents=True, exist_ok=True)
(OUT / "classes.txt").write_text("\n".join(CLASSES) + "\n")
counts = [0, 0, 0]
review = []
for k, (name, info) in enumerate(boxes.items()):
    img = ImageOps.exif_transpose(Image.open(SRC / name)).convert("RGB")
    img.thumbnail((1280, 1280))
    w, h = img.size
    stem = f"my_{k:03d}"
    img.save(OUT / "images" / f"{stem}.jpg", quality=92)
    lines, drawn = [], img.copy()
    d = ImageDraw.Draw(drawn)
    for b in info["boxes"]:
        c, g, br = health(img, b)
        if c is None:
            continue
        counts[c] += 1
        lines.append(f"{c} {(b[0] + b[2]) / 2 / w:.6f} {(b[1] + b[3]) / 2 / h:.6f} {(b[2] - b[0]) / w:.6f} {(b[3] - b[1]) / h:.6f}")
        color = [(40, 200, 70), (255, 140, 0), (150, 90, 40)][c]
        d.rectangle(b, outline=color, width=max(4, w // 150))
        d.text((b[0] + 6, b[1] + 4), CLASSES[c].split()[0], fill=color, font_size=max(20, w // 22))
    (OUT / "labels" / f"{stem}.txt").write_text("\n".join(lines))
    drawn.thumbnail((300, 300))
    review.append((k, drawn))

W = 300
sheet = Image.new("RGB", (W * 6, W * ((len(review) + 5) // 6)), "white")
for i, (k, im) in enumerate(review):
    x, y = (i % 6) * W, (i // 6) * W
    sheet.paste(im, (x, y))
    ImageDraw.Draw(sheet).text((x + 4, y + 2), f"#{k}", fill="red", font_size=22)
sheet.save("detect/mydata_labels_sheet.jpg", quality=85)
print("draft labels:", dict(zip(CLASSES, counts)), "| written to", OUT)

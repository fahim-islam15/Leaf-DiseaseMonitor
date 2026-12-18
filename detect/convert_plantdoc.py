"""Convert PlantDoc (Pascal VOC XML) to YOLO format.
run from the repo folder:  env\\Scripts\\python.exe detect\\convert_plantdoc.py"""
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image

SRC = Path("plantdoc_det/data")
OUT = Path("plantdoc_yolo")
SPLITS = {"TRAIN": "train", "TEST": "val"}

pairs = {}
for split in SPLITS:
    for img in (SRC / split).iterdir():
        if img.suffix.lower() in (".jpg", ".jpeg", ".png") and img.with_suffix(".xml").exists():
            pairs.setdefault(split, []).append(img)

names = sorted({o.findtext("name").strip() for imgs in pairs.values() for img in imgs
                for o in ET.parse(img.with_suffix(".xml")).getroot().iter("object")})
cid = {n: i for i, n in enumerate(names)}

shutil.rmtree(OUT, ignore_errors=True)
for split, imgs in pairs.items():
    (OUT / "images" / SPLITS[split]).mkdir(parents=True)
    (OUT / "labels" / SPLITS[split]).mkdir(parents=True)
    kept = boxes = 0
    for i, img in enumerate(imgs):
        try:
            w, h = Image.open(img).size  # real size; XML sizes are sometimes wrong
        except Exception:
            continue
        lines = []
        for o in ET.parse(img.with_suffix(".xml")).getroot().iter("object"):
            b = o.find("bndbox")
            x1, y1, x2, y2 = (float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
            x1, x2 = sorted((max(0, min(w, x1)), max(0, min(w, x2))))
            y1, y2 = sorted((max(0, min(h, y1)), max(0, min(h, y2))))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            lines.append(f"{cid[o.findtext('name').strip()]} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                         f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
        if not lines:
            continue
        stem = f"{i:05d}"  # short safe names
        shutil.copy(img, OUT / "images" / SPLITS[split] / f"{stem}{img.suffix.lower()}")
        (OUT / "labels" / SPLITS[split] / f"{stem}.txt").write_text("\n".join(lines))
        kept += 1
        boxes += len(lines)
    print(f"{SPLITS[split]}: {kept} images, {boxes} boxes")

yaml = [f"path: {OUT.resolve().as_posix()}", "train: images/train", "val: images/val", "names:"]
yaml += [f"  {i}: {n}" for i, n in enumerate(names)]
(OUT / "data.yaml").write_text("\n".join(yaml) + "\n")
print(f"{len(names)} classes, wrote {OUT / 'data.yaml'}")

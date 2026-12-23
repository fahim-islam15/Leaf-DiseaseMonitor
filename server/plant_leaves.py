"""Every leaf of the pothos plant, each with its own health (no_leaf / healthy / sick / dry).

1. Find the leaves: the 'combined' YOLO detector (PlantDoc + your houseplant photos, detect/train_combined.py),
   run at 640 and 1024 px with a low confidence (0.1), so it boxes pale pothos leaves too. Its plant / disease
   names are not used (it doesn't know pothos); only the boxes. A box is kept when >= 20 % of it has leaf colour
   (the colour table trained on the reference photos, framer.leaf_mask): that removes boxes on the background.
   On a real camera frame with ~11 leaves this finds 6 (the PlantDoc detector: 3), and none on empty-room frames.
2. Judge each leaf: the small pothos CNN (pothos.py) on a square crop around the leaf.
"""
import os

import numpy as np
from PIL import Image

from framer import leaf_mask
from predictor import _nms

HERE = os.path.dirname(os.path.abspath(__file__))


class PlantLeaves:
    def __init__(self, pothos, conf=0.1, min_leaf=0.2, iou=0.45):
        import torch
        from ultralytics import YOLO
        self.device = 0 if torch.cuda.is_available() and os.environ.get("USE_GPU", "1") == "1" else "cpu"
        self.yolo = YOLO(os.path.join(HERE, "leaf_detector.pt"))
        self.pothos, self.conf, self.min_leaf, self.iou = pothos, conf, min_leaf, iou

    def boxes(self, img):
        b, c = [], []
        for size in (640, 1024):
            r = self.yolo.predict(img, conf=self.conf, imgsz=size, device=self.device, verbose=False)[0]
            b += r.boxes.xyxy.tolist()
            c += r.boxes.conf.tolist()
        if not b:
            return []
        b, c = np.array(b), np.array(c)
        out = []
        for i in _nms(b, c, self.iou):
            box = [int(round(v)) for v in b[i]]
            if (box[2] - box[0]) * (box[3] - box[1]) < 0.01 * img.width * img.height:
                continue  # under 1 % of the picture: a speck of background, not a leaf (real leaves are several %)
            crop = np.asarray(img.crop(box).resize((48, 48)))
            if (leaf_mask(crop) > 0).mean() >= self.min_leaf:  # mostly leaf colour, not background
                out.append(box)
        return out

    def __call__(self, img, max_leaves=12):
        """List of leaves: box (pixels), class, confidence, probabilities, sorted left to right."""
        img = img.convert("RGB")
        leaves = []
        for box in self.boxes(img)[:max_leaves]:
            x1, y1, x2, y2 = box
            side = int(1.1 * max(x2 - x1, y2 - y1))  # square crop around the leaf, like the training crops
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            sq = (max(0, cx - side // 2), max(0, cy - side // 2), min(img.width, cx + side // 2), min(img.height, cy + side // 2))
            _, _, probs = self.pothos(img.crop(sq))
            # the box is already a leaf (detector + leaf colour), so only healthy / sick / dry are left to decide:
            # the CNN learned mostly whole-plant pictures and often says 'no_leaf' on single-leaf close-ups
            health = {k: probs[k] for k in ("healthy", "sick", "dry")}
            total = sum(health.values()) or 1.0
            health = {k: v / total for k, v in health.items()}
            cls = max(health, key=health.get)
            leaves.append({"box": box, "cls": cls, "confidence": health[cls],
                           "probs": {k: round(v, 3) for k, v in health.items()}})
        return sorted(leaves, key=lambda l: l["box"][0])

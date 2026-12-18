"""Leaf + disease detector (YOLOv8, PlantDoc): NVIDIA GPU (PyTorch CUDA) if available, otherwise CPU (ONNX Runtime)."""
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

HERE = Path(__file__).parent


def letterbox(img, size=640):
    """Resize into a size x size grey canvas. Returns the network input plus scale and offsets."""
    img = img.convert("RGB")
    w, h = img.size
    s = size / max(w, h)
    nw, nh = round(w * s), round(h * s)
    canvas = Image.new("RGB", (size, size), (114, 114, 114))
    dx, dy = (size - nw) // 2, (size - nh) // 2
    canvas.paste(img.resize((nw, nh), Image.BILINEAR), (dx, dy))
    return (np.asarray(canvas, np.float32) / 255).transpose(2, 0, 1)[None], s, dx, dy


class Detector:
    """YOLOv8 leaf detector (PlantDoc, 29 classes): GPU (PyTorch CUDA + detector.pt), else CPU (detector.onnx).
    Turn the GPU off with USE_GPU=0."""

    # conf 0.45: fewer false boxes (85 -> 48 on the test set) for 81% -> 74% of leaves found.
    # min_color 0.15: real leaf boxes are >= 35% clearly coloured pixels (99% of them); walls/ceilings are 0-8%;
    # kept low because the ESP32 camera's colours are pale.
    def __init__(self, conf=0.45, iou=0.5, min_color=0.15, use_gpu=os.environ.get("USE_GPU", "1") == "1"):
        self.min_color = min_color
        self.big_conf = float(os.environ.get("BIG_CONF", "0.55"))  # stricter for the extra 1024 pass
        self.labels = json.loads((HERE / "detector_labels.json").read_text())
        self.conf, self.iou, self.device = conf, iou, "CPU"
        if use_gpu and (HERE / "detector.pt").exists():
            try:  # PyTorch is only needed for the GPU; the CPU path works without it
                import torch
                from ultralytics import YOLO
                if torch.cuda.is_available():
                    self.torch = torch
                    self.net = YOLO(str(HERE / "detector.pt")).model.to("cuda").eval()
                    self.device = "GPU"
            except Exception as e:
                print("GPU not usable:", e)
        if self.device == "CPU":
            self.sess = ort.InferenceSession(str(HERE / "detector.onnx"), providers=["CPUExecutionProvider"])
        print(f"Leaf detector running on {self.device}")

    def _forward(self, x):
        """Network output (1, 4 + classes, 8400), the same on every device."""
        if self.device == "GPU":
            with self.torch.no_grad():
                out = self.net(self.torch.from_numpy(x).to("cuda"))
            return (out[0] if isinstance(out, (list, tuple)) else out).float().cpu().numpy()
        return self.sess.run(None, {self.sess.get_inputs()[0].name: x})[0]

    def _candidates(self, img, size, min_conf):
        w, h = img.size
        x, s, dx, dy = letterbox(img, size)
        out = self._forward(x)[0].T  # (anchors, 4 + classes)
        scores = out[:, 4:]
        cls, conf = scores.argmax(1), scores.max(1)
        keep = conf >= min_conf
        boxes, cls, conf = out[keep, :4], cls[keep], conf[keep]
        xyxy = np.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                         boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], 1)
        xyxy = (xyxy - [dx, dy, dx, dy]) / s
        return np.clip(xyxy, 0, [w, h, w, h]), cls, conf

    def __call__(self, img):
        w, h = img.size
        # 640 suits close leaves (the model was trained at 640). On the GPU, big camera frames (1024x768)
        # also run at full size, which finds small/far leaves; the boxes of both are merged.
        passes = [(640, self.conf)]
        if self.device == "GPU" and max(w, h) > 640:
            passes.append((min(1024, -(-max(w, h) // 32) * 32), self.big_conf))
        parts = [self._candidates(img, s, c) for s, c in passes]
        xyxy, cls, conf = (np.concatenate(v) for v in zip(*parts))
        leaves = []
        for i in _nms(xyxy, conf, self.iou):
            box = [round(float(v)) for v in xyxy[i]]
            if box[2] - box[0] < 4 or box[3] - box[1] < 4 or _color_share(img, box) < self.min_color:
                continue  # grey/white area (wall, ceiling, window): not a leaf
            leaves.append({"box": box, "detected": self.labels[cls[i]], "detect_conf": round(float(conf[i]), 4)})
        return leaves


def _color_share(img, box):
    """Share of clearly coloured pixels (saturation and brightness not low) inside a box."""
    hsv = np.asarray(img.convert("RGB").crop(box).resize((64, 64)).convert("HSV"))
    return float(((hsv[..., 1] > 50) & (hsv[..., 2] > 30)).mean())


def _nms(boxes, scores, iou):
    order, keep = scores.argsort()[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        order = order[1:][inter / (area[i] + area[order[1:]] - inter + 1e-9) < iou]
    return keep


TO_PV = {  # PlantDoc detector class -> PlantVillage-style name used everywhere else
    "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust", "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy", "Potato leaf": "Potato___healthy",
    "Potato leaf early blight": "Potato___Early_blight", "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy", "Soyabean leaf": "Soybean___healthy", "Soybean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew", "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight", "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy", "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight", "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot",
}


def _inside(a, b):
    """Share of box a that lies inside box b."""
    w = max(0, min(a[2], b[2]) - max(a[0], b[0])); h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return w * h / max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))


class LeafAnalyzer:
    """Find each leaf and name its plant + disease with the PlantDoc detector.
    (On real-world leaves the detector names 60% right vs 26% for the PlantVillage classifier, so it does both.)"""

    def __init__(self, max_leaves=8):
        self.detector, self.max_leaves = Detector(), max_leaves
        self.device = self.detector.device

    def __call__(self, img, threshold=0.6):
        leaves = []
        for leaf in sorted(self.detector(img), key=lambda l: -l["detect_conf"]):
            leaf["label"], leaf["confidence"] = TO_PV.get(leaf["detected"], leaf["detected"]), leaf["detect_conf"]
            if not any(k["label"] == leaf["label"] and _inside(leaf["box"], k["box"]) > 0.8 for k in leaves):
                leaves.append(leaf)  # skip a box that is mostly inside a surer box of the same kind (same leaf twice)
        leaves = leaves[:self.max_leaves]
        if not leaves:
            return {"label": "no leaf", "confidence": 0.0, "top3": [], "leaves": []}
        sick = [l for l in leaves if "healthy" not in l["label"] and l["confidence"] >= threshold]
        main = max(sick or leaves, key=lambda l: l["confidence"])  # report a disease if any leaf has one
        label = main["label"] if main["confidence"] >= threshold else "uncertain"
        top3, seen = [], set()  # most confident distinct labels in the picture
        for l in sorted(leaves, key=lambda l: -l["confidence"]):
            if l["label"] not in seen and len(top3) < 3:
                seen.add(l["label"])
                top3.append({"label": l["label"], "confidence": l["confidence"]})
        return {"label": label, "confidence": main["confidence"], "top3": top3, "leaves": leaves}


def draw(img, result):
    """Copy of the image with a box and label for each leaf."""
    from PIL import ImageDraw, ImageFont
    img = img.convert("RGB").copy()
    d = ImageDraw.Draw(img)
    lw = max(2, img.width // 250)
    font = ImageFont.load_default(size=max(12, img.width // 40))
    for leaf in result["leaves"]:
        ok = "healthy" in leaf["label"]
        color = (40, 180, 70) if ok else (230, 60, 40)
        d.rectangle(leaf["box"], outline=color, width=lw)
        text = f"{leaf['label'].replace('___', ' ').replace('_', ' ')} {leaf['confidence']:.0%}"
        tb = d.textbbox((0, 0), text, font=font)
        x, y = leaf["box"][0], max(0, leaf["box"][1] - (tb[3] - tb[1]) - 6)
        d.rectangle((x, y, x + tb[2] + 6, y + tb[3] + 4), fill=color)
        d.text((x + 3, y), text, fill="white", font=font)
    return img

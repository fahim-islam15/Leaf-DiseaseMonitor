"""Draft leaf boxes for 'my dataset' with OWLv2 (open-vocabulary detector), for checking by eye.
run from the repo folder:  env\\Scripts\\python.exe detect\\owl_boxes.py
writes detect/mydata_boxes.json and a contact sheet with numbered boxes."""
import json
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from transformers import Owlv2ForObjectDetection, Owlv2Processor

SRC = Path("my dataset")
PROMPTS = ["a photo of a leaf", "a green leaf", "a dry brown leaf", "a yellow damaged leaf"]
MIN_SCORE, MAX_BOXES = 0.25, 12

proc = Owlv2Processor.from_pretrained("google/owlv2-base-patch16-ensemble")
model = Owlv2ForObjectDetection.from_pretrained("google/owlv2-base-patch16-ensemble").to("cuda").eval()


def nms(boxes, scores, thr=0.5):
    keep = []
    for i in scores.argsort(descending=True).tolist():
        b = boxes[i]
        ok = True
        for j in keep:
            c = boxes[j]
            ix = max(0, min(b[2], c[2]) - max(b[0], c[0])) * max(0, min(b[3], c[3]) - max(b[1], c[1]))
            u = (b[2] - b[0]) * (b[3] - b[1]) + (c[2] - c[0]) * (c[3] - c[1]) - ix
            if ix / u > thr:
                ok = False
                break
        if ok:
            keep.append(i)
    return keep


out = {}
paths = sorted(p for p in SRC.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
for k, p in enumerate(paths):
    img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
    img.thumbnail((1280, 1280))
    inputs = proc(text=[PROMPTS], images=img, return_tensors="pt").to("cuda")
    with torch.no_grad():
        res = model(**inputs)
    side = max(img.size)  # OWLv2 pads to a square
    r = proc.image_processor.post_process_object_detection(
        res, threshold=MIN_SCORE, target_sizes=torch.tensor([[side, side]]))[0]
    boxes = r["boxes"].cpu().clamp(min=0).tolist()
    boxes = [[b[0], b[1], min(b[2], img.width), min(b[3], img.height)] for b in boxes]
    keep = nms(boxes, r["scores"].cpu())[:MAX_BOXES]
    out[p.name] = {"size": img.size, "boxes": [[round(v) for v in boxes[i]] for i in keep],
                   "scores": [round(float(r["scores"][i]), 3) for i in keep]}
    print(f"{k:2} {p.name[:34]:34} {len(keep):2} boxes  best {max(out[p.name]['scores'], default=0):.2f}")

Path("detect/mydata_boxes.json").write_text(json.dumps(out, indent=1))

# contact sheet: each photo with its boxes, photo number in red, box numbers in yellow
W = 300
names = list(out)
sheet = Image.new("RGB", (W * 6, W * ((len(names) + 5) // 6)), "white")
for k, name in enumerate(names):
    img = ImageOps.exif_transpose(Image.open(SRC / name)).convert("RGB")
    img.thumbnail((1280, 1280))
    d = ImageDraw.Draw(img)
    for j, b in enumerate(out[name]["boxes"]):
        d.rectangle(b, outline=(255, 230, 0), width=max(3, img.width // 200))
        d.text((b[0] + 6, b[1] + 4), str(j), fill=(255, 230, 0), font_size=max(18, img.width // 25))
    img.thumbnail((W, W))
    x, y = (k % 6) * W, (k // 6) * W
    sheet.paste(img, (x, y))
    ImageDraw.Draw(sheet).text((x + 4, y + 2), f"#{k}", fill="red", font_size=22)
sheet.save("detect/mydata_boxes_sheet.jpg", quality=85)
print("saved detect/mydata_boxes.json and detect/mydata_boxes_sheet.jpg")

"""Train the leaf colour model used by the pan-tilt tracker (laptop CPU engine and the ESP32 engine).

The model is a lookup table over the camera's colours (OpenCV HSV, 30 x 32 x 32 bins): leaf or not.
Training data:
  leaves      reference photos of the plant ("sarvo tacking/", phone photos): leaf pixels are marked
              automatically (clearly green in the phone photo), then the photo is made to look like the ESP32
              camera (duller colours, blue-green tint, flatter contrast) in several random ways
  not leaves  everything else in those photos (pot, ropes, floor, bags) plus ESP32 frames with no plant
              ("tracking_refs/esp_no_plant/": green shirt, jeans, the camera's green cast)
Writes server/leaf_lut.npy (laptop) and esp32cam/leaf_lut.h (ESP32, the same table as a bit set).

run from the repo folder:  env\\Scripts\\python.exe server\\train_leaf_colour.py  [--test]
  --test  train on reference photos 1-6 + one no-plant frame, report on the photos it did not see
"""
import glob
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageEnhance

ROOT = Path(__file__).resolve().parent.parent
REFS = sorted(glob.glob(str(ROOT / "sarvo tacking" / "*.jp*g")))
NEG = sorted(glob.glob(str(ROOT / "tracking_refs" / "esp_no_plant" / "*.jpg")))
HB, SB, VB = 30, 32, 32  # bins: hue 0-179 in steps of 6, saturation / value 0-255 in steps of 8
K3 = np.ones((3, 3), np.uint8)
rng = np.random.default_rng(0)


def leaf_label(img):
    """Leaf pixels in a phone photo: clearly green (hue 28-95, saturation >= 55) and not too dark."""
    m = cv2.inRange(cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2HSV), (28, 55, 35), (95, 255, 255))
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, K3) > 0


def esp_look(img):
    """A phone photo as the ESP32 camera might show it (random within what was measured on the real camera)."""
    img = ImageEnhance.Color(img).enhance(rng.uniform(0.55, 0.85))
    img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.75, 1.1))
    a = np.asarray(img, np.float32)
    a = a * [rng.uniform(0.8, 0.95), rng.uniform(0.95, 1.02), 1.0] + rng.uniform(0, 16, 3)  # blue-green tint
    a = 128 + (a - 128) * rng.uniform(0.75, 0.95)
    return np.clip(a, 0, 255).astype(np.uint8)


def bins(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(int)
    return (hsv[:, 0] * HB // 180) * SB * VB + (hsv[:, 1] * SB // 256) * VB + hsv[:, 2] * VB // 256


def train(refs, negs, looks=8):
    pos, neg = np.zeros(HB * SB * VB), np.zeros(HB * SB * VB)
    for f in refs:
        img = Image.open(f).convert("RGB").resize((240, 320))
        lab = leaf_label(img)
        edge = cv2.dilate(lab.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0  # leaf edges are mixed colours
        for _ in range(looks):
            b = bins(esp_look(img))
            pos += np.bincount(b[lab.ravel()], minlength=pos.size)
            neg += np.bincount(b[~edge.ravel()], minlength=neg.size)
    for f in negs:  # real ESP32 frames without a plant: weigh them up, they are what the camera really shows
        b = bins(np.asarray(Image.open(f).convert("RGB").resize((256, 192))))
        neg += 30 * np.bincount(b, minlength=neg.size)
    # smooth over neighbouring colours so the table also covers colours just next to the seen ones
    p = cv2.GaussianBlur(pos.reshape(HB, SB * VB), (3, 3), 0).reshape(-1)
    n = cv2.GaussianBlur(neg.reshape(HB, SB * VB), (3, 3), 0).reshape(-1)
    p, n = p / max(p.sum(), 1), n / max(n.sum(), 1)
    # leaf where leaf colours are 10x more common than everything else (chosen on unseen photos: found 73 % of
    # the leaf pixels with 26 % wrong, vs 71 % / 41 % for the old hand-made colour rule; empty room 1.8 % marked)
    return (p > 10 * n) & (p > 2e-6)


def mask(lut, rgb):
    return lut[bins(rgb)].reshape(rgb.shape[:2])


def evaluate(lut, refs, negs):
    for f in refs:
        img = Image.open(f).convert("RGB").resize((240, 320))
        lab = leaf_label(img).ravel()
        m = mask(lut, esp_look(img)).ravel()
        found = (m & lab).sum() / max(lab.sum(), 1)
        wrong = (m & ~lab).sum() / max(m.sum(), 1)
        print(f"  {Path(f).name[-12:]}: leaves found {found:.0%}, marked pixels that are not leaf {wrong:.0%}")
    for f in negs:
        m = mask(lut, np.asarray(Image.open(f).convert("RGB").resize((256, 192))))
        print(f"  {Path(f).name}: {m.mean():.1%} of the no-plant frame marked as leaf")


if __name__ == "__main__":
    if "--test" in sys.argv:
        lut = train(REFS[:6], NEG[:1])
        print("trained on reference photos 1-6 and", Path(NEG[0]).name, "| photos it did not see:")
        evaluate(lut, REFS[6:], NEG[1:])
        print("photos it was trained on:")
        evaluate(lut, REFS[:2], NEG[:1])
        sys.exit()
    lut = train(REFS, NEG)
    np.save(ROOT / "server" / "leaf_lut.npy", lut)
    bits = np.packbits(lut.astype(np.uint8), bitorder="little")
    rows = ",\n".join("  " + ", ".join(f"0x{b:02x}" for b in bits[i:i + 24]) for i in range(0, len(bits), 24))
    (ROOT / "esp32cam" / "leaf_lut.h").write_text(
        "// Leaf colour table made by server/train_leaf_colour.py (do not edit by hand).\n"
        f"// Index: (H*{HB}/180)*{SB * VB} + (S*{SB}/256)*{VB} + V*{VB}/256 with OpenCV-style HSV (H 0-179, S and V 0-255).\n"
        "#pragma once\n#include <stdint.h>\n"
        f"const int LUT_HB = {HB}, LUT_SB = {SB}, LUT_VB = {VB};\n"
        f"const uint8_t LEAF_LUT[{len(bits)}] = {{\n{rows}\n}};\n")
    print(f"leaf colours: {lut.sum()} of {lut.size} bins; wrote server/leaf_lut.npy and esp32cam/leaf_lut.h")

"""Small CNN for the pothos demo plant (tinyml/train_demo.py, 'small' trained on all 11 demo photos, int8):
no_leaf / healthy / sick / dry for the plant photo the pan-tilt tracker takes when it has centred the plant.

The PlantDoc detector doesn't know pothos (it finds no leaf on it), so the tracked photo uses this model.
Caveat from the held-out test: it recognises sick and dry pothos leaves, but it called all 4 unseen healthy
photos 'sick', so a 'sick' answer on a healthy-looking plant should be checked by eye.
"""
import json
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

HERE = Path(__file__).parent
CLASSES = ["no_leaf", "healthy", "sick", "dry"]
INFO = json.loads((HERE / "pothos_cnn.json").read_text())


class PothosCNN:
    def __init__(self, path=HERE / "pothos_cnn_int8.tflite"):
        self.it = Interpreter(model_path=str(path))
        self.it.allocate_tensors()
        self.i, self.o = self.it.get_input_details()[0], self.it.get_output_details()[0]
        (self.si, self.zi), (self.so, self.zo) = self.i["quantization"], self.o["quantization"]

    def _probs(self, im96):
        x = np.asarray(im96, np.float32)
        self.it.set_tensor(self.i["index"], np.clip(np.round(x / self.si + self.zi), -128, 127).astype(np.int8)[None])
        self.it.invoke()
        return (self.it.get_tensor(self.o["index"])[0].astype(np.float32) - self.zo) * self.so

    def __call__(self, img):
        """Average over 5 centred square crops (60-100 % of the short side), the same way the model was tested:
        each crop -> 112x112 -> centre 96x96. Returns (class, confidence, {class: probability})."""
        img = img.convert("RGB")
        w, h = img.size
        probs = []
        for s in (0.6, 0.7, 0.8, 0.9, 1.0):
            side = int(s * min(w, h))
            x0, y0 = (w - side) // 2, (h - side) // 2
            crop = img.crop((x0, y0, x0 + side, y0 + side)).resize((112, 112), Image.BILINEAR).crop((8, 8, 104, 104))
            probs.append(self._probs(crop))
        p = np.mean(probs, 0)
        k = int(p.argmax())
        return CLASSES[k], float(p[k]), {c: round(float(v), 3) for c, v in zip(CLASSES, p)}

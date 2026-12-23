"""Pan-tilt framing: point the camera so the whole plant sits in the middle of the picture, then hold still.

The plant area = green / yellow-green pixels (all leaves, also the ones the detector misses) joined with the
leaf boxes from the last live detection. Each step the camera turns part of the way towards the plant centre,
waits for the servos to stop and the picture to settle, then looks again.

  search  no plant in view: try a grid of pan/tilt positions
  track   plant found, not centred yet: small steps towards it
  locked  centred: no more moving, one detection of the plant area is saved to the history
          (it starts tracking again only if the plant drifts clearly off centre)
"""
import io
import json
import threading
import time
from pathlib import Path

import numpy as np
from PIL import Image

SETTINGS = Path(__file__).parent / "servo.json"
DEFAULTS = {
    "home": [90, 90],
    "pan_sign": 1, "tilt_sign": 1,  # flip in the dashboard if the camera turns the wrong way
    "hfov": 54.0, "vfov": 42.0,     # OV2640 / OV3660 standard lens, degrees across the picture
    "gain": 0.6,                    # turn this share of the measured error per step (less = calmer)
    "dead": 0.06,                   # centred when the plant centre is within 6 % of the middle
    "unlock": 0.15,                 # locked plant must drift this far before the camera moves again
    "settle_s": 0.6,                # wait after the servos stop (blur, auto exposure)
    "pan_range": [10, 170], "tilt_range": [30, 150],
}
SEARCH = [(90, 90), (60, 90), (120, 90), (30, 90), (150, 90), (60, 65), (90, 65), (120, 65), (60, 115), (90, 115), (120, 115)]
DEG_PER_S = 90.0  # same as SERVO_DEG_PER_S in esp32cam/servo.h


def load_settings():
    s = dict(DEFAULTS)
    if SETTINGS.exists():
        try:
            s |= json.loads(SETTINGS.read_text())
        except Exception:
            pass
    return s


def plant_box(img, leaves=()):
    """Box (x1, y1, x2, y2 as 0..1 of the picture) around the plant, and the share of the picture it covers."""
    small = img.convert("RGB").resize((160, 120))
    h, s, v = np.asarray(small.convert("HSV")).astype(int).transpose(2, 0, 1)
    mask = (h > 25) & (h < 110) & (s > 60) & (v > 40)  # PIL hue 0..255: yellow-green .. green .. teal
    boxes = []
    if mask.mean() > 0.015:
        ys, xs = np.nonzero(mask)
        x1, x2 = np.percentile(xs, [3, 97]) / 160  # percentiles: ignore a few stray green pixels
        y1, y2 = np.percentile(ys, [3, 97]) / 120
        boxes.append((x1, y1, x2, y2))
    boxes += list(leaves)
    if not boxes:
        return None, 0.0
    b = np.array(boxes)
    box = (float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max()))
    return box, float(mask.mean())


class Framer:
    def __init__(self, live, send, detect):
        """live: the server's shared state; send(pan, tilt): move the servos; detect(img, note): save a detection."""
        self.live, self.send, self.detect = live, send, detect
        self.cfg = load_settings()
        self.state, self.pan, self.tilt = "off", *self.cfg["home"]
        self.box, self.green, self.hint, self.err = None, 0.0, "", (0.0, 0.0)
        self.ready_at, self.search_i, self.stable, self.drift, self.lost = 0.0, 0, 0, 0, 0
        self.last_detect = None
        self.lock = threading.Lock()

    # ---- commands from the dashboard ----
    def save(self):
        SETTINGS.write_text(json.dumps({k: self.cfg[k] for k in ("home", "pan_sign", "tilt_sign", "hfov", "vfov", "gain")}, indent=1))

    def move(self, pan, tilt):
        lo, hi = self.cfg["pan_range"], self.cfg["tilt_range"]
        pan, tilt = min(max(pan, lo[0]), lo[1]), min(max(tilt, hi[0]), hi[1])
        dist = max(abs(pan - self.pan), abs(tilt - self.tilt))
        self.pan, self.tilt = round(pan, 1), round(tilt, 1)
        try:
            self.send(self.pan, self.tilt)
        except Exception as e:
            self.hint = f"board did not take the servo command: {str(e)[:50]}"
        self.ready_at = time.time() + dist / DEG_PER_S + self.cfg["settle_s"]

    def nudge(self, right, up, step=5):
        """Manual arrows: 'right' and 'up' are what the user sees in the picture."""
        with self.lock:
            self.state = "off"
            self.move(self.pan + right * step * self.cfg["pan_sign"], self.tilt - up * step * self.cfg["tilt_sign"])

    def home(self):
        with self.lock:
            self.state = "off"
            self.move(*self.cfg["home"])

    def set_home(self):
        self.cfg["home"] = [self.pan, self.tilt]
        self.save()

    def invert(self, axis):
        self.cfg[f"{axis}_sign"] *= -1
        self.save()

    def start(self, on):
        with self.lock:
            self.state = "search" if on else "off"
            self.search_i, self.stable, self.drift, self.lost = 0, 0, 0, 0
            if on:  # make sure the board is where we think it is (it starts at 90/90 after a reboot)
                self.move(self.pan, self.tilt)

    def status(self):
        return {"state": self.state, "pan": self.pan, "tilt": self.tilt, "box": self.box, "green": round(self.green, 3),
                "err": [round(e, 3) for e in self.err], "hint": self.hint, "pan_sign": self.cfg["pan_sign"],
                "tilt_sign": self.cfg["tilt_sign"], "home": self.cfg["home"], "last_detect": self.last_detect}

    # ---- the control loop ----
    def leaf_boxes(self, frame_t):
        """Leaf boxes from the live detector, if it looked at a frame taken after the camera stopped."""
        r = self.live.get("result")
        if not r or r.get("engine") == "tiny" or self.live.get("result_t", 0) < frame_t - 1.5 or self.live.get("result_t", 0) < self.ready_at:
            return []
        return [(l["box"][0] / r["w"], l["box"][1] / r["h"], l["box"][2] / r["w"], l["box"][3] / r["h"]) for l in r["leaf_cards"]]

    def step(self):
        frame, t = self.live.get("frame"), self.live.get("t", 0)
        if self.state == "off" or not frame or t < self.ready_at or time.time() - t > 3:
            return  # off, camera offline, or still moving / settling: the picture is not trustworthy yet
        img = Image.open(io.BytesIO(frame)).convert("RGB")
        self.box, self.green = plant_box(img, self.leaf_boxes(t))
        c = self.cfg
        if self.box is None:
            self.err, self.hint = (0.0, 0.0), "No plant in view: searching"
            self.lost += 1
            if self.state != "search" and self.lost < 4:
                self.ready_at = time.time() + 0.3  # might be one bad frame: look again before searching
                return
            self.state = "search"
            self.move(*SEARCH[self.search_i % len(SEARCH)])
            self.search_i += 1
            return
        self.lost = 0
        x1, y1, x2, y2 = self.box
        ex, ey = (x1 + x2) / 2 - 0.5, (y1 + y2) / 2 - 0.5  # + = plant is right of / below the middle
        self.err = (ex, ey)
        wide, tall = x2 - x1, y2 - y1
        self.hint = ("Plant fills the whole view: move the camera back to see all of it" if wide > 0.97 and tall > 0.97 else
                     "Plant is small in the picture: move the camera closer" if wide * tall < 0.08 else "")
        # a plant wider than the view can't be centred on that axis: hold it there
        if wide > 0.95:
            ex = 0.0
        if tall > 0.95:
            ey = 0.0
        if self.state == "locked":
            self.drift = self.drift + 1 if max(abs(ex), abs(ey)) > c["unlock"] else 0
            if self.drift < 3:
                return
            self.state, self.stable = "track", 0
        self.state = "track" if self.state != "locked" else self.state
        if max(abs(ex), abs(ey)) <= c["dead"]:
            self.stable += 1
            self.ready_at = time.time() + 0.3
            if self.stable >= 2:  # centred on two frames in a row
                self.state, self.drift = "locked", 0
                self.run_detection(img)
            return
        self.stable = 0
        self.move(self.pan + c["pan_sign"] * ex * c["hfov"] * c["gain"],
                  self.tilt + c["tilt_sign"] * ey * c["vfov"] * c["gain"])

    def run_detection(self, img):
        """The plant is centred and still: detect on the plant area (with a margin) for the best leaf detail."""
        x1, y1, x2, y2 = self.box
        m = 0.08
        crop = (max(0, x1 - m) * img.width, max(0, y1 - m) * img.height, min(1, x2 + m) * img.width, min(1, y2 + m) * img.height)
        part = img.crop(tuple(int(v) for v in crop)) if (x2 - x1) * (y2 - y1) < 0.6 else img
        try:
            self.last_detect = self.detect(part, f"pan-tilt {self.pan:.0f}/{self.tilt:.0f}")
        except Exception as e:
            self.hint = f"detection failed: {str(e)[:60]}"

    def run(self):
        while True:
            try:
                with self.lock:
                    self.step()
            except Exception as e:
                self.hint = f"framing error: {str(e)[:60]}"
            time.sleep(0.15)

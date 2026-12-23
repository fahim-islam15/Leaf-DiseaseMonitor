"""Pan-tilt plant tracking: keep the whole plant in the middle of the picture, and follow it when it moves.

Two tracking engines (chosen on the dashboard):
  cpu  laptop CPU: fast colour blob (OpenCV): the largest green / yellow-green area plus the pieces next to it.
       A few milliseconds per frame, so the fastest reaction.
  esp  ESP32 on its own: the board finds the plant colour in its own frames and moves the servos itself
       (esp32cam/track.h). Works without the laptop; the server only switches it on and shows what it does.

The plant is found with a leaf colour table trained on reference photos (train_leaf_colour.py); the tracker aims
at the centre of the leaf pixels. The cycle: search (no plant) -> track (turning towards the leaves) -> locked: the
crosshair (picture centre) is on the middle of the leaves, the servos stop and disease detection takes over (it is
paused while the camera turns); the tracker only watches whether the plant moved away from where it was when it
locked, and if so tracks it again, locks again and detects again. It also learns the servo directions: if a move takes the leaves further from the
crosshair twice in a row, that servo's direction is flipped and saved. One leaf disease result per centring goes to
the history; Live detect, switched on together with tracking, keeps showing the leaf disease result live.
"""
import io
import json
import threading
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

SETTINGS = Path(__file__).parent / "servo.json"
ENGINES = ("cpu", "esp")
DEFAULTS = {
    "home": [75, 60],               # the perfect angle (chosen on the real mount)
    "pan_sign": 1, "tilt_sign": 1,  # flip in the dashboard if the camera turns the wrong way
    "engine": "cpu",
    "hfov": 54.0, "vfov": 42.0,     # OV2640 / OV3660 standard lens, degrees across the picture
    "gain": 0.45,                   # turn this share of the measured error per step (less = calmer, no overshoot)
    "dead": 0.04,                   # centred when the plant centre is within 4 % of the middle
    "hold": 0.08,                   # a centred plant must move this far before the camera follows again
    "min_step": 0.6,                # degrees: smaller corrections are skipped (servo dead band, avoids buzzing)
    "settle_s": 0.12,               # wait after the servos stop before trusting a frame (motion blur)
    "pan_range": [20, 160], "tilt_range": [0, 180],  # same as PAN_/TILT_MIN/MAX in esp32cam/servo.h
}
SAVED = ("home", "pan_sign", "tilt_sign", "engine")
# search around the perfect angle (pan 75, tilt 60) first, then further out (same as esp32cam/track.h)
SEARCH = [(75, 60), (45, 60), (105, 60), (75, 35), (45, 35), (105, 35), (75, 85), (45, 85), (105, 85), (135, 60), (25, 60), (135, 85)]
DEG_PER_S = 150.0  # same as SERVO_DEG_PER_S in esp32cam/servo.h
K3, K5 = np.ones((3, 3), np.uint8), np.ones((5, 5), np.uint8)


def load_settings():
    s = dict(DEFAULTS)
    if SETTINGS.exists():
        try:
            s |= {k: v for k, v in json.loads(SETTINGS.read_text()).items() if k in SAVED}
        except Exception:
            pass
    if s["engine"] not in ENGINES:
        s["engine"] = "cpu"
    return s


# Leaf colour table trained on the reference photos of the plant (server/train_leaf_colour.py): leaf or not for
# every colour (OpenCV HSV in 30 x 32 x 32 bins). On photos it had not seen, aiming at the leaf centre with it
# lands a median 5.5 % of the picture from the true middle of the leaves (old hand-made colour rule: 12.8 %).
LEAF_LUT = np.load(Path(__file__).parent / "leaf_lut.npy")


def leaf_mask(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3).astype(np.int32)
    idx = (hsv[:, 0] * 30 // 180) * 1024 + (hsv[:, 1] // 8) * 32 + hsv[:, 2] // 8
    return (LEAF_LUT[idx].reshape(rgb.shape[:2]) * 255).astype(np.uint8)


def find_plant(img):
    """CPU engine: the plant = the largest leaf-coloured blob plus the big blobs next to it.
    Returns (box, aim) as 0..1 of the picture, aim = centre of the leaf pixels (where the crosshair should be),
    or None when there is no plant."""
    small = np.asarray(img.convert("RGB").resize((160, 120), Image.BILINEAR))
    mask = cv2.morphologyEx(cv2.morphologyEx(leaf_mask(small), cv2.MORPH_OPEN, K3), cv2.MORPH_CLOSE, K5)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    main = 1 + int(stats[1:, cv2.CC_STAT_AREA].argmax())
    if stats[main, cv2.CC_STAT_AREA] < 0.008 * 160 * 120:
        return None  # only specks: no plant
    x1, y1 = stats[main, 0], stats[main, 1]
    x2, y2 = x1 + stats[main, 2], y1 + stats[main, 3]
    keep = [main]
    for i in range(1, n):  # leaves of the same plant that are not touching: big enough and close to the main blob
        b = stats[i]
        if i == main or b[cv2.CC_STAT_AREA] < 0.15 * stats[main, cv2.CC_STAT_AREA]:
            continue
        gap = max(x1 - (b[0] + b[2]), b[0] - x2, y1 - (b[1] + b[3]), b[1] - y2)
        if gap < 20:
            keep.append(i)
            x1, y1, x2, y2 = min(x1, b[0]), min(y1, b[1]), max(x2, b[0] + b[2]), max(y2, b[1] + b[3])
    ys, xs = np.nonzero(np.isin(labels, keep))
    box = (float(x1) / 160, float(y1) / 120, float(x2) / 160, float(y2) / 120)
    return box, (float(xs.mean()) / 160, float(ys.mean()) / 120)


def colour_blob(img):
    """Box (0..1) around the plant, or None (used by live detect to find the plant for the pothos model)."""
    r = find_plant(img)
    return r[0] if r else None


class Framer:
    def __init__(self, live, send, detect, esp_track):
        """live: the server's shared state; send(pan, tilt): move the servos; detect(img, note): save a detection;
        esp_track(on, pan_sign, tilt_sign): switch tracking on the ESP32 itself on/off."""
        self.live, self.send, self.detect, self.esp_track = live, send, detect, esp_track
        self.cfg = load_settings()
        self.state, self.pan, self.tilt = "off", *self.cfg["home"]
        self.box, self.aim, self.hint, self.err, self.used = None, None, "", (0.0, 0.0), ""
        self.ready_at, self.search_i, self.stable, self.drift, self.lost = 0.0, 0, 0, 0, 0
        self.last_detect, self.detect_t, self.last_frame = None, 0.0, 0.0
        self.ms, self.hz, self.last_step = 0.0, 0.0, 0.0
        self.last_move, self.wrong = None, {}  # direction check after each move (learn_direction)
        self.flips, self.stuck = {}, set()  # an axis whose servo does not move the picture is left out
        self.anchor = (0.5, 0.5)  # where the leaves were when the camera locked on them
        self.lock = threading.Lock()

    # ---- commands from the dashboard ----
    def save(self):
        SETTINGS.write_text(json.dumps({k: self.cfg[k] for k in SAVED}, indent=1))

    def move(self, pan, tilt):
        (plo, phi), (tlo, thi) = self.cfg["pan_range"], self.cfg["tilt_range"]
        pan, tilt = min(max(pan, plo), phi), min(max(tilt, tlo), thi)
        dist = max(abs(pan - self.pan), abs(tilt - self.tilt))
        self.pan, self.tilt = round(pan, 1), round(tilt, 1)
        try:
            self.send(self.pan, self.tilt)
        except Exception as e:
            self.hint = f"board did not take the servo command: {str(e)[:50]}"
        self.ready_at = time.time() + dist / DEG_PER_S + self.cfg["settle_s"]

    def _stop_esp(self):
        if self.cfg["engine"] == "esp" and self.state != "off":
            try:
                self.esp_track(False, 1, 1)
            except Exception as e:
                self.hint = f"board did not answer: {str(e)[:50]}"

    def nudge(self, right, up, step=5):
        """Manual arrows: 'right' and 'up' are what the user sees in the picture."""
        with self.lock:
            self._stop_esp()
            self.state = "off"
            self.move(self.pan + right * step * self.cfg["pan_sign"], self.tilt - up * step * self.cfg["tilt_sign"])

    def home(self):
        with self.lock:
            self._stop_esp()
            self.state = "off"
            self.move(*self.cfg["home"])

    def set_home(self):
        self.cfg["home"] = [self.pan, self.tilt]
        self.save()

    def invert(self, axis):
        with self.lock:
            self.cfg[f"{axis}_sign"] *= -1
            self.save()
            if self.cfg["engine"] == "esp" and self.state != "off":  # tell the board the new direction
                self.esp_track(True, self.cfg["pan_sign"], self.cfg["tilt_sign"])

    def _still_frame(self, timeout=4.0):
        """Grey 256x192 copy of the first frame taken after the servos stopped and the picture settled."""
        end = time.time() + timeout
        while time.time() < end:
            if self.live.get("frame") and self.live.get("t", 0) > self.ready_at + 0.8:  # USB/WiFi frames lag a little
                img = Image.open(io.BytesIO(self.live["frame"])).convert("L").resize((320, 240))
                return np.asarray(img)
            time.sleep(0.03)
        raise RuntimeError("no camera picture")

    @staticmethod
    def picture_shift(a, b):
        """How far the scene moved from picture a to b, as (dx, dy) shares of the picture, from matched detail
        points (ORB). Fixed things such as dark lens corners have no matching points, so they don't fool it."""
        orb = cv2.ORB_create(800)
        ka, da = orb.detectAndCompute(a, None)
        kb, db = orb.detectAndCompute(b, None)
        if da is None or db is None or len(ka) < 15 or len(kb) < 15:
            raise RuntimeError("not enough detail in the picture: point the camera at something with texture")
        m = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
        if len(m) < 12:
            raise RuntimeError("the two pictures don't match: keep the scene still while calibrating")
        d = np.array([np.subtract(kb[x.trainIdx].pt, ka[x.queryIdx].pt) for x in m])
        dx, dy = np.median(d, 0)
        agree = np.mean(np.hypot(d[:, 0] - dx, d[:, 1] - dy) < 12)  # share of points that moved together
        return dx / a.shape[1], dy / a.shape[0], agree, len(m)

    def calibrate(self):
        """Find which way each servo turns the picture: from a known position, move pan, then tilt, by a few degrees
        and measure how the picture moved. Sets pan_sign / tilt_sign so 'right' and 'down' are right."""
        with self.lock:
            self._stop_esp()
            self.state, self.hint = "calibrating", "Calibrating: turning a little left/right and up/down…"
            # a known start in the middle of both ranges, so the board and the server agree where the servos are
            (plo, phi), (tlo, thi) = self.cfg["pan_range"], self.cfg["tilt_range"]
            start = ((plo + phi) / 2, min(max(self.tilt, tlo + 20), thi - 20))
            self.move(*start)
            self.ready_at += 0.5
        signs, seen = {}, []
        try:
            for axis in ("pan", "tilt"):
                d = 12.0
                a = self._still_frame()
                with self.lock:
                    self.move(start[0] + d, start[1]) if axis == "pan" else self.move(start[0], start[1] + d)
                b = self._still_frame()
                dx, dy, agree, n = self.picture_shift(a, b)
                shift = dx if axis == "pan" else dy  # + = picture moved right / down
                seen.append(f"{axis} +{d:.0f}° -> picture {shift * 100:+.0f}% ({n} points, {agree:.0%} agree)")
                with self.lock:
                    self.move(*start)
                if abs(shift) < 0.03 or agree < 0.3:
                    raise RuntimeError(f"the picture did not move clearly when the {axis} servo turned +{d:.0f}° "
                                       f"(moved {shift * 100:+.1f}%, {agree:.0%} of {n} points agree): is that servo turning the camera?")
                # picture moved left (shift < 0) = camera looked right; we want + degrees * sign = look right/down
                signs[axis] = 1 if shift < 0 else -1
            with self.lock:
                self.cfg["pan_sign"], self.cfg["tilt_sign"] = signs["pan"], signs["tilt"]
                self.save()
                self.state = "off"
                self.hint = (f"Calibrated: pan {'normal' if signs['pan'] > 0 else 'inverted'}, "
                             f"tilt {'normal' if signs['tilt'] > 0 else 'inverted'} ({'; '.join(seen)})")
        except Exception as e:
            with self.lock:
                self.move(*start)
                self.state, self.hint = "off", f"Calibration failed: {str(e)[:160]}"

    def set_engine(self, engine):
        if engine not in ENGINES:
            raise ValueError(engine)
        on = self.state != "off"
        self.start(False)
        self.cfg["engine"] = engine
        self.save()
        if on:
            self.start(True)

    def start(self, on):
        with self.lock:
            if not on:
                self._stop_esp()
            self.state = "search" if on else "off"
            self.search_i, self.stable, self.drift, self.lost, self.detect_t = 0, 0, 0, 0, 0.0
            self.last_move, self.wrong, self.flips, self.stuck = None, {}, {}, set()
            self.hint, self.box = "", None
            if not on:
                return
            if self.cfg["engine"] == "esp":
                self.live.get("board", {}).pop("tstate", None)  # forget an old "centred" from a previous run
                try:
                    self.esp_track(True, self.cfg["pan_sign"], self.cfg["tilt_sign"])
                except Exception as e:
                    self.hint = f"board did not answer: {str(e)[:50]}"
            else:  # make sure the board is where we think it is (it starts at 90/90 after a reboot)
                self.move(self.pan, self.tilt)

    def status(self):
        return {"state": self.state, "engine": self.cfg["engine"], "pan": self.pan, "tilt": self.tilt, "box": self.box, "aim": self.aim,
                "err": [round(e, 3) for e in self.err], "hint": self.hint, "used": self.used,
                "ms": round(self.ms, 1), "hz": round(self.hz, 1), "pan_sign": self.cfg["pan_sign"],
                "tilt_sign": self.cfg["tilt_sign"], "home": self.cfg["home"], "last_detect": self.last_detect}

    # ---- finding the plant ----
    def locate(self, img):
        t = time.perf_counter()
        self.used = "trained leaf colours"
        r = find_plant(img)
        ms = (time.perf_counter() - t) * 1000
        self.ms = 0.7 * self.ms + 0.3 * ms if self.ms else ms
        self.box, self.aim = r if r else (None, None)
        return self.box

    # ---- the control loop ----
    def step(self):
        if self.state in ("off", "calibrating"):
            return
        if self.cfg["engine"] == "esp":
            return self.step_esp()
        frame, t = self.live.get("frame"), self.live.get("t", 0)
        if not frame or t <= self.last_frame or t < self.ready_at or time.time() - t > 3:
            return  # no new frame yet, camera offline, or still moving / settling: the picture is not trustworthy
        if self.live.get("board", {}).get("servo_ok") in (0, False):  # the board says the servo driver isn't there
            self.hint = "Servo board (PCA9685) not found: check SDA 41, SCL 42, VCC 3.3 V and GND"
            self.ready_at = time.time() + 1
            return
        self.last_frame = t
        now = time.time()
        if self.last_step:
            self.hz = 0.8 * self.hz + 0.2 / max(now - self.last_step, 1e-3)
        self.last_step = now
        img = Image.open(io.BytesIO(frame)).convert("RGB")
        self.locate(img)
        c = self.cfg
        if self.box is None:
            self.err, self.hint = (0.0, 0.0), "No plant in view: searching"
            self.lost += 1
            if self.state != "search" and self.lost < 6:
                return  # might be a few bad frames: look again before searching
            self.state, self.detect_t = "search", 0.0  # a plant found again gets a fresh detection
            self.last_move = None  # a search jump says nothing about the turning direction
            self.move(*SEARCH[self.search_i % len(SEARCH)])
            self.ready_at += 0.3  # let auto exposure catch up after a big search move
            self.search_i += 1
            return
        self.lost = 0
        x1, y1, x2, y2 = self.box
        # aim at the centre of the leaves (not the box: long trailing leaves stretch the box)
        ex, ey = self.aim[0] - 0.5, self.aim[1] - 0.5  # + = leaves are right of / below the crosshair
        self.err = (ex, ey)
        self.learn_direction(ex, ey)
        if self.stuck:
            self.hint = (f"The {' and '.join(sorted(self.stuck))} servo is not turning the camera: check it. "
                         f"Tracking with the other servo only.")
        elif not self.hint.startswith("Fixed"):
            self.hint = "Plant is small in the picture: move the camera closer" if (x2 - x1) * (y2 - y1) < 0.04 else ""
        if "pan" in self.stuck:
            ex = 0.0  # this servo does not turn the camera: centre with the other one only
        if "tilt" in self.stuck:
            ey = 0.0
        off = max(abs(ex), abs(ey))
        if self.state == "locked":
            # LOCKED: servos still, disease detection has priority. Only watch whether the plant has moved away
            # from where it was when the camera locked on it; two frames in a row further than 'hold' = it moved
            # (so noise or leaves swaying don't make the camera twitch) -> track it again
            moved = max(abs(self.aim[0] - self.anchor[0]), abs(self.aim[1] - self.anchor[1]))
            self.drift = self.drift + 1 if moved > c["hold"] else 0
            if self.drift < 2:
                return
            self.hint = "The plant moved: tracking it again"
        elif off <= c["dead"]:
            self.stable += 1
            if self.stable >= 2:  # crosshair on the middle of the leaves on two frames in a row: lock
                self.lock_on(img)
            return
        self.state, self.stable, self.drift = "track", 0, 0
        dp = c["pan_sign"] * ex * c["hfov"] * c["gain"]
        dt = c["tilt_sign"] * ey * c["vfov"] * c["gain"]
        dp = dp if abs(dp) >= c["min_step"] else 0.0  # too small for a hobby servo: it would only buzz
        dt = dt if abs(dt) >= c["min_step"] else 0.0
        (plo, phi), (tlo, thi) = c["pan_range"], c["tilt_range"]
        new_pan, new_tilt = min(max(self.pan + dp, plo), phi), min(max(self.tilt + dt, tlo), thi)
        if abs(new_pan - self.pan) < 0.3 and abs(new_tilt - self.tilt) < 0.3:
            # can't get closer (servo range end, or the rest is below one step): hold here and keep watching
            if abs(new_pan - (self.pan + dp)) > 0.3 or abs(new_tilt - (self.tilt + dt)) > 0.3:
                self.hint = f"Plant is at the edge of the servo range (pan {plo}-{phi}°, tilt {tlo}-{thi}°)"
            self.lock_on(img)
            return
        # remember what this move should do, to check it on the next picture (learn_direction)
        self.last_move = {"pan": (ex, new_pan - self.pan), "tilt": (ey, new_tilt - self.tilt)}
        self.move(new_pan, new_tilt)

    def learn_direction(self, ex, ey):
        """After a move, the leaves should have come closer to the crosshair by about as much as the camera turned
        (a 10 deg turn is ~19 % of the picture across). If on two moves in a row they did not (they stayed put or
        went further away), that servo turns the other way round on this mount: flip its direction and remember it."""
        moved, self.last_move = getattr(self, "last_move", None), None
        if not moved:
            return
        for axis, now in (("pan", ex), ("tilt", ey)):
            before, turned = moved[axis]
            if abs(turned) < 2 or abs(before) < 0.06:
                continue  # this axis hardly moved, or the plant was nearly centred already
            expected = abs(turned) / self.cfg["hfov" if axis == "pan" else "vfov"]  # share of the picture
            improved = abs(before) - abs(now)
            if improved >= 0.3 * expected:
                self.wrong[axis] = 0  # it came closer: the direction is right
                self.flips[axis] = 0
            else:
                self.wrong[axis] = self.wrong.get(axis, 0) + 1  # no closer (or further away) after a real turn
            if self.wrong[axis] >= 2:
                self.wrong[axis] = 0
                self.flips[axis] = self.flips.get(axis, 0) + 1
                if self.flips[axis] > 2:
                    # flipped both ways and neither brought the plant closer: the servo is not turning the camera
                    self.stuck.add(axis)
                    self.hint = (f"The {axis} servo is not turning the camera (the picture did not move either way): "
                                 f"check it. Tracking with the other servo only.")
                    continue
                self.cfg[f"{axis}_sign"] *= -1
                self.save()
                self.hint = f"Fixed the {axis} direction: the camera was turning away from the plant (saved)"

    def done(self, img, why):
        """Tracking finished: switch it off (the camera stays put), save one leaf disease result to the history.
        Live detect stays on, so the leaf disease result keeps updating on the dashboard."""
        if self.cfg["engine"] == "esp":
            try:
                self.esp_track(False, 1, 1)
            except Exception:
                pass
        self.state = "off"
        self.detect_t = 0.0
        self.snapshot(img)
        self.hint = f"{why}: tracking off" + (f" (saved as photo #{self.last_detect})" if self.last_detect else "")

    def lock_on(self, img):
        """Crosshair on the leaves (or as close as the servos reach): stop the servos, remember where the plant is
        (to notice when it moves), and let disease detection run: one result goes to the photo history now, and
        live detect (paused while the camera turned) keeps updating the dashboard."""
        self.state, self.drift, self.anchor = "locked", 0, tuple(self.aim)
        self.snapshot(img)

    def snapshot(self, img):
        """Keep one leaf disease result of the locked plant in the photo history (at most every 3 s)."""
        if time.time() - self.detect_t >= 3:
            self.detect_t = time.time()
            self.run_detection(img)

    def step_esp(self):
        """ESP32 engine: the board tracks by itself; mirror what it reports (over WiFi :82/tiny or USB 'TRK' lines)."""
        b = self.live.get("board", {})
        if b.get("servo_ok") in (0, False):
            self.hint = "Servo board (PCA9685) not found: check SDA 41, SCL 42, VCC 3.3 V and GND"
            return
        if "tstate" not in b:
            self.hint = "Waiting for the ESP32 to report its tracking…"
            return
        self.pan, self.tilt = b.get("pan", self.pan), b.get("tilt", self.tilt)
        self.ms, self.hz, self.used = b.get("tms", 0), b.get("thz", 0), "colour (on the ESP32)"
        if b["tstate"] == 0:
            self.state, self.box, self.err, self.hint = "search", None, (0.0, 0.0), "ESP32: no plant colour in view"
            return
        self.box = b.get("tbox")
        if self.box:
            self.err = ((self.box[0] + self.box[2]) / 2 - 0.5, (self.box[1] + self.box[3]) / 2 - 0.5)
        self.aim = b.get("taim")
        if self.aim:
            self.err = (self.aim[0] - 0.5, self.aim[1] - 0.5)
        self.state = "locked" if b["tstate"] == 2 else "track"  # 2 = crosshair on the leaves, holding still
        self.hint = ""
        if b.get("tflip") and (b.get("tps"), b.get("tts")) != (self.cfg["pan_sign"], self.cfg["tilt_sign"]):
            # the ESP32 found that a servo turned away from the plant: remember its directions here too
            self.cfg["pan_sign"], self.cfg["tilt_sign"] = b["tps"], b["tts"]
            self.save()
            self.hint = "ESP32 fixed a servo direction: the camera was turning away from the plant (saved)"
        if self.state == "locked" and self.live.get("frame") and time.time() - self.live.get("t", 0) < 3:
            self.snapshot(Image.open(io.BytesIO(self.live["frame"])).convert("RGB"))

    def run_detection(self, img):
        """The plant is centred and the camera still: detect on the plant area (with a margin) for the best detail."""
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
                self.hint = f"tracking error: {str(e)[:60]}"
            time.sleep(0.02)

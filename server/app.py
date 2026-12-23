import io
import json
import os
import threading
import time
import urllib.parse
import urllib.request
from collections import deque
from html import escape
from itertools import count
from pathlib import Path

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse, Response, StreamingResponse
from PIL import Image

from framer import Framer
from predictor import LeafAnalyzer, draw

HERE = Path(__file__).parent
CONFIG_FILE = HERE / "config.json"
API_KEY = os.environ.get("API_KEY", "")
FRAME_SIZES = ["QVGA", "VGA", "SVGA", "XGA", "SXGA", "UXGA"]
DEFAULT_CONFIG = {"interval_s": 60, "threshold": 0.6, "flash": False, "frame_size": "VGA"}

analyzer = LeafAnalyzer()

history = deque(maxlen=50)
cameras = {}  # device id -> LAN IP, for the live video stream
ids = count(1)
gpu_lock = threading.Lock()
live = {"frame": None, "t": 0, "fps": 0.0, "ip": None, "err": "", "auto": False, "result": None,
        "mode": "gpu", "tiny": None, "led": None, "source": "auto", "usb_cmd": None, "board": {},
        "result_t": 0, "servo_cmd": None}


def wifi_ip():
    return os.environ.get("CAM_IP") or next(iter(cameras.values()), None)


def use_wifi():
    """Which link feeds the video: 'usb', 'wifi', or 'auto' (WiFi when the board has reported its IP)."""
    return live["source"] == "wifi" or (live["source"] == "auto" and wifi_ip() is not None)
TINY_JSON = HERE.parent / "tinyml" / "leaf_tiny.json"
TINY_INFO = json.loads(TINY_JSON.read_text()) if TINY_JSON.exists() else {}
DET_PT = HERE / "detector.pt"
ENGINES = {
    "gpu": {"name": "Laptop GPU", "model": "YOLOv8s detector (PlantDoc)", "where": "RTX 4060 Laptop GPU (CUDA)",
            "params": "11.1 M", "size": f"{DET_PT.stat().st_size / 1e6:.1f} MB" if DET_PT.exists() else "22 MB",
            "precision": "float32", "input": "640 + 1024 px", "output": "box + plant + disease for every leaf (29 classes)",
            "accuracy": "mAP50 0.647 (PlantDoc val)", "power": "~40-80 W (laptop)", "needs": "laptop + cable/WiFi"},
    "tiny": {"name": "ESP32-S3 TinyML", "model": "MobileNetV2-0.35 classifier", "where": "ESP32-S3 chip, 240 MHz (TFLite Micro)",
             "params": f"{TINY_INFO.get('params', 0) / 1e3:.0f} K", "size": f"{TINY_INFO.get('tflite_bytes', 0) / 1e3:.0f} KB",
             "precision": "int8", "input": "96 x 96 px (centre of frame)", "output": "no leaf / healthy / diseased (whole frame)",
             "accuracy": f"{TINY_INFO.get('val_acc_int8', 0):.1%} (3 classes, val)", "power": "~0.5 W (board only)",
             "needs": "nothing: runs alone, RGB LED shows result"},
}
app = FastAPI()


def load_config():
    if CONFIG_FILE.exists():
        return {**DEFAULT_CONFIG, **json.loads(CONFIG_FILE.read_text())}
    return dict(DEFAULT_CONFIG)


def check_key(key):
    if API_KEY and key != API_KEY:
        raise HTTPException(401, "bad API key")


def nice(label):
    plant, _, cond = label.partition("___")
    return plant.replace("_", " ").replace(",", "").strip(), (cond or label).replace("_", " ").strip().capitalize()


def analyse(img, source):
    """Run the detector once and keep a record with the boxed photo, one crop per leaf and a plant summary."""
    t = time.perf_counter()
    with gpu_lock:
        result = analyzer(img, load_config()["threshold"])
    ms = (time.perf_counter() - t) * 1000
    rid, thr, leaves, crops = next(ids), load_config()["threshold"], [], []
    for n, l in enumerate(result["leaves"], 1):
        plant, cond = nice(l["label"])
        status = "uncertain" if l["confidence"] < thr else ("healthy" if "healthy" in l["label"] else "diseased")
        x1, y1, x2, y2 = [int(v) for v in l["box"]]
        pad = int(0.08 * max(x2 - x1, y2 - y1))
        c = img.crop((max(0, x1 - pad), max(0, y1 - pad), min(img.width, x2 + pad), min(img.height, y2 + pad)))
        c.thumbnail((320, 320))
        b = io.BytesIO(); c.save(b, "JPEG", quality=85); crops.append(b.getvalue())
        leaves.append({"n": n, "box": [x1, y1, x2, y2], "plant": plant, "condition": "Healthy" if status == "healthy" else cond,
                       "status": status, "confidence": round(l["confidence"], 3), "crop": f"/crop/{rid}/{n}"})
    sick = [l for l in leaves if l["status"] == "diseased"]
    ok = sum(l["status"] == "healthy" for l in leaves)
    diseases = {}
    for l in sick:
        diseases[l["condition"]] = diseases.get(l["condition"], 0) + 1
    plants = [l["plant"] for l in leaves]
    plant = max(set(plants), key=plants.count) if plants else ""
    if not leaves:
        verdict = "No leaf in view"
    elif sick:
        top = max(diseases, key=diseases.get)
        verdict = f"Sick: {top} on {diseases[top]} of {len(leaves)} leaves"
    elif ok:
        verdict = "Healthy plant"
    else:
        verdict = "Not sure, move closer"
    summary = {"plant": plant, "total": len(leaves), "healthy": ok, "diseased": len(sick),
               "uncertain": len(leaves) - ok - len(sick), "diseases": diseases, "verdict": verdict,
               "health_pct": round(100 * ok / (ok + len(sick))) if ok + len(sick) else None}
    boxed = io.BytesIO()
    draw(img, {"leaves": [{**l, "label": f"#{v['n']} " + l["label"]} for l, v in zip(result["leaves"], leaves)]}).save(boxed, "JPEG", quality=85)
    rec = {"id": rid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "device": source, "image": boxed.getvalue(),
           "crops": crops, "w": img.width, "h": img.height, "ms": round(ms, 1), "summary": summary,
           "leaf_cards": leaves, **result}
    return rec


TINY_NAMES = ["no_leaf", "healthy", "diseased"]


def tiny_record(img, tiny, source):
    """Record for the ESP32's own answer: one card for the centre square the chip looked at."""
    rid, thr = next(ids), load_config()["threshold"]
    cls, p = tiny["cls"], tiny["p"]
    side = min(img.size); x0, y0 = (img.width - side) // 2, (img.height - side) // 2
    conf = p[cls] if cls >= 0 else 0.0
    status = "uncertain" if conf < thr else {0: "none", 1: "healthy", 2: "diseased"}.get(cls, "uncertain")
    leaves, crops = [], []
    if cls > 0 or (cls == 0 and conf < thr):
        c = img.crop((x0, y0, x0 + side, y0 + side)); c.thumbnail((320, 320))
        b = io.BytesIO(); c.save(b, "JPEG", quality=85); crops.append(b.getvalue())
        leaves.append({"n": 1, "box": [x0, y0, x0 + side, y0 + side], "plant": "Leaf (centre of view)",
                       "condition": {1: "Healthy", 2: "Diseased"}.get(cls, "No leaf?"), "status": status,
                       "confidence": round(conf, 3), "crop": f"/crop/{rid}/1"})
    ok, sick = int(status == "healthy"), int(status == "diseased")
    verdict = {"healthy": "Healthy leaf", "diseased": "Sick leaf (disease spots)", "none": "No leaf in view"}.get(status, "Not sure, move closer")
    summary = {"plant": "", "total": len(leaves), "healthy": ok, "diseased": sick, "uncertain": len(leaves) - ok - sick,
               "diseases": {"Disease (TinyML can't name it)": 1} if sick else {}, "verdict": verdict,
               "health_pct": 100 * ok if ok + sick else None}
    from PIL import ImageDraw
    boxed = img.copy(); d = ImageDraw.Draw(boxed)
    d.rectangle((x0, y0, x0 + side, y0 + side), outline={"healthy": (40, 180, 70), "diseased": (230, 60, 40)}.get(status, (240, 180, 60)), width=4)
    b = io.BytesIO(); boxed.save(b, "JPEG", quality=85)
    return {"id": rid, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "device": source, "image": b.getvalue(), "crops": crops,
            "w": img.width, "h": img.height, "ms": tiny["ms_decode"] + tiny["ms_infer"], "summary": summary, "leaf_cards": leaves,
            "label": TINY_NAMES[cls] if cls >= 0 else "error", "confidence": conf, "top3": [], "leaves": [],
            "engine": "tiny", "tiny": tiny}


def analyse_frame(frame, tiny, source):
    """Analyse one camera frame with the current mode: gpu, tiny (ESP32 answer only) or both."""
    img = Image.open(io.BytesIO(frame)).convert("RGB")
    mode = live["mode"]
    if mode == "tiny" and tiny:
        return tiny_record(img, tiny, source)
    rec = analyse(img, source)
    rec["engine"] = "gpu"
    if mode == "both" and tiny:
        rec["engine"], rec["tiny"] = "both", tiny
        rec["tiny_full"] = tiny_record(img, tiny, source)
        rec["tiny_rec"] = public(rec["tiny_full"])
    s = rec["summary"]
    live["led"] = b"b" if not s["total"] else b"r" if s["diseased"] else b"g" if s["healthy"] else b"y"
    return rec


def all_records():
    for h in [live["result"], *history]:
        if h:
            yield h
            if h.get("tiny_full"):
                yield h["tiny_full"]


def public(rec):
    return {k: rec[k] for k in ("id", "time", "device", "w", "h", "ms", "summary", "label", "confidence")} | {
        "leaves": rec["leaf_cards"], "image": f"/image/{rec['id']}", "engine": rec.get("engine", "gpu"),
        "tiny": rec.get("tiny"), "tiny_rec": rec.get("tiny_rec")}


def put_frame(frame, src, tiny=None):
    now = time.time()
    live["fps"] = 0.8 * live["fps"] + 0.2 / max(now - live["t"], 1e-3) if live["t"] else 0
    if tiny is not None or src.startswith("USB"):  # over WiFi the TinyML answer arrives separately (board_link)
        live["tiny"] = tiny
    live["frame"], live["t"], live["ip"], live["err"] = frame, now, src, ""


def usb_relay(port):
    """No WiFi camera: ask the board for frames over the USB cable ('S' -> 'FRAME <len>' + JPEG)."""
    import serial
    s = serial.Serial()
    s.port, s.baudrate, s.timeout, s.rts, s.dtr = port, 115200, 2, False, False
    s.open()
    try:
        while not use_wifi():
            cmd, live["usb_cmd"] = live["usb_cmd"], None
            if cmd:
                s.write(cmd)  # e.g. new WiFi name/password for the board
            servo, live["servo_cmd"] = live["servo_cmd"], None
            if servo:
                s.write(servo)  # "P<pan> <tilt>\n": point the pan-tilt mount
            led, live["led"] = live["led"], None
            if led and live["mode"] == "gpu":
                s.write(led)  # GPU answer shown on the board's RGB LED too
            s.reset_input_buffer(); s.write(b"S" if live["mode"] == "gpu" else b"T")  # T = run TinyML on the chip first
            end, tiny = time.time() + 5, None
            while time.time() < end:
                line = s.readline()
                if line.startswith(b"TINY "):
                    v = line.split()
                    tiny = {"cls": int(v[1]), "p": [float(x) for x in v[2:5]], "ms_decode": int(v[5]), "ms_infer": int(v[6])}
                if line.startswith(b"FRAME "):
                    frame = s.read(int(line.split()[1]))
                    if frame[:2] == b"\xff\xd8" and frame[-2:] == b"\xff\xd9":
                        put_frame(frame, f"USB {port}", tiny)
                    break
    finally:
        s.close()


def relay():
    """Read the camera's MJPEG stream (one connection) so many browsers and the live detector can share it.
    With no WiFi camera, fall back to the USB cable (CAM_PORT, default COM4)."""
    while True:
        ip = wifi_ip() if use_wifi() else None
        if not use_wifi():
            port = os.environ.get("CAM_PORT", "COM4")
            try:
                usb_relay(port)
            except Exception as e:
                live["err"] = f"USB {port}: {str(e)[:60]}"
            time.sleep(2); continue
        if not ip:
            time.sleep(1); continue
        try:
            with urllib.request.urlopen(f"http://{ip}:81/stream", timeout=5) as r:
                while use_wifi() and wifi_ip() == ip:
                    line = r.readline()
                    if not line:
                        break
                    if line.lower().startswith(b"content-length:"):
                        n = int(line.split(b":")[1]); r.readline()
                        frame = r.read(n)
                        if frame[:2] == b"\xff\xd8":
                            put_frame(frame, ip)
        except Exception as e:
            live["err"] = str(e)[:80]
        time.sleep(2)


def board_link():
    """WiFi camera: read the chip's TinyML answer from :82/tiny, and send it the mode and LED colour."""
    sent_mode = None
    while True:
        ip = wifi_ip()
        if ip and use_wifi():
            try:
                led, live["led"] = live["led"], None
                if sent_mode != live["mode"] or led:
                    q = f"mode={live['mode']}" + (f"&led={led.decode()}" if led else "")
                    urllib.request.urlopen(f"http://{ip}:82/set?{q}", timeout=2).read()
                    sent_mode = live["mode"]
                t = json.loads(urllib.request.urlopen(f"http://{ip}:82/tiny", timeout=2).read())
                live["board"] = {k: t.get(k) for k in ("ssid", "arena", "internal", "free_int", "pan", "tilt")}
                if live["mode"] != "gpu":
                    live["tiny"] = t if t["cls"] >= 0 and t["age_ms"] < 5000 else None
            except Exception as e:
                live["err"] = f"board :82 {str(e)[:50]}"
        time.sleep(0.3)


def auto_detect():
    last = 0
    while True:
        if live["auto"] and live["frame"] and live["t"] != last and time.time() - live["t"] < 3:
            last = live["t"]
            try:
                live["result"] = analyse_frame(live["frame"], live["tiny"], "live")
                live["result_t"] = last  # time of the frame it looked at (the framer only trusts boxes from a still camera)
            except Exception as e:
                live["err"] = str(e)[:80]
        time.sleep(float(os.environ.get("AUTO_S", "0.5")))


def send_servo(pan, tilt):
    """Point the pan-tilt mount over the link that carries the video."""
    ip = wifi_ip()
    if use_wifi() and ip:
        urllib.request.urlopen(f"http://{ip}:82/servo?pan={pan:.1f}&tilt={tilt:.1f}", timeout=2).read()
    else:
        live["servo_cmd"] = f"P{pan:.1f} {tilt:.1f}\n".encode()


def framed_detection(img, note):
    """The framer has centred the plant and stopped: detect on the plant area and keep it in the history."""
    rec = analyse(img, note)
    rec["engine"] = "gpu"
    history.appendleft(rec)
    return rec["id"]


framer = Framer(live, send_servo, framed_detection)


@app.on_event("startup")
def start_threads():
    threading.Thread(target=framer.run, daemon=True).start()
    threading.Thread(target=relay, daemon=True).start()
    threading.Thread(target=auto_detect, daemon=True).start()
    threading.Thread(target=board_link, daemon=True).start()


@app.post("/predict")
async def predict(request: Request, x_device_id: str = Header("unknown"), x_api_key: str = Header(""),
                  x_device_ip: str = Header("")):
    check_key(x_api_key)
    data = await request.body()
    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except Exception:
        raise HTTPException(400, "body is not a valid image")
    rec = analyse(img, x_device_id)
    history.appendleft(rec)
    if x_device_ip.count(".") == 3 and all(p.isdigit() for p in x_device_ip.split(".")):
        cameras[x_device_id] = x_device_ip
    return {k: rec[k] for k in ("label", "confidence", "top3", "leaves")}


@app.get("/show")
def show():
    return FileResponse(HERE / "show.html", headers={"Cache-Control": "no-store"})  # always the newest page


@app.get("/api/state")
def state():
    cur = live["result"] if live["auto"] and live["result"] else (history[0] if history else None)
    return {"device": analyzer.device, "auto": live["auto"], "mode": live["mode"], "engines": ENGINES, "tiny_ok": bool(live["ip"]) and bool(TINY_INFO),
            "tiny_live": live["tiny"], "source": live["source"], "board": live["board"], "wifi_ip": wifi_ip(), "threshold": load_config()["threshold"],
            "servo": framer.status(),
            "camera": {"ip": live["ip"], "online": time.time() - live["t"] < 3, "fps": round(live["fps"], 1), "error": live["err"]},
            "current": public(cur) if cur else None,
            "history": [{"id": h["id"], "time": h["time"][11:], "device": h["device"], "verdict": h["summary"]["verdict"],
                         "health_pct": h["summary"]["health_pct"], "total": h["summary"]["total"]} for h in history]}


@app.get("/api/record/{item_id}")
def record(item_id: int):
    for h in all_records():
        if h["id"] == item_id:
            return public(h)
    raise HTTPException(404)


@app.post("/api/snap")
def snap():
    if not live["frame"] or time.time() - live["t"] > 3:
        raise HTTPException(503, "camera stream offline")
    rec = analyse_frame(live["frame"], live["tiny"], "snap")
    history.appendleft(rec)
    return public(rec)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...)):
    try:
        img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    except Exception:
        raise HTTPException(400, "not an image")
    rec = analyse(img, "upload")
    history.appendleft(rec)
    return public(rec)


@app.post("/api/mode/{mode}")
def set_mode(mode: str):
    if mode not in ("gpu", "tiny", "both"):
        raise HTTPException(400, "mode is gpu, tiny or both")
    live["mode"], live["result"], live["tiny"] = mode, None, None
    return {"mode": mode}


@app.post("/api/source/{src}")
def set_source(src: str):
    if src not in ("auto", "usb", "wifi"):
        raise HTTPException(400, "source is auto, usb or wifi")
    live["source"] = src
    return {"source": src}


@app.post("/api/wifi")
def set_wifi(ssid: str = Form(...), password: str = Form("")):
    """Send a new WiFi name/password to the board (over WiFi if connected, else over USB); it saves and reconnects."""
    ip = wifi_ip()
    if use_wifi() and ip:
        q = urllib.parse.urlencode({"ssid": ssid, "pass": password})
        try:
            urllib.request.urlopen(f"http://{ip}:82/wifi?{q}", timeout=4).read()
        except Exception as e:
            raise HTTPException(502, f"board did not answer: {str(e)[:60]}")
        cameras.clear()  # its address may change; it reports back when it rejoins
        return {"sent": "wifi"}
    if live["ip"] and str(live["ip"]).startswith("USB"):
        live["usb_cmd"] = b"W" + ssid.encode() + b"\t" + password.encode() + b"\n"
        return {"sent": "usb"}
    raise HTTPException(503, "board not connected")


@app.post("/api/servo/frame/{on}")
def servo_frame(on: int):
    """Auto framing on/off: find the plant, centre it, lock and detect."""
    framer.start(bool(on))
    return framer.status()


@app.post("/api/servo/nudge")
def servo_nudge(right: int = 0, up: int = 0, step: float = 5):
    framer.nudge(right, up, min(max(step, 0.5), 30))
    return framer.status()


@app.post("/api/servo/home")
def servo_home():
    framer.home()
    return framer.status()


@app.post("/api/servo/sethome")
def servo_sethome():
    framer.set_home()
    return framer.status()


@app.post("/api/servo/invert/{axis}")
def servo_invert(axis: str):
    if axis not in ("pan", "tilt"):
        raise HTTPException(400, "axis is pan or tilt")
    framer.invert(axis)
    return framer.status()


@app.post("/api/auto/{on}")
def auto(on: int):
    live["auto"], live["result"] = bool(on), None
    return {"auto": live["auto"]}


@app.get("/live.mjpg")
def live_mjpg():
    def gen():
        last = 0
        while True:
            if live["t"] != last and live["frame"]:
                last = live["t"]
                yield b"--f\r\nContent-Type: image/jpeg\r\n\r\n" + live["frame"] + b"\r\n"
            time.sleep(0.03)
    return StreamingResponse(gen(), media_type="multipart/x-mixed-replace;boundary=f")


@app.get("/crop/{item_id}/{n}")
def crop(item_id: int, n: int):
    for h in all_records():
        if h["id"] == item_id and 1 <= n <= len(h["crops"]):
            return Response(h["crops"][n - 1], media_type="image/jpeg")
    raise HTTPException(404)


@app.get("/config")
def get_config(request: Request):
    if request.client and request.client.host not in ("127.0.0.1", "::1"):
        cameras["cam-01"] = request.client.host  # the board asks for its settings when it joins WiFi
    return load_config()


@app.post("/config")
def set_config(interval_s: int = Form(...), threshold: float = Form(...), frame_size: str = Form(...),
               flash: str = Form(None), key: str = Form(""), x_api_key: str = Header("")):
    check_key(x_api_key or key)
    if frame_size not in FRAME_SIZES or interval_s < 5 or not 0 <= threshold <= 1:
        raise HTTPException(400, "invalid settings")
    cfg = {"interval_s": interval_s, "threshold": threshold, "flash": flash is not None, "frame_size": frame_size}
    CONFIG_FILE.write_text(json.dumps(cfg, indent=1))
    return RedirectResponse("/classic", status_code=303)


@app.get("/image/{item_id}")
def image(item_id: int):
    for h in all_records():
        if h["id"] == item_id:
            return Response(h["image"], media_type="image/jpeg")
    raise HTTPException(404)


@app.get("/")
def home():
    return RedirectResponse("/show")


@app.get("/classic", response_class=HTMLResponse)
def dashboard():
    cfg = load_config()
    if history:
        h = history[0]
        leaves = "".join(f"<li>{escape(l['label'])} {l['confidence']:.0%}</li>" for l in h["leaves"])
        leaves = f"<p>{len(h['leaves'])} leaves found:</p><ol>{leaves}</ol>" if h["leaves"] else "<p>No leaf in the picture.</p>"
        latest = (f'<img src="/image/{h["id"]}"><div><h2>{escape(h["label"])} {h["confidence"]:.1%}</h2>'
                  f'<p>{h["time"]} &middot; {escape(h["device"])}</p>{leaves}</div>')
    else:
        latest = "<p>No images yet.</p>"
    rows = "".join(f'<tr><td><a href="/image/{h["id"]}"><img src="/image/{h["id"]}" class="thumb"></a></td>'
                   f'<td>{h["time"]}</td><td>{escape(h["device"])}</td><td>{escape(h["label"])}</td>'
                   f'<td>{h["confidence"]:.1%}</td><td>{len(h["leaves"])}</td></tr>' for h in history)
    live = "".join(f'<div><p>{escape(d)} &middot; <a href="http://{ip}:81/stream" target="_blank">{ip}</a></p>'
                   f'<img src="http://{ip}:81/stream" class="live" alt="stream offline"></div>'
                   for d, ip in cameras.items()) or "<p>No camera has reported its address yet.</p>"
    sizes = "".join(f'<option{" selected" if s == cfg["frame_size"] else ""}>{s}</option>' for s in FRAME_SIZES)
    return f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>Leaf Disease Monitor</title><style>
body{{font-family:sans-serif;max-width:900px;margin:auto;padding:16px;background:#f6f7f5;color:#222}}
.card{{background:#fff;border-radius:8px;padding:16px;margin-bottom:16px;box-shadow:0 1px 3px #0002}}
.latest{{display:flex;gap:16px;flex-wrap:wrap}} .latest img{{max-width:480px;width:100%;border-radius:6px}}
table{{width:100%;border-collapse:collapse}} td,th{{padding:6px;border-bottom:1px solid #ddd;text-align:left}}
.live{{width:100%;max-width:480px;border-radius:6px;background:#000;min-height:120px}}
.thumb{{width:56px;height:42px;object-fit:cover;border-radius:4px}} label{{display:block;margin:6px 0}}
</style></head><body><h1>Leaf Disease Monitor</h1>
<p style="margin-top:-8px;color:#666">Leaf + disease detector (YOLOv8, PlantDoc) on <b>{analyzer.device}</b></p>
<div class="card"><h3>Live video</h3><div class="latest">{live}</div>
<p style="font-size:13px;color:#666">Works only on the same WiFi as the camera.</p></div>
<div class="card"><h3>Latest</h3><div class="latest">{latest}</div></div>
<div class="card"><h3>Settings</h3><form method="post" action="/config">
<label>Interval (s) <input name="interval_s" type="number" min="5" value="{cfg['interval_s']}"></label>
<label>Threshold <input name="threshold" type="number" step="0.01" min="0" max="1" value="{cfg['threshold']}"></label>
<label>Frame size <select name="frame_size">{sizes}</select></label>
<label><input name="flash" type="checkbox"{" checked" if cfg["flash"] else ""}> Flash LED</label>
<label>API key <input name="key" type="password"></label><button>Save</button></form></div>
<div class="card"><h3>History (last {len(history)})</h3><table>
<tr><th></th><th>Time</th><th>Device</th><th>Label</th><th>Conf.</th><th>Leaves</th></tr>{rows}</table></div>
<script>setInterval(()=>{{if(!document.querySelector('form').contains(document.activeElement))location.reload()}},15000)</script>
</body></html>"""

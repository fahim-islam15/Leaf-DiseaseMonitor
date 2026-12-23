"""Block diagrams for the report (figures 1-5): straight right-angle wires, grouped sections.

Run from the repo root:  env/Scripts/python.exe "Project Report/make_diagrams.py"
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

INK, INK2, LINE = "#191919", "#5c5c5c", "#4a4a4a"
KIND = {  # accent, tint
    "edge": ("#00a888", "#e8f7f3"),
    "server": ("#257de0", "#eaf2fc"),
    "mount": ("#d28e05", "#fdf4e1"),
    "ui": ("#6a4ce2", "#f0edfc"),
    "plain": ("#8a8a8a", "#f4f4f4"),
    "good": ("#008a17", "#e6f4e8"),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK})


def canvas(w, h, scale=0.82):
    fig, ax = plt.subplots(figsize=(w * scale, h * scale))
    ax.set_xlim(0, w); ax.set_ylim(0, h); ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=220, bbox_inches="tight", pad_inches=0.08, facecolor="white")
    plt.close(fig)
    print("wrote", name)


def group(ax, x, y, w, h, label, kind):
    accent, _ = KIND[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.18",
                                fc="#fbfbfb", ec="#cfcfcf", lw=1.0, ls=(0, (4, 3)), zorder=0))
    ax.text(x + 0.22, y + h - 0.28, label.upper(), fontsize=8.2, weight="bold", color=accent,
            va="center", zorder=1)


def node(ax, x, y, w, h, title, sub="", kind="server", tsize=9.6):
    accent, tint = KIND[kind]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                fc=tint, ec=accent, lw=1.3, zorder=2))
    ax.add_patch(Rectangle((x + 0.06, y + h - 0.1), w - 0.12, 0.05, fc=accent, ec="none", zorder=3))
    lines = [l for l in sub.split("\n") if l]
    gap = 0.27
    top = y + h / 2 + gap * len(lines) / 2
    ax.text(x + w / 2, top, title, ha="center", va="center", fontsize=tsize, weight="bold", zorder=4)
    for i, l in enumerate(lines):
        ax.text(x + w / 2, top - gap * (i + 1), l, ha="center", va="center", fontsize=8, color=INK2, zorder=4)


def pill(ax, x, y, text, size=7.6):
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=INK2, zorder=6,
            bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.5", fc="white", ec="#d6d6d6", lw=0.7))


def wire(ax, pts, label=None, at=None, color=LINE, head=True, lw=1.4, ls="-"):
    """Right-angle wire through pts; arrowhead on the last segment; label in a pill."""
    for (x1, y1), (x2, y2) in zip(pts[:-2], pts[1:-1]):
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, solid_capstyle="round", zorder=5)
    (x1, y1), (x2, y2) = pts[-2], pts[-1]
    if head:
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                                     color=color, lw=lw, ls=ls, shrinkA=0, shrinkB=0.5, zorder=5))
    else:
        ax.plot([x1, x2], [y1, y2], color=color, lw=lw, ls=ls, zorder=5)
    if label:
        if at is None:
            i = max(range(len(pts) - 1), key=lambda k: abs(pts[k + 1][0] - pts[k][0]) + abs(pts[k + 1][1] - pts[k][1]))
            (ax_, ay), (bx, by) = pts[i], pts[i + 1]
            at = ((ax_ + bx) / 2, (ay + by) / 2)
        pill(ax, *at, label)


def title(ax, x, y, text, sub=None):
    ax.text(x, y, text, ha="center", fontsize=12.5, weight="bold")
    if sub:
        ax.text(x, y - 0.38, sub, ha="center", fontsize=8.8, color=INK2)


# ---------------------------------------------------------------- Fig 1
def fig_architecture():
    fig, ax = canvas(14, 9.0)
    title(ax, 7, 8.65, "System architecture",
          "one camera, two inference paths (ESP32 TinyML and laptop GPU) and a pan-tilt loop that keeps the plant centred")

    group(ax, 0.3, 4.3, 7.0, 3.55, "Edge device: ESP32-S3-CAM", "edge")
    group(ax, 8.0, 4.3, 5.7, 3.55, "Pan-tilt mount", "mount")
    group(ax, 0.3, 0.3, 7.0, 3.4, "Laptop server (FastAPI)", "server")
    group(ax, 8.0, 0.3, 5.7, 3.4, "User", "ui")

    node(ax, 0.6, 5.85, 1.9, 1.2, "OV2640", "camera\nVGA JPEG", "edge")
    node(ax, 2.9, 5.85, 1.9, 1.2, "ESP32-S3", "frame buffer\nWiFi + USB", "edge")
    node(ax, 5.35, 6.45, 1.75, 1.05, "TinyML", "pothos CNN, INT8", "edge")
    node(ax, 5.35, 4.85, 1.75, 1.05, "Tracker", "leaf-colour LUT", "edge")
    node(ax, 8.35, 4.9, 2.3, 1.4, "PCA9685", "I2C, SDA 41 / SCL 42\n50 Hz PWM", "mount", 9.6)
    node(ax, 11.55, 6.25, 1.95, 0.95, "Pan servo", "20-160 deg", "mount", 9.2)
    node(ax, 11.55, 4.6, 1.95, 0.95, "Tilt servo", "0-180 deg", "mount", 9.2)

    node(ax, 0.6, 1.1, 3.1, 1.85, "Leaf disease", "YOLO boxes every leaf (GPU)\npothos CNN per leaf\nplant health %", "server")
    node(ax, 4.2, 1.1, 2.8, 1.85, "CPU tracker", "framer.py\nfind, track, lock,\nre-track", "server")
    node(ax, 8.8, 1.1, 4.1, 1.85, "Browser dashboard", "live frame + crosshair\nleaf boxes, health %\ntracker state, servo controls", "ui")

    wire(ax, [(2.5, 6.45), (2.9, 6.45)])
    wire(ax, [(4.8, 6.45), (5.05, 6.45), (5.05, 6.97), (5.35, 6.97)])
    wire(ax, [(4.8, 6.45), (5.05, 6.45), (5.05, 5.37), (5.35, 5.37)])
    wire(ax, [(7.1, 5.37), (8.35, 5.37)])
    pill(ax, 7.65, 5.85, "ESP32\nengine", 7.0)
    wire(ax, [(10.65, 5.6), (11.0, 5.6), (11.0, 6.72), (11.55, 6.72)])
    wire(ax, [(10.65, 5.6), (11.0, 5.6), (11.0, 5.07), (11.55, 5.07)])
    ax.text(11.27, 6.84, "ch 0", ha="center", fontsize=7.2, color=INK2); ax.text(11.27, 5.19, "ch 1", ha="center", fontsize=7.2, color=INK2)

    wire(ax, [(3.3, 5.85), (3.3, 2.95)], "JPEG + TinyML result  (WiFi / USB)", at=(3.3, 4.0))
    wire(ax, [(3.7, 2.02), (4.2, 2.02)])
    wire(ax, [(7.0, 2.02), (7.65, 2.02), (7.65, 5.05), (8.35, 5.05)], "CPU\nengine", at=(7.65, 3.0))
    wire(ax, [(2.15, 1.1), (2.15, 0.62), (10.85, 0.62), (10.85, 1.1)], "leaf boxes, health %, tracker state", at=(6.0, 0.62))
    save(fig, "fig01_architecture.png")


# ---------------------------------------------------------------- Fig 2
def fig_cnn_configs():
    old, new = load("leaf_tiny_mobilenet_metrics.json"), load("pothos_small_cnn_metrics.json")
    fig, ax = canvas(16, 8.0)
    title(ax, 8, 7.65, "Pothos small CNN (runs on the ESP32-S3)",
          "block height = feature-map size, block width = channels; every block: depthwise 3x3 + pointwise 1x1, BatchNorm, ReLU6")
    layers = [("Input", 96, 3, "plain", "96x96x3"),
              ("Conv 3x3 /2", 48, 16, "server", "48x48x16"),
              ("DW block /2", 24, 32, "edge", "24x24x32"),
              ("DW block /2", 12, 64, "edge", "12x12x64"),
              ("DW block", 12, 64, "edge", "12x12x64"),
              ("DW block /2", 6, 128, "edge", "6x6x128"),
              ("DW block", 6, 128, "edge", "6x6x128"),
              ("Global avg pool\n+ dropout 0.3", 1, 128, "mount", "128"),
              ("Dense\nsoftmax", 1, 4, "ui", "4")]
    cy, x = 4.75, 0.5
    prev = None
    for name, s, c, kind, shape in layers:
        h = 0.55 + 3.0 * (s / 96) ** 0.6
        w = 0.3 + 0.13 * (c.bit_length())
        accent, tint = KIND[kind]
        ax.add_patch(FancyBboxPatch((x, cy - h / 2), w, h, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=tint, ec=accent, lw=1.3, zorder=2))
        ax.text(x + w / 2, cy + h / 2 + 0.22, shape, ha="center", fontsize=8, color=INK2)
        ax.text(x + w / 2, cy - 2.15, name, ha="center", va="top", fontsize=8.3)
        if prev is not None:
            wire(ax, [(prev, cy), (x, cy)])
        prev = x + w
        x += w + 0.5
    ax.text(x - 0.35, cy, "no leaf\nhealthy\nsick\ndry", va="center", fontsize=8.3, color=INK2)

    def card(cx, head, kind, rows):
        accent, tint = KIND[kind]
        ax.add_patch(FancyBboxPatch((cx, 0.25), 6.6, 1.45, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=tint, ec=accent, lw=1.2))
        ax.text(cx + 0.25, 1.38, head, fontsize=9.4, weight="bold", va="center")
        for i, (k, v) in enumerate(rows):
            ax.text(cx + 0.25 + i * 2.15, 0.88, v, fontsize=11, weight="bold", va="center")
            ax.text(cx + 0.25 + i * 2.15, 0.52, k, fontsize=7.6, color=INK2, va="center")

    small_unseen = "64-77 %"
    card(1.1, "Old model: MobileNetV2 0.35 (3 classes)", "plain",
         [("parameters", f"{old['params'] / 1000:.0f} k"), ("INT8 size", f"{old['tflite_bytes'] / 1024:.0f} KB"),
          ("unseen pothos", "24-40 %")])
    card(8.3, "New model: pothos small CNN (4 classes)", "good",
         [("parameters", f"{new['params'] / 1000:.1f} k"), ("INT8 size", f"{new['tflite_bytes'] / 1024:.0f} KB"),
          ("unseen pothos", small_unseen)])
    save(fig, "fig02_cnn_configs.png")


# ---------------------------------------------------------------- Fig 3
def fig_leaf_pipeline():
    steps = [("Camera frame", "from ESP32\n(WiFi or USB)", "plain"),
             ("YOLO detector", "640 + 1024 px\nconf 0.10", "server"),
             ("NMS", "IoU 0.45\nremove duplicates", "server"),
             ("Leaf check", "leaf colour >= 20 %\narea >= 1 % of frame", "edge"),
             ("Pothos CNN", "square crop 1.1x\nhealthy / sick / dry", "edge"),
             ("Result", "label per leaf\nplant health %", "ui")]
    fig, ax = canvas(15.9, 4.2)
    title(ax, 7.95, 3.85, "Per-leaf health pipeline (laptop server)")
    w, h, gap, y = 2.1, 1.55, 0.5, 1.25
    for i, (t, s, k) in enumerate(steps):
        x = 0.3 + i * (w + gap)
        node(ax, x, y, w, h, t, s, k)
        ax.add_patch(Circle((x + 0.02, y + h), 0.2, fc=KIND[k][0], ec="white", lw=1.5, zorder=6))
        ax.text(x + 0.02, y + h, str(i + 1), ha="center", va="center", color="white", fontsize=8.5,
                weight="bold", zorder=7)
        if i:
            wire(ax, [(x - gap, y + h / 2), (x, y + h / 2)])
    pill(ax, 7.95, 0.55, "plant health % = healthy leaves / (healthy + sick leaves)        uncertain leaves are left out", 8.3)
    save(fig, "fig03_leaf_pipeline.png")


# ---------------------------------------------------------------- Fig 4
def fig_tracking_cycle():
    fig, ax = canvas(14, 7.6)
    title(ax, 7, 7.25, "Pan-tilt tracking cycle",
          "detection is paused only while the camera turns; once locked the servos stay still and the disease check runs")
    w, h, y = 3.1, 1.95, 2.9
    xs = {"search": 0.75, "track": 5.45, "lock": 10.15}
    states = (("search", "SEARCH", "scan grid around@home pan 75 / tilt 60", "plain", "detection paused"),
              ("track", "TRACK", "turn toward the middle@of the leaves (gain 0.45)", "server", "detection paused"),
              ("lock", "LOCKED", "crosshair on the plant@servos still", "good", "disease detection ON"))
    for k, name, sub_, kind, status in states:
        accent, tint = KIND[kind]
        ax.add_patch(FancyBboxPatch((xs[k], y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    fc=tint, ec=accent, lw=1.4, zorder=2))
        ax.add_patch(Rectangle((xs[k] + 0.06, y + h - 0.1), w - 0.12, 0.05, fc=accent, ec="none", zorder=3))
        ax.text(xs[k] + w / 2, y + h - 0.42, name, ha="center", va="center", fontsize=11, weight="bold", zorder=4)
        for i, line in enumerate(sub_.split("@")):
            ax.text(xs[k] + w / 2, y + h - 0.78 - 0.27 * i, line, ha="center", va="center", fontsize=8.2, color=INK2, zorder=4)
        ax.add_patch(FancyBboxPatch((xs[k] + 0.18, y + 0.14), w - 0.36, 0.36, boxstyle="round,pad=0,rounding_size=0.18",
                                    fc="white", ec=accent, lw=0.9, zorder=4))
        ax.text(xs[k] + w / 2, y + 0.32, status, ha="center", va="center", fontsize=7.6, color=accent,
                weight="bold", zorder=5)

    my = y + h / 2 + 0.15
    ax.add_patch(Circle((0.3, my), 0.12, fc=INK, ec="none"))
    wire(ax, [(0.42, my), (xs["search"], my)])
    wire(ax, [(xs["search"] + w, my), (xs["track"], my)])
    pill(ax, (xs["search"] + w + xs["track"]) / 2, my - 0.55, "plant\nfound")
    wire(ax, [(xs["track"] + w, my), (xs["lock"], my)])
    pill(ax, (xs["track"] + w + xs["lock"]) / 2, my - 0.55, "centred on\n2 frames")

    def arc(x1, x2, label):
        ax.add_patch(FancyArrowPatch((x1, y + h), (x2, y + h), connectionstyle="arc3,rad=0.42",
                                     arrowstyle="-|>", mutation_scale=11, color=LINE, lw=1.4, zorder=5))
        pill(ax, (x1 + x2) / 2, y + h + 0.05 + 0.42 * abs(x1 - x2) / 2, label)

    arc(xs["lock"] + 1.0, xs["track"] + w - 1.0, "plant moved > 8 % from\nthe lock point (2 frames)")
    arc(xs["track"] + 1.0, xs["search"] + w - 1.0, "no plant for 6 frames")
    lx, sx = xs["lock"] + w / 2, xs["search"] + w / 2
    wire(ax, [(lx, y), (lx, 1.25), (sx, 1.25), (sx, y)], "no plant for 6 frames", at=((lx + sx) / 2, 1.25))
    save(fig, "fig04_tracking_cycle.png")


# ---------------------------------------------------------------- Fig 5
def fig_wokwi():
    fig, ax = canvas(12, 6.0)
    title(ax, 6, 5.65, "Wokwi simulation circuit", "ESP32-S3 DevKitC-1 + 2 servos (wokwi/diagram.json)")
    node(ax, 0.6, 0.6, 3.2, 4.4, "ESP32-S3", "DevKitC-1\n\nsketch.ino\nUSB 'P<pan> <tilt>'", "edge", 11)
    sig, pwr, gnd = "#f47230", "#ec4647", "#333333"
    for sy, gpio, name, sub in ((3.35, "GPIO 41", "Pan servo", "home 75 deg\n20-160 deg"),
                                (0.8, "GPIO 42", "Tilt servo", "home 60 deg\n0-180 deg")):
        node(ax, 8.6, sy, 2.8, 1.5, name, sub, "mount")
        for (esp, srv, dy, col) in ((gpio, "PWM", 1.15, sig), ("5V", "V+", 0.75, pwr), ("GND", "GND", 0.35, gnd)):
            yy = sy + dy
            ax.plot([3.8, 8.6], [yy, yy], color=col, lw=1.9, solid_capstyle="butt", zorder=1)
            ax.add_patch(Circle((3.8, yy), 0.055, fc=col, ec="none", zorder=6))
            ax.add_patch(Circle((8.6, yy), 0.055, fc=col, ec="none", zorder=6))
            ax.text(3.95, yy + 0.1, esp, fontsize=7.6, color=INK2, weight="bold")
            ax.text(8.45, yy + 0.1, srv, ha="right", fontsize=7.6, color=INK2)
    for i, (lab, col) in enumerate((("signal (PWM)", sig), ("5 V", pwr), ("GND", gnd))):
        ax.plot([4.1 + i * 2.1, 4.5 + i * 2.1], [0.25, 0.25], color=col, lw=2.2)
        ax.text(4.58 + i * 2.1, 0.25, lab, va="center", fontsize=7.8, color=INK2)
    ax.text(6.2, 2.95, "both servos share the board's 5V and GND pins", ha="center", fontsize=7.6, color=INK2, style="italic")
    save(fig, "fig05_wokwi_circuit.png")


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


if __name__ == "__main__":
    fig_architecture(); fig_cnn_configs(); fig_leaf_pipeline(); fig_tracking_cycle(); fig_wokwi()

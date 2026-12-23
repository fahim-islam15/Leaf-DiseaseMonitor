"""Make the charts (figures 6-12) in Project Report/figures; make_diagrams.py makes figures 1-5 from the project's own numbers.

Run from the repo root:  env/Scripts/python.exe "Project Report/make_figures.py"
Numbers come from Project Report/data (model metrics, YOLO results.csv) and from
measurements written down in the code/README (ESP32 timing, tracking settings).
"""
import csv
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
DATA, OUT = os.path.join(HERE, "data"), os.path.join(HERE, "figures")
os.makedirs(OUT, exist_ok=True)

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, AQUA, YELLOW, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#008a17"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": INK,
                     "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False})


def load(name):
    with open(os.path.join(DATA, name)) as f:
        return json.load(f)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


# Fig 6: accuracy, base validation vs own-plant photos
def fig_accuracy():
    names = ["small_A", "small_B", "mnv2_A", "mnv2_B"]
    labels = ["Small CNN\nfold A", "Small CNN\nfold B", "MobileNetV2\nfold A", "MobileNetV2\nfold B"]
    val = [load(f"pothos_{n}.json")["base_val_int8"]["acc"] * 100 for n in names]
    own = [load(f"pothos_{n}.json")["demo_test"]["crops"]["acc"] * 100 for n in names]
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    xs = range(len(names)); w = 0.36
    b1 = ax.bar([x - w / 2 - 0.01 for x in xs], val, w, color=BLUE, label="Validation (INT8)")
    b2 = ax.bar([x + w / 2 + 0.01 for x in xs], own, w, color=ORANGE, label="Unseen pothos photos (INT8)")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.5, f"{b.get_height():.1f}",
                    ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(list(xs)); ax.set_xticklabels(labels)
    ax.set_ylim(0, 118); ax.set_ylabel("Accuracy (%)"); ax.yaxis.grid(color=GRID); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8.5)
    ax.set_title("High validation scores do not carry over to our own plant;\nthe small CNN transfers best",
                 fontsize=10, loc="left")
    save(fig, "fig06_accuracy.png")


def confusion(mat, classes, title, name):
    n = len(classes)
    fig, ax = plt.subplots(figsize=(1.1 * n + 1.6, 1.0 * n + 1.3))
    top = max(max(r) for r in mat)
    ax.imshow(mat, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#ffffff", "#1757ac"]),
              vmin=0, vmax=top)
    for i in range(n):
        for j in range(n):
            v = mat[i][j]
            ax.text(j, i, v, ha="center", va="center", fontsize=10,
                    color="white" if v > top * 0.55 else INK)
    ax.set_xticks(range(n)); ax.set_xticklabels(classes); ax.set_yticks(range(n)); ax.set_yticklabels(classes)
    ax.set_xlabel("Predicted class"); ax.set_ylabel("True class"); ax.set_title(title, fontsize=10)
    for s in ax.spines.values():
        s.set_visible(False)
    save(fig, name)


def fig_confusions():
    new = load("pothos_small_cnn_metrics.json")
    confusion(new["base_val_int8"]["confusion"], ["no leaf", "healthy", "sick", "dry"],
              f"Pothos small CNN, validation (INT8)\nacc {new['base_val_int8']['acc'] * 100:.1f} %, "
              f"macro F1 {new['base_val_int8']['macro_f1']:.3f}", "fig07_confusion_pothos_val.png")
    confusion(new["demo_test"]["crops"]["confusion"], ["no leaf", "healthy", "sick", "dry"],
              "Pothos small CNN on own leaf crops\n(seen in training: optimistic)", "fig08_confusion_pothos_crops.png")
    old = load("leaf_tiny_mobilenet_metrics.json")
    confusion(old["confusion"], ["no leaf", "healthy", "diseased"],
              f"Old MobileNetV2 TinyML, validation (INT8)\nacc {old['val_acc_int8'] * 100:.1f} %",
              "fig09_confusion_old_tinyml.png")


# Fig 10: ESP32 processing time per TinyML check
def fig_timing():
    parts = [("JPEG decode (1/4 scale)", 0.56, BLUE), ("CNN invoke", 1.70, ORANGE)]
    fig, ax = plt.subplots(figsize=(7.5, 1.9))
    left = 0
    for label, v, c in parts:
        ax.barh(0, v - 0.01, left=left, color=c, height=0.5, label=label)
        ax.text(left + v / 2, 0, f"{v:.2f} s", ha="center", va="center", color="white", fontsize=9)
        left += v
    ax.set_yticks([]); ax.set_xlim(0, 2.6); ax.set_xlabel("Processing time on the ESP32-S3 (s)")
    ax.spines["left"].set_visible(False)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.45), fontsize=8.5)
    ax.text(2.3, 0, "total ~2.3 s\n(old model ~5 s)", va="center", fontsize=8.5, color=INK2)
    save(fig, "fig10_esp32_timing.png")


# Fig 11: YOLO training curves
def fig_yolo_training():
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    for fname, label, c in (("yolo_plantdoc_results.csv", "PlantDoc (YOLOv8s from COCO)", BLUE),
                            ("yolo_combined_results.csv", "Combined (fine-tuned from PlantDoc)", ORANGE)):
        with open(os.path.join(DATA, fname)) as f:
            rows = [{k.strip(): v for k, v in r.items()} for r in csv.DictReader(f)]
        ep = [int(r["epoch"]) for r in rows]
        m = [float(r["metrics/mAP50(B)"]) * 100 for r in rows]
        ax.plot(ep, m, color=c, lw=2, label=label)
        i = max(range(len(m)), key=m.__getitem__)
        ax.plot(ep[i], m[i], "o", ms=8, color=c, mec="white", mew=2)
        ax.text(ep[i], m[i] + 2.5, f"best {m[i]:.1f} %", ha="center", fontsize=8.5)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Validation mAP@0.50 (%)"); ax.set_ylim(0, 80)
    ax.yaxis.grid(color=GRID); ax.set_axisbelow(True); ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    save(fig, "fig11_yolo_training.png")


# Fig 12: tracking aim accuracy, leaf-colour LUT vs old rule
def fig_aim():
    fig, ax = plt.subplots(figsize=(6, 2.0))
    vals = [("Old hand-made colour rule", 12.8, INK2), ("Trained leaf-colour LUT", 5.5, GREEN)]
    for i, (l, v, c) in enumerate(vals):
        ax.barh(i, v, color=c, height=0.5)
        ax.text(v + 0.3, i, f"{v} %", va="center", fontsize=9)
    ax.set_yticks([0, 1]); ax.set_yticklabels([v[0] for v in vals]); ax.set_xlim(0, 15)
    ax.set_xlabel("Median aim error, % of frame (leave-one-out on reference photos)")
    save(fig, "fig12_aim_accuracy.png")


if __name__ == "__main__":
    fig_accuracy(); fig_confusions(); fig_timing(); fig_yolo_training(); fig_aim()

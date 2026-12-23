"""Train a 4-class demo model (no_leaf / healthy / sick / dry) on tinyml/data_demo -> tinyml/demo_models/.
  arch : small (fast custom CNN, fits the ESP32 fast RAM) | mnv2 (MobileNetV2-0.35, like the working model)
  fold : A or B = hold those demo photos out and test on them (honest check) | all = train on every demo photo
run from the repo folder:  tfenv\\Scripts\\python.exe tinyml\\train_demo.py small A"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

ARCH, FOLD = sys.argv[1], sys.argv[2]
D, OUT = Path("tinyml/data_demo"), Path("tinyml/demo_models")
CLASSES, S, B = ["no_leaf", "healthy", "sick", "dry"], 96, 64
FOLDS = {"A": ["01", "02", "05", "07", "08"], "B": ["03", "04", "06", "09", "10", "11"], "all": []}
HELD = FOLDS[FOLD]
OUT.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(0)


def files(*dirs):
    p = [f for d in dirs for f in sorted(Path(d).glob("*/*.jpg"))]
    return [str(f) for f in p], [CLASSES.index(f.parent.name) for f in p]


demo = sorted(d.name for d in (D / "demo").iterdir())
import os
import random
CAP, REP = int(os.environ.get("BASE_CAP", "0")), int(os.environ.get("DEMO_REP", "3"))
TAG = os.environ.get("TAG", "")
tr_x, tr_y = files(D / "base" / "train")
if CAP:  # fewer PlantDoc pictures per class, so the pothos / houseplant photos count for more
    random.seed(0)
    keep = [i for c in range(4) for i in random.sample([j for j, v in enumerate(tr_y) if v == c],
                                                      min(CAP, tr_y.count(c)))]
    tr_x, tr_y = [tr_x[i] for i in keep], [tr_y[i] for i in keep]
for p in demo:
    if p not in HELD:
        x, y = files(D / "demo" / p / "train")
        tr_x, tr_y = tr_x + x * REP, tr_y + y * REP  # the demo leaves matter most
va_x, va_y = files(D / "base" / "val")
counts = np.bincount(tr_y, minlength=4)
weights = tf.constant(counts.sum() / (4 * np.maximum(counts, 1)), tf.float32)
print("train per class", dict(zip(CLASSES, counts.tolist())), "held out photos", HELD)


def read(path, y):
    return tf.image.resize(tf.io.decode_jpeg(tf.io.read_file(path), 3), (112, 112)), y


def aug(x, y):
    x = tf.image.random_crop(x, (S, S, 3))
    x = tf.image.random_flip_left_right(tf.image.random_flip_up_down(x))
    x = tf.image.rot90(x, tf.random.uniform((), 0, 4, tf.int32))
    x = tf.image.random_brightness(x, 40.0)
    x = tf.image.random_contrast(x, 0.7, 1.3)
    x = tf.image.random_saturation(x, 0.5, 1.3)
    x = tf.image.random_hue(x, 0.04)
    return tf.clip_by_value(x + tf.random.normal(tf.shape(x), stddev=4.0), 0, 255), y, tf.gather(weights, y)


centre = lambda x, y: (tf.image.resize_with_crop_or_pad(x, S, S), y)
train = (tf.data.Dataset.from_tensor_slices((tr_x, tr_y)).shuffle(len(tr_x), seed=0).map(read, 8).map(aug, 8)
         .batch(B).prefetch(4))
val = tf.data.Dataset.from_tensor_slices((va_x, va_y)).map(read, 8).map(centre).batch(B).cache()


def block(x, filters, stride):
    x = tf.keras.layers.DepthwiseConv2D(3, stride, padding="same", use_bias=False)(x)
    x = tf.keras.layers.ReLU(6.0)(tf.keras.layers.BatchNormalization()(x))
    x = tf.keras.layers.Conv2D(filters, 1, use_bias=False)(x)
    return tf.keras.layers.ReLU(6.0)(tf.keras.layers.BatchNormalization()(x))


inp = tf.keras.Input((S, S, 3))
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)
if ARCH == "small":
    x = tf.keras.layers.Conv2D(16, 3, 2, padding="same", use_bias=False)(x)
    x = tf.keras.layers.ReLU(6.0)(tf.keras.layers.BatchNormalization()(x))
    for f, s in ((32, 2), (64, 2), (64, 1), (128, 2), (128, 1)):
        x = block(x, f, s)
    base = None
else:
    base = tf.keras.applications.MobileNetV2(input_shape=(S, S, 3), alpha=0.35, include_top=False, weights="imagenet")
    x = base(x)
x = tf.keras.layers.Dropout(0.3)(tf.keras.layers.GlobalAveragePooling2D()(x))
model = tf.keras.Model(inp, tf.keras.layers.Dense(4, activation="softmax")(x))
loss = "sparse_categorical_crossentropy"
stop = lambda p: tf.keras.callbacks.EarlyStopping("val_accuracy", patience=p, restore_best_weights=True)
if base is None:
    model.compile(tf.keras.optimizers.Adam(2e-3), loss, metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=40, verbose=2,
              callbacks=[stop(int(os.environ.get("PATIENCE", "7"))), tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3)])
else:
    base.trainable = False
    model.compile(tf.keras.optimizers.Adam(1e-3), loss, metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=3, verbose=2)
    base.trainable = True
    model.compile(tf.keras.optimizers.Adam(2e-4), loss, metrics=["accuracy"])
    model.fit(train, validation_data=val, epochs=15, verbose=2, callbacks=[stop(4)])

name = f"{ARCH}_{FOLD}{TAG}"
rep = (tf.data.Dataset.from_tensor_slices((tr_x, tr_y)).shuffle(len(tr_x), seed=1).take(300).map(read).map(centre))
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([tf.expand_dims(x, 0)] for x, _ in rep)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = conv.inference_output_type = tf.int8
tfl = conv.convert()
(OUT / f"{name}_int8.tflite").write_bytes(tfl)

it = tf.lite.Interpreter(model_content=tfl)
it.allocate_tensors()
ii, oo = it.get_input_details()[0], it.get_output_details()[0]
(si, zi), (so, zo) = ii["quantization"], oo["quantization"]


def probs(x):
    it.set_tensor(ii["index"], np.clip(np.round(x / si + zi), -128, 127).astype(np.int8)[None])
    it.invoke()
    return (it.get_tensor(oo["index"])[0].astype(np.float32) - zo) * so


def scores(conf):
    prec = conf.diagonal() / np.maximum(conf.sum(0), 1)
    rec = conf.diagonal() / np.maximum(conf.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    present = conf.sum(1) > 0
    return {"acc": round(float(np.trace(conf) / max(conf.sum(), 1)), 4), "macro_f1": round(float(f1[present].mean()), 4),
            "confusion": conf.tolist()}


conf = np.zeros((4, 4), int)
for xb, yb in val:
    for x, y in zip(xb.numpy(), yb.numpy()):
        conf[y, int(np.argmax(probs(x)))] += 1
result = {"arch": ARCH, "fold": FOLD, "params": int(model.count_params()), "tflite_bytes": len(tfl),
          "base_val_int8": scores(conf), "in_quant": [float(si), int(zi)], "out_quant": [float(so), int(zo)]}
tested = HELD or demo  # 'all' has nothing held out: its demo score is on seen photos (not an honest number)
per_photo, conf = {}, np.zeros((4, 4), int)
for p in tested:
    xs, ys = files(D / "demo" / p / "test")
    pr = np.mean([probs(read(x, y)[0].numpy()[8:104, 8:104]) for x, y in zip(xs, ys)], 0)
    for x, y in zip(xs, ys):
        conf[y, int(np.argmax(probs(read(x, y)[0].numpy()[8:104, 8:104])))] += 1
    per_photo[p] = {"true": CLASSES[ys[0]], "pred": CLASSES[int(np.argmax(pr))], "conf": round(float(pr.max()), 3)}
result["demo_test"] = {"photos": per_photo, "seen_in_training": not HELD, "crops": scores(conf),
                       "photos_right": f"{sum(v['true'] == v['pred'] for v in per_photo.values())}/{len(per_photo)}"}
(OUT / f"{name}.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))

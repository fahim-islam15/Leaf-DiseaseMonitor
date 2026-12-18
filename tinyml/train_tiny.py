"""Train the TinyML leaf model (MobileNetV2 0.35, 96x96) -> int8 .tflite + C header for the ESP32.
run from the repo folder:  tfenv\\Scripts\\python.exe tinyml\\train_tiny.py"""
import json
from pathlib import Path

import numpy as np
import tensorflow as tf

D, OUT = Path("tinyml/data"), Path("tinyml")
CLASSES, S, B = ["no_leaf", "healthy", "diseased"], 96, 64


def load(split, shuffle):
    return tf.keras.utils.image_dataset_from_directory(D / split, class_names=CLASSES, image_size=(112, 112),
                                                       batch_size=B, shuffle=shuffle, seed=0)


def aug(x):
    x = tf.image.random_crop(x, (tf.shape(x)[0], S, S, 3))
    x = tf.image.random_flip_left_right(tf.image.random_flip_up_down(x))
    return tf.image.rot90(x, tf.random.uniform((), 0, 4, tf.int32))


def colour(x, y):  # camera-like colour changes (the ESP32 sensor is duller and noisier than phone photos)
    x = tf.image.random_brightness(x, 40.0)
    x = tf.image.random_contrast(x, 0.7, 1.3)
    x = tf.image.random_saturation(x, 0.5, 1.3)
    x = tf.image.random_hue(x, 0.04)
    x = x + tf.random.normal(tf.shape(x), stddev=4.0)
    return tf.clip_by_value(x, 0, 255), y


val = load("val", False).map(lambda x, y: (tf.image.resize_with_crop_or_pad(x, S, S), y)).cache()
counts = np.array([len(list((D / "train" / c).glob("*.jpg"))) for c in CLASSES])
weights = {i: float(counts.sum() / (len(CLASSES) * n)) for i, n in enumerate(counts)}
train = load("train", True).map(lambda x, y: (aug(x), y)).map(colour).map(
    lambda x, y: (x, y, tf.gather(tf.constant([weights[i] for i in range(3)]), y))).prefetch(4)
print("train counts", dict(zip(CLASSES, counts)), "class weights", weights)

base = tf.keras.applications.MobileNetV2(input_shape=(S, S, 3), alpha=0.35, include_top=False, weights="imagenet")
inp = tf.keras.Input((S, S, 3))
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)  # pixels 0..255 in, so the ESP32 feeds (pixel - 128) as int8
x = tf.keras.layers.GlobalAveragePooling2D()(base(x))
x = tf.keras.layers.Dropout(0.3)(x)
model = tf.keras.Model(inp, tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x))

base.trainable = False
model.compile(tf.keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(train, validation_data=val, epochs=4, verbose=2)
base.trainable = True
model.compile(tf.keras.optimizers.Adam(2e-4), "sparse_categorical_crossentropy", metrics=["accuracy"])
stop = tf.keras.callbacks.EarlyStopping("val_accuracy", patience=4, restore_best_weights=True)
model.fit(train, validation_data=val, epochs=20, callbacks=[stop], verbose=2)
model.save(OUT / "leaf_tiny.keras")

rep = load("train", True).map(lambda x, y: tf.image.resize_with_crop_or_pad(x, S, S)).unbatch().take(300)
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([tf.expand_dims(x, 0)] for x in rep)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = conv.inference_output_type = tf.int8
tfl = conv.convert()
(OUT / "leaf_tiny_int8.tflite").write_bytes(tfl)

it = tf.lite.Interpreter(model_content=tfl)
it.allocate_tensors()
i, o = it.get_input_details()[0], it.get_output_details()[0]
iq, oq = i["quantization"], o["quantization"]
conf, ys = np.zeros((3, 3), int), []
for xb, yb in val:
    for x, y in zip(xb.numpy(), yb.numpy()):
        it.set_tensor(i["index"], np.clip(np.round(x / iq[0] + iq[1]), -128, 127).astype(np.int8)[None])
        it.invoke()
        conf[y, int(np.argmax(it.get_tensor(o["index"])[0]))] += 1
acc_f = model.evaluate(val, verbose=0)[1]
acc_q = np.trace(conf) / conf.sum()
ops = sorted({d["op_name"] for d in it._get_ops_details()})
info = {"classes": CLASSES, "input": S, "params": int(model.count_params()), "tflite_bytes": len(tfl),
        "val_acc_float": round(float(acc_f), 4), "val_acc_int8": round(float(acc_q), 4), "confusion": conf.tolist(),
        "in_scale": float(iq[0]), "in_zero": int(iq[1]), "out_scale": float(oq[0]), "out_zero": int(oq[1]), "ops": ops}
(OUT / "leaf_tiny.json").write_text(json.dumps(info, indent=1))
print(json.dumps(info, indent=1))

FW = Path("esp32cam")  # the model goes straight into the firmware folder
(FW / "leaf_model.h").write_text(
    f"// MobileNetV2-0.35 96x96 int8 leaf model, classes {CLASSES} (data in leaf_model.cpp, made by tinyml/train_tiny.py)\n"
    "#pragma once\nextern const unsigned char leaf_model[];\nextern const unsigned int leaf_model_len;\n"
    f"const float LEAF_IN_SCALE = {iq[0]}f; const int LEAF_IN_ZERO = {iq[1]};\n"
    f"const float LEAF_OUT_SCALE = {oq[0]}f; const int LEAF_OUT_ZERO = {oq[1]};\n")
(FW / "leaf_model.cpp").write_text(  # one long line: kept in a .cpp so the Arduino tool doesn't choke on it
    '#include "leaf_model.h"\nalignas(16) extern const unsigned char leaf_model[] = {'
    + ", ".join(f"0x{b:02x}" for b in tfl) + f"}};\nextern const unsigned int leaf_model_len = {len(tfl)};\n")

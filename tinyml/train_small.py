"""Small fast TinyML CNN (separate from the working MobileNetV2 model) -> tinyml/small/.
Same data and classes as train_tiny.py, but ~20-40 K parameters so it fits the ESP32-S3's fast internal RAM.
run from the repo folder:  tfenv\\Scripts\\python.exe tinyml\\train_small.py [width]   (width 1.0 default)"""
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

D, OUT = Path("tinyml/data"), Path("tinyml/small")
CLASSES, S, B = ["no_leaf", "healthy", "diseased"], 96, 64
W = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
OUT.mkdir(parents=True, exist_ok=True)
tf.keras.utils.set_random_seed(0)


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
    return tf.clip_by_value(x + tf.random.normal(tf.shape(x), stddev=4.0), 0, 255), y


counts = np.array([len(list((D / "train" / c).glob("*.jpg"))) for c in CLASSES])
weights = tf.constant(counts.sum() / (len(CLASSES) * counts), tf.float32)
train = load("train", True).map(lambda x, y: (aug(x), y)).map(colour).map(
    lambda x, y: (x, y, tf.gather(weights, y))).prefetch(4)
val = load("val", False).map(lambda x, y: (tf.image.resize_with_crop_or_pad(x, S, S), y)).cache()


def block(x, filters, stride):  # depthwise-separable: cheap 3x3 per channel, then 1x1 mixing
    x = tf.keras.layers.DepthwiseConv2D(3, stride, padding="same", use_bias=False)(x)
    x = tf.keras.layers.ReLU(6.0)(tf.keras.layers.BatchNormalization()(x))
    x = tf.keras.layers.Conv2D(filters, 1, use_bias=False)(x)
    return tf.keras.layers.ReLU(6.0)(tf.keras.layers.BatchNormalization()(x))


c = lambda n: max(8, int(round(n * W / 8)) * 8)
inp = tf.keras.Input((S, S, 3))
x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1)(inp)  # same input scaling as the MobileNetV2 model
x = tf.keras.layers.Conv2D(c(16), 3, 2, padding="same", use_bias=False)(x)   # 48x48
x = tf.keras.layers.ReLU(6.0)(tf.keras.layers.BatchNormalization()(x))
x = block(x, c(32), 2)   # 24x24
x = block(x, c(64), 2)   # 12x12
x = block(x, c(64), 1)
x = block(x, c(128), 2)  # 6x6
x = block(x, c(128), 1)
x = tf.keras.layers.GlobalAveragePooling2D()(x)
x = tf.keras.layers.Dropout(0.3)(x)
model = tf.keras.Model(inp, tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x))
model.summary(print_fn=lambda s: None)
print("params", model.count_params())

model.compile(tf.keras.optimizers.Adam(2e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
cb = [tf.keras.callbacks.EarlyStopping("val_accuracy", patience=8, restore_best_weights=True),
      tf.keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.5, patience=3)]
model.fit(train, validation_data=val, epochs=60, callbacks=cb, verbose=2)
name = f"leaf_small_w{W:g}"
model.save(OUT / f"{name}.keras")

rep = load("train", True).map(lambda x, y: tf.image.resize_with_crop_or_pad(x, S, S)).unbatch().take(300)
conv = tf.lite.TFLiteConverter.from_keras_model(model)
conv.optimizations = [tf.lite.Optimize.DEFAULT]
conv.representative_dataset = lambda: ([tf.expand_dims(x, 0)] for x in rep)
conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
conv.inference_input_type = conv.inference_output_type = tf.int8
tfl = conv.convert()
(OUT / f"{name}_int8.tflite").write_bytes(tfl)


def evaluate(tflite_bytes):
    """INT8 confusion matrix + accuracy, macro F1, per-class precision/recall, peak activation memory."""
    it = tf.lite.Interpreter(model_content=tflite_bytes)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    (si, zi) = i["quantization"]
    conf = np.zeros((3, 3), int)
    for xb, yb in val:
        for x, y in zip(xb.numpy(), yb.numpy()):
            it.set_tensor(i["index"], np.clip(np.round(x / si + zi), -128, 127).astype(np.int8)[None])
            it.invoke()
            conf[y, int(np.argmax(it.get_tensor(o["index"])[0]))] += 1
    prec = conf.diagonal() / np.maximum(conf.sum(0), 1)
    rec = conf.diagonal() / np.maximum(conf.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    sizes = {t["index"]: int(np.prod(t["shape"])) * t["dtype"]().itemsize for t in it.get_tensor_details()}
    peak = max(sum(sizes.get(k, 0) for k in list(op["inputs"]) + list(op["outputs"]) if k >= 0)
               for op in it._get_ops_details())  # largest single layer (inputs + weights + output), a rough RAM guide
    return {"acc": round(float(np.trace(conf) / conf.sum()), 4), "macro_f1": round(float(f1.mean()), 4),
            "precision": dict(zip(CLASSES, prec.round(3).tolist())), "recall": dict(zip(CLASSES, rec.round(3).tolist())),
            "confusion": conf.tolist(), "tflite_bytes": len(tflite_bytes), "peak_op_bytes_upper": peak}


small = evaluate(tfl)
small |= {"params": int(model.count_params()), "width": W, "val_acc_float": round(float(model.evaluate(val, verbose=0)[1]), 4),
          "in_quant": [float(v) for v in tf.lite.Interpreter(model_content=tfl).get_input_details()[0]["quantization"]],
          "out_quant": [float(v) for v in tf.lite.Interpreter(model_content=tfl).get_output_details()[0]["quantization"]]}
big = evaluate(Path("tinyml/leaf_tiny_int8.tflite").read_bytes())  # the working MobileNetV2, same val set and metrics
report = {"small_cnn": small, "mobilenetv2": big}
(OUT / f"{name}.json").write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

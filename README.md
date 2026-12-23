# 🌿 Leaf Disease Monitor — ESP32-S3 camera + GPU + TinyML

An ESP32-S3-CAM looks at a plant and finds diseased leaves in two ways:

| | 🖥 Laptop GPU | 🔌 ESP32 TinyML |
|---|---|---|
| Model | YOLOv8s detector (PlantDoc) | MobileNetV2-0.35 classifier |
| Runs on | NVIDIA GPU (CUDA), or CPU | the ESP32-S3 chip (TensorFlow Lite Micro) |
| Size | 11.1 M params · 22.5 MB | 414 K params · 624 KB int8 |
| Output | box + plant + disease for every leaf (29 classes) | no leaf / healthy / diseased |
| Accuracy | mAP50 0.647 (PlantDoc val) | 92.5 % (3 classes, val) |
| Needs | laptop | nothing — the RGB LED shows the answer |

The web dashboard shows live video, a box on every leaf, the plant's health, infected leaves with care tips,
and a live side-by-side comparison of both engines. Switch between **Laptop GPU / ESP32 TinyML / Both**,
and between **USB / WiFi** for the camera link.

![Dashboard: every leaf boxed, plant health, infected leaves and care tips](docs/img/dashboard.jpg)

📄 **How it works**, with clickable block diagrams (click a block to see its code):
[open the interactive page](https://htmlpreview.github.io/?https://github.com/fahim-islam15/Leaf-DiseaseMonitor/blob/main/docs/system_diagram.html)
· or open [`docs/system_diagram.html`](docs/system_diagram.html) locally in a browser.

[![Block diagram](docs/img/block_diagram.jpg)](https://htmlpreview.github.io/?https://github.com/fahim-islam15/Leaf-DiseaseMonitor/blob/main/docs/system_diagram.html)

## Folders

```
esp32cam/   ESP32-S3 firmware (Arduino): camera, USB + WiFi, TinyML, LEDs
  esp32cam.ino      main sketch
  tiny.h            TinyML: decode → 96×96 → int8 → model → LED
  leaf_model.*      the int8 model as C arrays (made by tinyml/train_tiny.py)
  secrets.example.h copy to secrets.h and fill in your WiFi / server / API key
server/     FastAPI server + dashboard
  app.py            camera relay, modes, API, history
  predictor.py      YOLOv8 leaf detector (GPU → CPU fallback)
  show.html         the live dashboard (http://localhost:8000/show)
  detector.pt/.onnx trained detector (GPU / CPU)
detect/     dataset conversion + YOLO training scripts
tinyml/     TinyML dataset builder, training, int8 model
docs/       system_diagram.html (interactive block diagrams) + screenshots
my_photos/  a few sample leaf photos for testing uploads
```

## Hardware

- ESP32-S3-CAM **N16R8** (16 MB flash, 8 MB OPI PSRAM), camera pins = ESP32-S3-EYE layout
- RGB LED on GPIO48 (green healthy · red diseased · blue no leaf · yellow unsure), LED on GPIO2 blinks per inference
- WiFi must be **2.4 GHz**

## Run the dashboard

```powershell
python -m venv env
env\Scripts\pip install torch --index-url https://download.pytorch.org/whl/cu128
env\Scripts\pip install -r requirements-train.txt
"some-long-random-key" | Out-File -NoNewline api_key.txt
.\start_server.ps1
```

Open http://localhost:8000/show (or `http://<laptop-IP>:8000/show` from a phone on the same WiFi).
Without an NVIDIA GPU the detector runs on the CPU (`detector.onnx`); set `USE_GPU=0` to force it.

## Flash the ESP32

1. Copy `esp32cam/secrets.example.h` → `esp32cam/secrets.h` and fill it in (same API key as `api_key.txt`).
2. Arduino IDE / arduino-cli with **esp32 core 3.3.x** and the library **TensorFlowLite_ESP32 1.0.0**.
3. Board settings: ESP32S3 Dev Module, **PSRAM: OPI**, Flash 16 MB, Partition *16M flash (3MB APP/9.9MB FATFS)*, USB CDC on boot: enabled.

```powershell
arduino-cli compile --upload -p COM4 --fqbn "esp32:esp32:esp32s3:PSRAM=opi,FlashSize=16M,PartitionScheme=app3M_fat9M_16MB,CDCOnBoot=cdc" --build-property "compiler.optimization_flags=-O2" esp32cam
```

**TensorFlowLite_ESP32 1.0.0 + GCC 14 (esp32 core 3.x) needs 4 small patches** in the library folder:
- delete `src/screen` and `src/bus` (LCD drivers, not used, don't compile);
- `src/third_party/flatbuffers/stl_emulation.h`: remove `span::operator=` (it assigns const members);
- `src/tensorflow/lite/micro/compatibility.h`: make `TF_LITE_REMOVE_VIRTUAL_DELETE` start with `public:`;
- `src/tensorflow/lite/micro/micro_error_reporter.cpp`: replace the placement-new with a `static MicroErrorReporter`.

If the board is silent after an upload, unplug and replug it (it can stay in download mode).

USB commands (115200): `S` frame · `T` TinyML + frame · `I` model input · `W<ssid>\t<pass>\n` save WiFi · `g r b y o` LED colour.
WiFi: `:81/stream` MJPEG video · `:82/tiny` TinyML JSON · `:82/set?mode=&led=` · `:82/wifi?ssid=&pass=`.

## Train the models (optional — trained models are included)

Datasets (not in the repo): [PlantDoc](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) detection set → `plantdoc_det/`,
PlantDoc classification set → `train/` and `test/`, your own photos → `my dataset/`.

```powershell
# YOLO detector (GPU)
env\Scripts\python detect\convert_plantdoc.py
env\Scripts\python detect\train_yolo.py          # → detect\runs\plantdoc\weights\best.pt → copy to server\detector.pt

# TinyML model (CPU, separate TensorFlow environment)
python -m venv tfenv; tfenv\Scripts\pip install -r tinyml\requirements.txt
env\Scripts\python tinyml\build_dataset.py
tfenv\Scripts\python tinyml\train_tiny.py         # → esp32cam\leaf_model.cpp/.h + tinyml\leaf_tiny_int8.tflite
```

Your own houseplant photos: `detect/owl_boxes.py` (auto boxes with OWLv2) → `detect/label_mydata.py` →
`detect/build_combined.py` → `detect/train_combined.py` (adds healthy / damaged / dry leaf classes; trained, not yet used by the server).

### Small CNN experiment (branch `small-cnn`, not on the board yet)

A 4-class model (no leaf / healthy / sick / dry) for the pothos demo leaves, comparing a small custom CNN
(37.9 K params, 63 KB int8, should fit the ESP32-S3's fast internal RAM) with MobileNetV2-0.35 (415 K params, 610 KB).

```powershell
env\Scripts\python tinyml\build_demo.py            # → tinyml\data_demo\ (needs the 11 photos in "Project demo leafs\")
tfenv\Scripts\python tinyml\train_demo.py small A  # arch: small | mnv2 ; fold: A | B (half the demo photos held out) | all
```

Results in `tinyml/demo_models/*.json`:

| Model | Unseen demo photos right (A + B) | General val acc (int8) |
|---|---|---|
| small | 7 / 11 (all sick + dry right, all 4 healthy called sick) | 86 % / 84 % |
| small, `BASE_CAP` | 5 / 11 | 79 % / 83 % |
| MobileNetV2 | 4 / 11 | 86 % / 90 % |

`small_all_int8.tflite` (trained on all 11 photos) is the demo model: 10 / 11, but on photos it was trained on, so not an
unseen-leaf score. The val set has only 1 "dry" image, so macro F1 is not reliable. More photos per class, ideally from the
ESP32 camera, are the main next step. `train_small.py` (same small CNN on the 3-class data) is written but not run yet.

## Team

- [@fahim-islam15](https://github.com/fahim-islam15)
- [@abrarnabilkh1234-netizen](https://github.com/abrarnabilkh1234-netizen) (Abrar Nabil)
- [@Adnan-Abid-Mahim](https://github.com/Adnan-Abid-Mahim) (Adnan Abid Mahim)
- [@Jihan-26](https://github.com/Jihan-26)
- [@mdsadikurislam59](https://github.com/mdsadikurislam59)

## License

Code: [MIT](LICENSE). The trained models were made from the
[PlantDoc dataset](https://github.com/pratikkayal/PlantDoc-Object-Detection-Dataset) (CC BY 4.0, Singh et al. 2020),
starting from Ultralytics YOLOv8 (AGPL-3.0) and Keras MobileNetV2 ImageNet weights — check those licenses before commercial use.

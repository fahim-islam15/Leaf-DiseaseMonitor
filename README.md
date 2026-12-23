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
  servo.h           pan-tilt servos (smooth moves, angle limits)
  leaf_model.*      the int8 model as C arrays (made by tinyml/train_tiny.py)
  secrets.example.h copy to secrets.h and fill in your WiFi / server / API key
server/     FastAPI server + dashboard
  app.py            camera relay, modes, API, history
  predictor.py      YOLOv8 leaf detector (GPU → CPU fallback)
  framer.py         pan-tilt auto-framing: find the plant, centre it, lock, detect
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

## Pan-tilt mount (2 servos)

Two hobby servos (SG90 or MG90S) on a 2-axis pan-tilt bracket point the camera. With **🎯 Auto-frame plant** on,
the server finds the whole plant in the picture (all green / yellow-green leaf area plus the detector's leaf boxes),
turns the camera until the plant is in the middle, then **locks** (stops moving) and runs one detection on the plant area.
That detection appears in the photo history as `pan-tilt <pan>/<tilt>`. If the plant moves clearly off centre, the camera
follows it again; if no plant is in view, it searches a grid of positions.

| Servo wire | Connect to |
|---|---|
| Pan signal (orange/yellow) | **GPIO 14** |
| Tilt signal | **GPIO 21** |
| Both red (+5 V) | a **separate 5 V supply, at least 2 A** |
| Both brown/black (GND) | that supply's GND **and** a GND pin of the ESP32 (shared ground) |

Don't power the servos from the ESP32's 5 V pin or USB: a moving servo pulls up to ~0.7 A and the board resets or the
camera picture breaks up. The pins, angle limits and speed are at the top of `esp32cam/servo.h`.

First time: press **▶** on the dashboard. If the picture turns left, press **Invert pan**; do the same with **▲** and
**Invert tilt**. Point the camera at the plant by hand and press **Set this as home**. These settings are saved in
`server/servo.json`. The servos can only point the camera, not zoom: if the dashboard says the plant is too small or too big,
move the mount closer or farther.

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

USB commands (115200): `S` frame · `T` TinyML + frame · `I` model input · `W<ssid>\t<pass>\n` save WiFi · `g r b y o` LED colour · `P<pan> <tilt>\n` servos.
WiFi: `:81/stream` MJPEG video · `:82/tiny` TinyML JSON · `:82/set?mode=&led=` · `:82/wifi?ssid=&pass=` · `:82/servo?pan=&tilt=`.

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

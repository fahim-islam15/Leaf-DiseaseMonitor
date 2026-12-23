# 🌿 Leaf Disease Monitor — ESP32-S3 camera + GPU + TinyML

An ESP32-S3-CAM looks at a plant and finds diseased leaves in two ways:

| | 🖥 Laptop GPU | 🔌 ESP32 TinyML |
|---|---|---|
| Model | leaf detector (YOLOv8s, PlantDoc + houseplant photos) + pothos small CNN per leaf | pothos small CNN |
| Runs on | NVIDIA GPU (CUDA), or CPU | the ESP32-S3 chip (TensorFlow Lite Micro) |
| Size | 11.1 M params · 22.5 MB + 38 K params · 65 KB | 38 K params · 65 KB int8 |
| Output | a box on every leaf, each leaf healthy / sick / dry, plant health % | no leaf / healthy / sick / dry (centre of view) |
| Accuracy | 6 of ~11 leaves boxed on a real frame (old PlantDoc-only: 3) | 7 of 11 unseen pothos photos (often calls healthy leaves sick) |
| Needs | laptop | nothing — the RGB LED shows the answer |

The plant in this project is a pothos, which the PlantDoc models never saw, so leaf health comes from a small CNN
trained on 11 photos of it (`tinyml/train_demo.py`, branch `small-cnn`). It is the weak point: more photos of
healthy / sick / dry leaves taken with this camera would make it much better.

The web dashboard shows live video with a box on every leaf and the crosshair, the plant's health, each leaf's
condition with care tips, the pan-tilt controls and a live side-by-side comparison of both engines. Switch between
**Laptop GPU / ESP32 TinyML / Both**, and between **USB / WiFi** for the camera link.

**Laptop GPU:** every leaf of the pothos boxed and judged (here 6 healthy, 1 not sure → plant 100 % healthy)
![Dashboard, Laptop GPU: every leaf boxed with its health, plant health ring, leaf list](docs/img/dashboard.jpg)

**ESP32 TinyML** mode, same plant
![Dashboard, ESP32 TinyML mode](docs/img/dashboard_esp32.jpg)

## How it works

![Block diagram: ESP32-S3 with camera, PCA9685 and servos, on-chip tracking and TinyML; laptop with frame relay, plant tracker, leaf finder + health, API and web page](docs/block_diagram.svg)

📄 **Clickable block diagrams** (7 diagrams: whole system, ESP32 firmware, pan-tilt tracking, TinyML on the chip,
leaf disease on the laptop, server + web page, training; click a block to see its code):
[open the interactive page](https://htmlpreview.github.io/?https://github.com/fahim-islam15/Leaf-DiseaseMonitor/blob/main/docs/system_diagram.html)
· or open [`docs/system_diagram.html`](docs/system_diagram.html) locally in a browser.

## Folders

```
esp32cam/   ESP32-S3 firmware (Arduino): camera, USB + WiFi, TinyML, LEDs
  esp32cam.ino      main sketch
  tiny.h            TinyML: decode → 96×96 → int8 → model → LED
  servo.h           pan-tilt servos on a PCA9685 board (smooth moves, angle limits)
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
docs/       system_diagram.html (interactive block diagrams), block_diagram.svg, pca9685_wiring.svg, screenshots
my_photos/  a few sample leaf photos for testing uploads
```

## Hardware

- ESP32-S3-CAM **N16R8** (16 MB flash, 8 MB OPI PSRAM), camera pins = ESP32-S3-EYE layout
- RGB LED on GPIO48 (green healthy · red diseased · blue no leaf · yellow unsure), LED on GPIO2 blinks per inference
- WiFi must be **2.4 GHz**

## Pan-tilt mount (2 servos)

Two hobby servos (SG90 or MG90S) on a 2-axis pan-tilt bracket point the camera, driven by a **PCA9685** 16-channel
servo board over I2C. With **🎯 Track plant** on, the camera runs this cycle (laptop CPU or the ESP32 by itself):

1. **find** the plant (a leaf-colour table trained on reference photos of the plant, `server/train_leaf_colour.py`),
2. **track**: turn until the crosshair is on the middle of the leaves (disease detection is paused while it turns),
3. **lock**: the servos stop, disease detection runs (live, plus one saved photo `pan-tilt <pan>/<tilt>`),
4. if the plant **moves** away from where it was at the lock, track again → lock → detect again.

It learns the servo directions by itself (a turn that does not bring the plant closer, twice in a row, flips that
servo) and warns if a servo does not move the picture at all. **🧭 Auto-calibrate** measures both directions directly.
If no plant is in view it searches around the home angle (pan 75°, tilt 60°). Tuning is in `DEFAULTS` at the top of
`server/framer.py` and the constants at the top of `esp32cam/track.h`. `wokwi/` simulates the two servos in Wokwi.

![PCA9685 wiring](docs/pca9685_wiring.svg)

| PCA9685 pin | Connect to |
|---|---|
| SDA | ESP32 **GPIO 41** |
| SCL | ESP32 **GPIO 42** |
| VCC (logic) | ESP32 **3.3 V** |
| GND | ESP32 **GND** |
| OE, V+ (6-pin header) | leave unconnected |
| V+ / GND screw terminal | a **separate 5 V supply, at least 2 A** (its GND is shared with the ESP32 through the PCA9685) |
| Channel **0** (3-pin column) | **pan** servo (brown = GND, red = V+, orange = PWM) |
| Channel **1** | **tilt** servo |

Don't power the servos from the ESP32's 5 V pin or USB: a moving servo pulls up to ~0.7 A and the board resets or the
camera picture breaks up. Pan turns 20–160°, tilt the full 0–180°. The perfect angle for the mount (pan 75°, tilt 60°) is home (⌂) and where the servos start after a reboot. Address 0x40
(no jumpers soldered). The pins, channels, angle limits and speed are at the top of `esp32cam/servo.h` (keep
`pan_range` / `tilt_range` in `server/framer.py` the same). On boot the board prints `Servo ready: PCA9685 ...`, or
`no PCA9685` (it keeps looking every 5 s, so you can plug it in later); `:82/servo` shows `"ok":1` once it is found.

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

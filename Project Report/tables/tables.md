# Report tables (our project)

Each table matches one table in the reference report (Group 7, "Hybrid Edge–Server Vision…").
The numbers come from `../data/` and from measurements in the repo. Anything still to be measured is marked **TODO**.

## Table I: Implementation platform  (reference Table I)

| Item | Specification and role |
|---|---|
| Edge MCU | ESP32-S3 N16R8, 240 MHz, 16 MB flash, 8 MB PSRAM (OPI) |
| Image sensor | OV2640, VGA JPEG frames |
| Pan-tilt | PCA9685 16-channel servo driver (I2C, SDA 41 / SCL 42, 0x40, 50 Hz); pan servo on channel 0 (20–160°), tilt servo on channel 1 (0–180°); home pan 75° / tilt 60° |
| Host | Windows 11 laptop, NVIDIA GeForce RTX 4060 Laptop GPU (8 GB) |
| Firmware | Arduino esp32 core 3.3.x (arduino-cli), TensorFlowLite_ESP32 1.0.0 (TFLM) |
| Training | TensorFlow/Keras (TinyML), Ultralytics 8.4 + PyTorch 2.11 CUDA (YOLO) |
| Server | FastAPI + uvicorn, YOLO on the GPU, pothos CNN (ai-edge-litert), CPU tracker |
| Display | Browser dashboard (live frame, crosshair, leaf boxes, plant health %), on-board RGB LED |
| Transport | WiFi HTTP (`:80` capture, `:82` servo/track/tiny) and USB serial (framed JPEG + text lines) |
| Simulation | Wokwi: ESP32-S3 + 2 servos (`../simulation/wokwi`) |

## Table II: Dataset composition  (reference Table II)

| Model | Classes | Train | Val. | Test |
|---|---|---|---|---|
| YOLO leaf detector, PlantDoc | 29 leaf classes | 2,334 images | 236 images | n/a |
| YOLO leaf detector, combined (PlantDoc + houseplant photos) | as above | **TODO** (folder not on disk) | **TODO** | n/a |
| Old TinyML (MobileNetV2 0.35) | 3 (no leaf / healthy / diseased) | **TODO** | 788 | n/a |
| Pothos small CNN | 4 (no leaf / healthy / sick / dry) | **TODO** | 790 | 11 own photos (55 leaf crops) |
| Leaf-colour LUT for tracking | leaf vs. not-leaf | 8 reference photos + no-plant ESP32 frames | leave-one-out | n/a |

## Table III: YOLO validation performance  (reference Table III)

Best epoch from `detect/runs/*/results.csv` (copied to `../data/`).

| Metric | PlantDoc (YOLOv8s) | Combined (in use: `server/leaf_detector.pt`) |
|---|---|---|
| Precision | 54.0 % | 64.7 % |
| Recall | 66.2 % | 56.7 % |
| mAP@0.50 | 63.9 % | 63.3 % |
| mAP@0.50:0.95 | 50.5 % | 49.3 % |
| Best epoch / epochs run | 28 / 48 | 11 / 26 |
| Image size, batch | 640, 16 | 640, 16 |
| Checkpoint | 22 MB | 22 MB |
| Live per-leaf result on a real pothos frame | 3 leaves found | 6 leaves found, 0 on empty-room frames |

## Table IV: Embedded CNN results  (reference Table IV)

| Metric | Old TinyML (MobileNetV2 0.35) | Pothos small CNN (on the ESP32 now) |
|---|---|---|
| Classes | 3 | 4 |
| Input | 96² × 3 | 96² × 3 |
| Parameters | 414,051 | 37,860 |
| INT8 model (KB) | 609 | 63.4 |
| FP32 val. accuracy | 92.0 % | n/a |
| INT8 val. accuracy | 92.5 % | 86.5 % |
| INT8 val. macro F1 | n/a | 0.729 |
| Own pothos photos (unseen fold, crops) | n/a | 64.0 % (fold A), 76.7 % (fold B) |
| Own pothos photos (final model, seen in training) | n/a | 10/11 photos, 94.6 % crops |
| ESP32 vs laptop output | n/a | within 1 % |

The unseen-photo comparison across architectures (`../figures/fig06_accuracy.png`):

| Model | Val. INT8 | Unseen pothos crops | Size |
|---|---|---|---|
| Small CNN fold A | 85.8 % | 64.0 % | 63 KB |
| Small CNN fold B | 84.4 % | 76.7 % | 63 KB |
| MobileNetV2 fold A | 86.1 % | 24.0 % | 610 KB |
| MobileNetV2 fold B | 90.2 % | 40.0 % | 610 KB |

## Table V: Measured timing  (reference Table V)

| Operation | Latency |
|---|---|
| ESP32 JPEG decode (1/4 scale) + crop | ~0.56 s |
| ESP32 pothos CNN invoke | ~1.7 s |
| ESP32 full TinyML check (new model) | ~2.3 s (old MobileNetV2: ~5 s) |
| Servo speed (smooth move) | 150 °/s |
| Tracker settle after a move | 0.12 s |
| GPU per-leaf predict (YOLO 640 + 1024 + CNN per leaf), live | **TODO**: measure median / p95 |
| CPU tracker step | **TODO**: measure |

## Table VI (new, not in the reference): Pan-tilt tracking settings

| Setting | Value | Meaning |
|---|---|---|
| Gain | 0.45 | fraction of the error turned per step |
| Dead band | 0.04 of frame | crosshair this close to the leaf middle → lock |
| Hold | 0.08 of frame | plant must move this far from the lock point (2 checks) to re-track |
| Min step | 0.6° | smaller moves are skipped |
| Direction learning | 2 failed turns flip an axis; >2 flips with no success marks it stuck | |
| Aim accuracy | median 5.5 % of frame (trained leaf-colour LUT) vs 12.8 % (old rule) | leave-one-out on 8 reference photos |

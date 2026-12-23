# Project Report: Leaf Disease Monitor with Pan-Tilt Tracking

Everything the project report needs, in one place: figures, tables, diagrams, screenshots, simulation and raw metrics.
It follows the structure of the reference report, `reference/MICRO PROJECT REPORT GROUP 7.pdf` ("Hybrid Edge–Server Vision for Electronic Inventory and Circuit Inspection Using TinyML and YOLO"). Each of its figures and tables has a counterpart here, built from **our** project.

To regenerate every figure after a number changes, run this from the repo root:

```
env/Scripts/python.exe "Project Report/make_diagrams.py"   # figures 1-5 (block diagrams)
env/Scripts/python.exe "Project Report/make_figures.py"    # figures 6-12 (charts)
```

## Folder map

| Folder | Contents |
|---|---|
| `figures/` | Report figures (PNG, 200+ dpi): diagrams from `make_diagrams.py`, charts from `make_figures.py` |
| `tables/tables.md` | Tables I–VI, ready to copy into the report |
| `screenshots/` | `dashboard.jpg`: the README screenshot on GitHub (tomato late blight, 6 leaves boxed) |
| `diagrams/` | Block diagram (SVG), PCA9685 wiring (SVG), interactive 7-tab system diagram (HTML) |
| `simulation/` | Wokwi project (ESP32-S3 + 2 servos) and how to run it |
| `data/` | Raw metrics: model JSONs, YOLO `results.csv` |
| `reference/` | The reference report, its extracted text and figures (local only, not in git) |

## Reference report → our project

| Reference item | What it shows there | Our counterpart |
|---|---|---|
| Fig. 1: hybrid architecture | ESP32 TinyML + laptop YOLO, one camera | `figures/fig01_architecture.png` (adds the pan-tilt loop: tracker → PCA9685 → servos). Also `diagrams/block_diagram.svg` |
| Fig. 2: CNN configurations | grayscale vs RGB CNN | `figures/fig02_cnn_configs.png`: old MobileNetV2 (414k params) vs pothos small CNN (37.9k params) |
| Fig. 3: YOLO process | resize → features → boxes → NMS | `figures/fig03_leaf_pipeline.png`: YOLO 640+1024 → NMS → leaf-colour check → pothos CNN per leaf → plant health % |
| Fig. 4: Wokwi simulation | OLED + buttons + LEDs | `figures/fig05_wokwi_circuit.png` + `simulation/wokwi/`. For the report, also take a screenshot of the running Wokwi page (see `simulation/HOW_TO_RUN.md`) |
| Fig. 5: FP32 vs INT8 accuracy | two CNNs | `figures/fig06_accuracy.png`: validation vs **unseen own-plant photos** for 4 models (shows why we chose the small CNN) |
| Figs. 6–7: confusion matrices | two CNNs | `figures/fig07_confusion_pothos_val.png`, `fig08_confusion_pothos_crops.png`, `fig09_confusion_old_tinyml.png` |
| Fig. 8: YOLO dashboard, several objects | live boxes | `screenshots/dashboard.jpg` (6 leaves boxed, 2 with late blight and 4 not sure, plant health %, care tips) |
| Fig. 9: device timing breakdown | decode vs preprocessing vs invoke | `figures/fig10_esp32_timing.png` (decode 0.56 s + CNN 1.7 s) |
| Fig. 10: single-object detection | sonar sensor | `screenshots/dashboard.jpg` crop, or a new screenshot with one leaf |
| Fig. 11: embedded live checks | TinyML on device | **TODO**: take a screenshot of the dashboard in ESP32 TinyML mode |
| Fig. 12: wrong prediction example | honest failure case | **TODO**: screenshot of a healthy leaf labelled "sick" (known weakness, see Discussion) |
| Table I: platform | hardware + software | `tables/tables.md` Table I |
| Table II: dataset | class counts | Table II (some train counts still TODO) |
| Table III: YOLO metrics | P / R / mAP | Table III + `figures/fig11_yolo_training.png` |
| Table IV: embedded CNN | params, size, accuracy | Table IV |
| Table V: timing | latency boundaries | Table V (GPU live timing still TODO) |
| (none) | n/a | **New, ours only:** `figures/fig04_tracking_cycle.png`, `figures/fig12_aim_accuracy.png`, Table VI (tracking settings), `diagrams/pca9685_wiring.svg` |

## Suggested report outline (same sections as the reference)

1. **Abstract**: ESP32-S3 + OV2640 leaf monitor. Two pan-tilt servos find the plant and lock the crosshair on the middle of the leaves. The laptop GPU boxes every leaf (YOLO) and judges it healthy / sick / dry (pothos small CNN), giving a plant health %. The same small CNN runs on the ESP32 as INT8 TinyML (63 KB, ~2.3 s).
2. **Introduction**: manual plant checks are slow. The camera must keep the plant in view, which is why we track first and then detect.
3. **Related work**: reuse the reference's YOLO, MobileNetV2, TFLM, quantization and MLPerf Tiny citations. Add PlantDoc (Singh et al., 2020) and visual servoing / pan-tilt tracking.
4. **Methodology**: Fig 1, Table I, Fig 4 (tracking cycle) with Table VI, leaf-colour LUT, Fig 3, Fig 2, quantization equation r = s(q − z) (in 1.0 / −128, out 1/256 / −128), Wokwi Fig 5.
5. **Results**: Table III + Fig 11, Table IV + Figs 6–9, Fig 12 (aim accuracy), Table V + Fig 10, screenshots.
6. **Discussion**:
   - Validation accuracy fell apart on our own plant (MobileNetV2 24–40 %), which is why we chose the small CNN.
   - The pothos CNN was trained on 11 photos and over-calls "sick".
   - Servos need their own 5 V supply.
   - The real-mount pan axis still needs Auto-calibrate.
   - Power was not measured.
7. **Conclusion**.

## Still to capture for the report

- A screenshot of the dashboard while **locked** (green aim marker, "🔒 Locked on the plant").
- A screenshot of the Wokwi simulation running.
- A photo of the real pan-tilt mount with the PCA9685.
- GPU live timing (median / p95) and a wrong-prediction example (reference Fig. 12 style).

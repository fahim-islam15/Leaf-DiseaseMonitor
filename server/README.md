---
title: Leaf Disease Monitor
emoji: 🍅
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

Leaf + disease detector (YOLOv8s, PlantDoc, 29 classes) for ESP32-S3 camera uploads, with a live dashboard at `/show`.

- `POST /predict` raw JPEG body, headers `X-API-Key`, `X-Device-Id` → `{label, confidence, top3, leaves}`
- `GET /config` / `POST /config` device settings · `GET /api/state` dashboard data

Set the `API_KEY` secret in the Space settings. On a Space there is no GPU, so `detector.onnx` runs on the CPU.

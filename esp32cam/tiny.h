// TinyML on the ESP32-S3: the pothos small CNN (96x96, int8) says no_leaf / healthy / sick / dry from the camera frame.
// RGB LED (GPIO48) shows the answer (green healthy, red sick, orange dry, blue no leaf, yellow unsure),
// LED on GPIO2 blinks on every inference.
#pragma once
#include <TensorFlowLite_ESP32.h>
#include "tensorflow/lite/micro/all_ops_resolver.h"
#include "tensorflow/lite/micro/micro_error_reporter.h"
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/schema/schema_generated.h"
#include "img_converters.h"
#include "leaf_model.h"

#define RGB_PIN 48
#define BLINK_PIN 2
const int TINY_N = 4;
const char *TINY_CLASSES[TINY_N] = {"no_leaf", "healthy", "sick", "dry"};
const int TINY_S = 96;
const size_t ARENA_SIZE = 600 * 1024;

tflite::MicroInterpreter *tinyNet = nullptr;
uint8_t *rgb565 = nullptr;
bool tinyArenaInternal = false;
size_t tinyArenaBytes = 0;
struct TinyResult { int cls = -1; float p[TINY_N] = {0, 0, 0, 0}; uint32_t msDecode = 0, msInfer = 0, at = 0; } tinyLast;

bool tinyInit() {
  pinMode(BLINK_PIN, OUTPUT);
  rgbLedWrite(RGB_PIN, 0, 0, 0);
  static tflite::MicroErrorReporter reporter;
  static tflite::AllOpsResolver resolver;
  const tflite::Model *model = tflite::GetModel(leaf_model);
  rgb565 = (uint8_t *)heap_caps_malloc(400 * 300 * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  uint8_t *big = (uint8_t *)heap_caps_malloc(ARENA_SIZE, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!big || !rgb565) { Serial.println("TinyML: no PSRAM for the model"); return false; }
  // measure the arena in PSRAM, then move it to fast internal RAM if it fits (PSRAM is ~5-10x slower)
  auto *probe = new tflite::MicroInterpreter(model, resolver, big, ARENA_SIZE, &reporter);
  if (probe->AllocateTensors() != kTfLiteOk) { Serial.println("TinyML: AllocateTensors failed"); return false; }
  size_t need = probe->arena_used_bytes() + 4096;
  size_t freeInt = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
  uint8_t *fast = freeInt > need + 48 * 1024 ?  /* keep ~48 KB for WiFi packets + camera */ (uint8_t *)heap_caps_malloc(need, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT) : nullptr;
  tinyNet = probe;
  if (fast) {
    auto *net = new tflite::MicroInterpreter(model, resolver, fast, need, &reporter);
    if (net->AllocateTensors() == kTfLiteOk) tinyNet = net; else heap_caps_free(fast);
  }
  tinyArenaInternal = tinyNet != probe;
  tinyArenaBytes = need;
  Serial.printf("TinyML ready: model %u bytes, arena %u bytes in %s RAM (internal free was %u)\n", leaf_model_len,
                (unsigned)need, tinyArenaInternal ? "internal" : "PSRAM", (unsigned)freeInt);
  return true;
}

void tinyLed(int cls, float conf) {  // green healthy, red sick, orange dry, blue no leaf, yellow unsure
  if (cls < 0) rgbLedWrite(RGB_PIN, 0, 0, 0);
  else if (conf < 0.6) rgbLedWrite(RGB_PIN, 30, 20, 0);
  else if (cls == 1) rgbLedWrite(RGB_PIN, 0, 40, 0);
  else if (cls == 2) rgbLedWrite(RGB_PIN, 40, 0, 0);
  else if (cls == 3) rgbLedWrite(RGB_PIN, 40, 12, 0);
  else rgbLedWrite(RGB_PIN, 0, 0, 30);
}

// JPEG frame -> 1/4 size RGB565 (1/8 for big frames) -> centre square of 69 % of the short side resized to 96x96
// (the same view the model was tested on: a centred square of 80 % -> 112 px -> centre 96 px) -> int8 -> the model
bool tinyRun(camera_fb_t *fb) {
  if (!tinyNet) return false;
  digitalWrite(BLINK_PIN, HIGH);
  uint32_t t0 = millis();
  bool quarter = (fb->width / 4) * (fb->height / 4) <= 400 * 300;  // 1/4 keeps more leaf detail (XGA -> 256x192)
  int w = fb->width / (quarter ? 4 : 8), h = fb->height / (quarter ? 4 : 8);
  if (w * h > 400 * 300 || !jpg2rgb565(fb->buf, fb->len, rgb565, quarter ? JPG_SCALE_4X : JPG_SCALE_8X)) { digitalWrite(BLINK_PIN, LOW); return false; }
  int side = min(w, h) * 69 / 100, x0 = (w - side) / 2, y0 = (h - side) / 2;
  int8_t *in = tinyNet->input(0)->data.int8;
  for (int y = 0; y < TINY_S; y++)
    for (int x = 0; x < TINY_S; x++) {
      const uint8_t *px = rgb565 + 2 * ((y0 + y * side / TINY_S) * w + x0 + x * side / TINY_S);
      uint16_t c = (px[1] << 8) | px[0];  // little-endian RGB565 from the JPEG decoder (checked with USB 'C': the
                                          // big-endian read gave wrong colours, e.g. mean 122/124/113 vs real 80/85/82)
      float rgb[3] = {float((c >> 11) << 3), float(((c >> 5) & 63) << 2), float((c & 31) << 3)};
      for (int k = 0; k < 3; k++) *in++ = (int8_t)constrain(lroundf(rgb[k] / LEAF_IN_SCALE) + LEAF_IN_ZERO, -128, 127);
    }
  uint32_t t1 = millis();
  bool ok = tinyNet->Invoke() == kTfLiteOk;
  uint32_t t2 = millis();
  digitalWrite(BLINK_PIN, LOW);
  if (!ok) return false;
  int8_t *out = tinyNet->output(0)->data.int8;
  tinyLast.cls = 0;
  for (int k = 0; k < TINY_N; k++) {
    tinyLast.p[k] = (out[k] - LEAF_OUT_ZERO) * LEAF_OUT_SCALE;
    if (tinyLast.p[k] > tinyLast.p[tinyLast.cls]) tinyLast.cls = k;
  }
  tinyLast.msDecode = t1 - t0;
  tinyLast.msInfer = t2 - t1;
  tinyLast.at = millis();
  tinyLed(tinyLast.cls, tinyLast.p[tinyLast.cls]);
  return true;
}

// what the model saw, for the web page: "INPUT 27648\n" + 96x96x3 RGB bytes
void tinySendInput() {
  if (!tinyNet) return;
  int8_t *in = tinyNet->input(0)->data.int8;
  Serial.printf("INPUT %d\n", TINY_S * TINY_S * 3);
  static uint8_t row[TINY_S * 3];
  for (int y = 0; y < TINY_S; y++) {
    for (int i = 0; i < TINY_S * 3; i++) row[i] = constrain(lroundf((in[y * TINY_S * 3 + i] - LEAF_IN_ZERO) * LEAF_IN_SCALE), 0, 255);
    Serial.write(row, sizeof(row));
  }
  Serial.flush();
}

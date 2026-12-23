// 2-axis pan-tilt mount: two hobby servos (SG90 / MG90S) that point the camera.
// The laptop server finds the plant in the picture and sends angles; this file only moves the servos smoothly.
//   USB:  "P<pan> <tilt>\n"  (degrees)   -> board answers "SERVO <pan> <tilt>"
//   WiFi: GET :82/servo?pan=&tilt=       -> {"pan":..,"tilt":..}
// Uses LEDC timer 1 / channels 2-3 through ESP-IDF directly. Do NOT use ledcAttach() or a Servo library here:
// they don't know the camera already uses LEDC timer 0 for its clock (XCLK), would reconfigure it to 50 Hz,
// and the camera would stop.
#pragma once
#include "driver/ledc.h"

#define PAN_PIN   14     // free pins on this board: 1, 3, 14, 21, 38-42, 47 (not 4-13, 15-18: camera; 35-37: PSRAM)
#define TILT_PIN  21
#define PAN_MIN   10.0f  // limits so the mount never pushes against its end stops / cables
#define PAN_MAX   170.0f
#define TILT_MIN  30.0f
#define TILT_MAX  150.0f
#define SERVO_DEG_PER_S 90.0f   // top speed: slow enough that the picture doesn't shake
#define SERVO_US_0   500        // pulse width at 0 deg and 180 deg (SG90: about 500-2400 us)
#define SERVO_US_180 2400

float panNow = 90, tiltNow = 90, panGoal = 90, tiltGoal = 90;
bool servoOk = false;
unsigned long servoT = 0;

static void servoWrite(ledc_channel_t ch, float deg) {
  float us = SERVO_US_0 + (SERVO_US_180 - SERVO_US_0) * deg / 180.0f;
  ledc_set_duty(LEDC_LOW_SPEED_MODE, ch, (uint32_t)(us * 16384.0f / 20000.0f));  // 14 bit, 20 ms period
  ledc_update_duty(LEDC_LOW_SPEED_MODE, ch);
}

void servoInit() {
  ledc_timer_config_t t = {};
  t.speed_mode = LEDC_LOW_SPEED_MODE;
  t.duty_resolution = LEDC_TIMER_14_BIT;
  t.timer_num = LEDC_TIMER_1;  // timer 0 = camera XCLK
  t.freq_hz = 50;
  t.clk_cfg = LEDC_AUTO_CLK;
  if (ledc_timer_config(&t) != ESP_OK) { Serial.println("Servo: timer setup failed"); return; }
  const int pins[2] = {PAN_PIN, TILT_PIN};
  for (int i = 0; i < 2; i++) {
    ledc_channel_config_t c = {};
    c.gpio_num = pins[i];
    c.speed_mode = LEDC_LOW_SPEED_MODE;
    c.channel = (ledc_channel_t)(LEDC_CHANNEL_2 + i);  // channel 0 = camera
    c.timer_sel = LEDC_TIMER_1;
    c.duty = 0;
    if (ledc_channel_config(&c) != ESP_OK) { Serial.println("Servo: channel setup failed"); return; }
  }
  servoOk = true;
  servoWrite(LEDC_CHANNEL_2, panNow);
  servoWrite(LEDC_CHANNEL_3, tiltNow);
  servoT = millis();
  Serial.printf("Servo ready: pan GPIO%d, tilt GPIO%d, centre %.0f/%.0f\n", PAN_PIN, TILT_PIN, panNow, tiltNow);
}

void servoGoto(float pan, float tilt) {
  panGoal = constrain(pan, PAN_MIN, PAN_MAX);
  tiltGoal = constrain(tilt, TILT_MIN, TILT_MAX);
}

bool servoMoving() { return fabsf(panNow - panGoal) > 0.05f || fabsf(tiltNow - tiltGoal) > 0.05f; }

static float stepTo(float now, float goal, float maxStep) {
  float d = goal - now;
  return fabsf(d) <= maxStep ? goal : now + (d > 0 ? maxStep : -maxStep);
}

void servoUpdate() {  // call often from loop(): moves both servos a little towards their goal
  if (!servoOk) return;
  unsigned long now = millis();
  float maxStep = SERVO_DEG_PER_S * (now - servoT) / 1000.0f;
  servoT = now;
  if (!servoMoving()) return;
  panNow = stepTo(panNow, panGoal, maxStep);
  tiltNow = stepTo(tiltNow, tiltGoal, maxStep);
  servoWrite(LEDC_CHANNEL_2, panNow);
  servoWrite(LEDC_CHANNEL_3, tiltNow);
}

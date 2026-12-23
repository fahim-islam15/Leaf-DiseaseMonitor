// 2-axis pan-tilt mount: two hobby servos (SG90 / MG90S) on a PCA9685 16-channel servo board.
// The laptop server finds the plant in the picture and sends angles; this file only moves the servos smoothly.
//   USB:  "P<pan> <tilt>\n"  (degrees)   -> board answers "SERVO <pan> <tilt>"
//   WiFi: GET :82/servo?pan=&tilt=       -> {"pan":..,"tilt":..,"ok":1 if the PCA9685 answers}
// Wiring: PCA9685 SDA -> GPIO 41, SCL -> GPIO 42, VCC -> 3.3 V, GND -> GND;
// pan servo on channel 0, tilt servo on channel 1; servo power (V+ screw terminal) from a separate 5 V / 2 A supply.
// I2C: this uses Wire = I2C port 0. The camera's sensor bus (SCCB) is on I2C port 1, so they don't clash.
#pragma once
#include <Wire.h>

#define PCA_SDA   41     // free pins on this board: 1, 3, 14, 21, 38-42, 47 (not 4-13, 15-18: camera; 35-37: PSRAM)
#define PCA_SCL   42
#define PCA_ADDR  0x40   // default address (A0-A5 jumpers open)
#define PAN_CH    0      // PCA9685 output channels
#define TILT_CH   1
#define PAN_MIN   20.0f  // pan: 20-160 deg (clear of the servo's end stops)
#define PAN_MAX   160.0f
#define HOME_PAN  75.0f  // the perfect angle (chosen on the real mount): where the servos start after a reboot
#define HOME_TILT 60.0f
#define TILT_MIN  0.0f   // tilt: the full servo range (check the camera can't hit the bracket)
#define TILT_MAX  180.0f
#define SERVO_DEG_PER_S 150.0f  // top speed (same as DEG_PER_S in server/framer.py)
#define SERVO_US_0   500        // pulse width at 0 deg and 180 deg (SG90: about 500-2400 us)
#define SERVO_US_180 2400

float panNow = HOME_PAN, tiltNow = HOME_TILT, panGoal = HOME_PAN, tiltGoal = HOME_TILT;
bool servoOk = false;          // true once the PCA9685 answered
unsigned long servoT = 0, servoRetry = 0;
uint8_t pcaAddr = PCA_ADDR;
int pcaSda = PCA_SDA, pcaScl = PCA_SCL;
char i2cSeen[96] = "not scanned";  // what the last bus scan found, e.g. "SDA 41 SCL 42: 0x40 0x70"

static bool pcaWrite(uint8_t reg, const uint8_t *data, uint8_t n) {
  Wire.beginTransmission(pcaAddr);
  Wire.write(reg);
  Wire.write(data, n);
  return Wire.endTransmission() == 0;
}
static bool pcaWrite8(uint8_t reg, uint8_t v) { return pcaWrite(reg, &v, 1); }

static bool servoWrite(uint8_t ch, float deg) {
  float us = SERVO_US_0 + (SERVO_US_180 - SERVO_US_0) * deg / 180.0f;
  uint16_t off = (uint16_t)(us * 4096.0f / 20000.0f + 0.5f);  // 12-bit count in a 20 ms (50 Hz) period
  uint8_t d[4] = {0, 0, (uint8_t)(off & 0xFF), (uint8_t)(off >> 8)};  // ON at 0, OFF at 'off'
  return pcaWrite(0x06 + 4 * ch, d, 4);
}

static bool pcaStart() {
  // 50 Hz: prescale = 25 MHz / (4096 * 50) - 1 = 121. The prescaler can only be set while asleep.
  if (!pcaWrite8(0x00, 0x10)) return false;  // MODE1: sleep
  pcaWrite8(0xFE, 121);                      // PRE_SCALE
  pcaWrite8(0x01, 0x04);                     // MODE2: totem-pole outputs (what servo boards expect)
  pcaWrite8(0x00, 0x20);                     // MODE1: wake, register auto-increment
  delay(1);
  pcaWrite8(0x00, 0xA0);                     // restart the PWM outputs
  return servoWrite(PAN_CH, panNow) && servoWrite(TILT_CH, tiltNow);
}

// Scan the I2C bus with SDA/SCL as wired, then swapped (a common wiring mix-up). Uses the first device at
// 0x40-0x7F (PCA9685 range; 0x70 is its "all call" address, so it is skipped). Fills i2cSeen for the log / JSON.
bool pcaFind() {
  const int pins[2][2] = {{PCA_SDA, PCA_SCL}, {PCA_SCL, PCA_SDA}};
  for (int k = 0; k < 2; k++) {
    Wire.end();
    Wire.begin(pins[k][0], pins[k][1], 100000);
    Wire.setTimeOut(5);
    int n = snprintf(i2cSeen, sizeof(i2cSeen), "SDA %d SCL %d:", pins[k][0], pins[k][1]);
    int found = -1, any = 0;
    for (uint8_t a = 0x08; a < 0x78; a++) {
      Wire.beginTransmission(a);
      if (Wire.endTransmission() == 0) {
        any++;
        if (n < (int)sizeof(i2cSeen) - 6) n += snprintf(i2cSeen + n, sizeof(i2cSeen) - n, " 0x%02X", a);
        if (found < 0 && a >= 0x40 && a != 0x70) found = a;
      }
    }
    if (found >= 0) {
      pcaAddr = found; pcaSda = pins[k][0]; pcaScl = pins[k][1];
      Wire.setClock(400000);
      return true;
    }
    if (any) return false;  // something answered, but not a PCA9685: report it instead of trying swapped pins
  }
  snprintf(i2cSeen, sizeof(i2cSeen), "nothing answers on GPIO %d/%d (tried both ways round)", PCA_SDA, PCA_SCL);
  return false;
}

void servoInit() {
  servoOk = pcaFind() && pcaStart();
  servoT = servoRetry = millis();
  if (servoOk)
    Serial.printf("Servo ready: PCA9685 0x%02X on SDA %d / SCL %d%s, pan ch%d, tilt ch%d, centre %.0f/%.0f\n",
                  pcaAddr, pcaSda, pcaScl, pcaSda != PCA_SDA ? " (SDA/SCL wires swapped, works anyway)" : "",
                  PAN_CH, TILT_CH, panNow, tiltNow);
  else
    Serial.printf("Servo: no PCA9685 (I2C scan: %s), will keep trying\n", i2cSeen);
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
  unsigned long now = millis();
  if (!servoOk) {  // board not plugged in (or lost power): look for it again every 5 s
    if (now - servoRetry > 10000) {
      servoRetry = now;
      if ((servoOk = pcaFind() && pcaStart()))
        Serial.printf("Servo: PCA9685 found at 0x%02X, SDA %d SCL %d\n", pcaAddr, pcaSda, pcaScl);
    }
    servoT = now;
    return;
  }
  float maxStep = SERVO_DEG_PER_S * (now - servoT) / 1000.0f;
  servoT = now;
  if (!servoMoving()) return;
  panNow = stepTo(panNow, panGoal, maxStep);
  tiltNow = stepTo(tiltNow, tiltGoal, maxStep);
  if (!servoWrite(PAN_CH, panNow) || !servoWrite(TILT_CH, tiltNow)) {
    servoOk = false;
    Serial.println("Servo: PCA9685 stopped answering");
  }
}

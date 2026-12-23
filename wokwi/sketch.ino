// Leaf Disease Monitor: the pan-tilt servos (ESP32-S3 + 2 servos), simulated in Wokwi.
// Same servo behaviour as the project firmware (esp32cam/servo.h): starts at the perfect angle (pan 75, tilt 60),
// pan 20-160 deg, tilt 0-180 deg, smooth moves at 150 deg/s, and the same USB command:
//   type  P<pan> <tilt>   in the serial monitor, e.g.  P100 45   -> board answers "SERVO <pan> <tilt>"
// On the real board the servos sit on a PCA9685 (SDA 41, SCL 42); Wokwi has no PCA9685, so here the servo
// signals come straight from GPIO 41 (pan) and GPIO 42 (tilt).

#define PAN_PIN   41
#define TILT_PIN  42
#define PAN_MIN   20.0f
#define PAN_MAX   160.0f
#define TILT_MIN  0.0f
#define TILT_MAX  180.0f
#define HOME_PAN  75.0f
#define HOME_TILT 60.0f
#define SERVO_DEG_PER_S 150.0f
#define SERVO_US_0   500
#define SERVO_US_180 2400

float panNow = HOME_PAN, tiltNow = HOME_TILT, panGoal = HOME_PAN, tiltGoal = HOME_TILT;
unsigned long servoT = 0;

void servoWrite(int pin, float deg) {
  float us = SERVO_US_0 + (SERVO_US_180 - SERVO_US_0) * deg / 180.0f;
  ledcWrite(pin, (uint32_t)(us * 16384.0f / 20000.0f));  // 14 bit, 20 ms (50 Hz)
}

void servoGoto(float pan, float tilt) {
  panGoal = constrain(pan, PAN_MIN, PAN_MAX);
  tiltGoal = constrain(tilt, TILT_MIN, TILT_MAX);
}

bool servoMoving() { return fabsf(panNow - panGoal) > 0.05f || fabsf(tiltNow - tiltGoal) > 0.05f; }

float stepTo(float now, float goal, float maxStep) {
  float d = goal - now;
  return fabsf(d) <= maxStep ? goal : now + (d > 0 ? maxStep : -maxStep);
}

void servoUpdate() {  // moves both servos a little towards their goal
  unsigned long now = millis();
  float maxStep = SERVO_DEG_PER_S * (now - servoT) / 1000.0f;
  servoT = now;
  if (!servoMoving()) return;
  panNow = stepTo(panNow, panGoal, maxStep);
  tiltNow = stepTo(tiltNow, tiltGoal, maxStep);
  servoWrite(PAN_PIN, panNow);
  servoWrite(TILT_PIN, tiltNow);
}

void setup() {
  Serial.begin(115200);
  ledcAttach(PAN_PIN, 50, 14);
  ledcAttach(TILT_PIN, 50, 14);
  servoWrite(PAN_PIN, panNow);
  servoWrite(TILT_PIN, tiltNow);
  servoT = millis();
  Serial.printf("Servo ready: pan GPIO%d, tilt GPIO%d, start %.0f/%.0f. Type P<pan> <tilt>, e.g. P100 45\n",
                PAN_PIN, TILT_PIN, panNow, tiltNow);
}

void loop() {
  servoUpdate();
  while (Serial.available()) {
    if (Serial.read() != 'P') continue;
    float pan = Serial.parseFloat(), tilt = Serial.parseFloat();
    Serial.readStringUntil('\n');
    servoGoto(pan, tilt);
    Serial.printf("SERVO %.1f %.1f\n", panGoal, tiltGoal);
  }
  delay(5);
}

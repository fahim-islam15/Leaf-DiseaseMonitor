# Wokwi simulation: ESP32-S3 + 2 servos

`wokwi/sketch.ino` and `wokwi/diagram.json` simulate the pan-tilt part of the firmware. Pan is on GPIO 41 and tilt on GPIO 42, with the same angle limits (pan 20–160°, tilt 0–180°), the same home position (75° / 60°) and the same 150 °/s smooth moves. The simulation drives the servos directly by PWM, because Wokwi has no PCA9685 part. The real board drives them through a PCA9685 on the same two pins.

## Run it

1. Open https://wokwi.com, choose **New project → ESP32-S3**.
2. Replace the `sketch.ino` text with `wokwi/sketch.ino`.
3. Open the `diagram.json` tab and replace it with `wokwi/diagram.json`.
4. Press **▶ Start**. The servos sweep to home (75 / 60).
5. In the Serial Monitor, type `P120 30` and press Enter. Both servos move smoothly to pan 120°, tilt 30°. Out-of-range values are clamped.

## For the report

Take a screenshot of the running simulation, with both servos and the Serial Monitor visible after a `P` command. Save it as `simulation/wokwi_screenshot.png`. It plays the same role as reference Fig. 4: a functional check of the output-control logic, not of the camera or the neural network.

// Leaf disease camera: ESP32-S3-CAM (ESP32-S3-EYE pin layout, OV2640/OV3660)
#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include "esp_camera.h"
#include "esp_http_server.h"
#include "tiny.h"
#include "servo.h"
#include <Preferences.h>

#include "secrets.h"  // WiFi names/passwords, server URL, API key (copy secrets.example.h to secrets.h)
#define DEVICE_ID   "cam-01"
#define FLASH_PIN   -1   // GPIO of an external flash LED (e.g. 47; 41 and 42 are the PCA9685 servo board), -1 = none. Not 4: it's a camera pin here.

// ESP32-S3-EYE / generic ESP32-S3-CAM camera pins
#define PWDN_GPIO_NUM  -1
#define RESET_GPIO_NUM -1
#define XCLK_GPIO_NUM  15
#define SIOD_GPIO_NUM  4
#define SIOC_GPIO_NUM  5
#define Y9_GPIO_NUM    16
#define Y8_GPIO_NUM    17
#define Y7_GPIO_NUM    18
#define Y6_GPIO_NUM    12
#define Y5_GPIO_NUM    10
#define Y4_GPIO_NUM    8
#define Y3_GPIO_NUM    9
#define Y2_GPIO_NUM    11
#define VSYNC_GPIO_NUM 6
#define HREF_GPIO_NUM  7
#define PCLK_GPIO_NUM  13

const unsigned long CONFIG_EVERY_MS = 10UL * 60 * 1000;
const bool USE_WIFI = String(WIFI_SSID) != "YOUR_WIFI_NAME";

int maxFrame = FRAMESIZE_VGA;  // largest frame the camera buffer was allocated for
int intervalS = 60;
float threshold = 0.6;
bool flash = false;
String frameSize = "VGA";
unsigned long lastShot = 0, lastConfig = 0;

framesize_t toFrameSize(const String &s) {
  if (s == "QVGA") return FRAMESIZE_QVGA;
  if (s == "SVGA") return FRAMESIZE_SVGA;
  if (s == "XGA") return FRAMESIZE_XGA;
  if (s == "SXGA") return FRAMESIZE_SXGA;
  if (s == "UXGA") return FRAMESIZE_UXGA;
  return FRAMESIZE_VGA;
}

// tiny JSON readers for the flat /config response
String jsonValue(const String &json, const char *key) {
  int i = json.indexOf(String("\"") + key + "\"");
  if (i < 0) return "";
  i = json.indexOf(':', i) + 1;
  while (json[i] == ' ' || json[i] == '"') i++;
  int j = i;
  while (j < (int)json.length() && json[j] != ',' && json[j] != '}' && json[j] != '"') j++;
  return json.substring(i, j);
}

bool begin(HTTPClient &http, WiFiClient *&client, const String &url) {
  if (url.startsWith("https")) {
    WiFiClientSecure *c = new WiFiClientSecure;
    c->setInsecure();
    client = c;
  } else {
    client = new WiFiClient;
  }
  return http.begin(*client, url);
}

// vivid = stronger colours and slightly darker exposure; the default picture is pale and hides leaf spots
void setColours(bool vivid) {
  sensor_t *s = esp_camera_sensor_get();
  s->set_saturation(s, vivid ? 2 : 0);  // -2..2
  s->set_contrast(s, vivid ? 1 : 0);    // -2..2
  s->set_ae_level(s, vivid ? -1 : 0);   // -2..2: darker so bright leaves/windows don't wash out
  s->set_whitebal(s, 1);                // auto white balance
  s->set_awb_gain(s, 1);
  s->set_lenc(s, 1);                    // lens shading correction (less dark corners)
}

// the WiFi stream, USB viewer and photo upload share one frame buffer, so retry while it is busy
camera_fb_t *grab() {
  for (int i = 0; i < 10; i++) {
    camera_fb_t *fb = esp_camera_fb_get();
    if (fb) return fb;
    delay(30);
  }
  return NULL;
}

#include "track.h"  // plant tracking on the ESP32 itself (uses grab() above)

// live MJPEG video at http://<board IP>:81/stream
esp_err_t streamHandler(httpd_req_t *req) {
  httpd_resp_set_type(req, "multipart/x-mixed-replace;boundary=frame");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  char head[64];
  while (true) {
    camera_fb_t *fb = grab();
    if (!fb) return ESP_FAIL;
    int n = snprintf(head, sizeof(head), "\r\n--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %u\r\n\r\n", fb->len);
    esp_err_t res = httpd_resp_send_chunk(req, head, n);
    if (res == ESP_OK) res = httpd_resp_send_chunk(req, (const char *)fb->buf, fb->len);
    esp_camera_fb_return(fb);
    if (res != ESP_OK) return res;  // viewer closed the page
    delay(40);  // leave the camera free for the USB viewer and photo uploads
  }
}

void startStream() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = 81;
  cfg.ctrl_port = 32769;
  httpd_handle_t server = NULL;
  httpd_uri_t uri = {"/stream", HTTP_GET, streamHandler, NULL};
  if (httpd_start(&server, &cfg) == ESP_OK && httpd_register_uri_handler(server, &uri) == ESP_OK)
    Serial.println("Live video: http://" + WiFi.localIP().toString() + ":81/stream");
}

// TinyML over WiFi (port 82, separate from the never-ending video stream):
//   GET /tiny            -> latest on-chip answer as JSON
//   GET /set?mode=gpu|tiny&led=g|r|b|y|o  -> pause/resume on-chip TinyML, set the RGB LED
bool tinyEnabled = true;
esp_err_t tinyHandler(httpd_req_t *req) {
  char buf[520];
  snprintf(buf, sizeof(buf), "{\"cls\":%d,\"p\":[%.4f,%.4f,%.4f,%.4f],\"ms_decode\":%u,\"ms_infer\":%u,\"age_ms\":%lu,\"arena\":%u,\"internal\":%d,\"free_int\":%u,\"ssid\":\"%s\",\"pan\":%.1f,\"tilt\":%.1f,\"moving\":%d,\"servo_ok\":%d,"
           "\"trk\":%d,\"tstate\":%d,\"tbox\":[%.3f,%.3f,%.3f,%.3f],\"taim\":[%.3f,%.3f],\"tms\":%u,\"thz\":%.1f,\"tps\":%d,\"tts\":%d,\"tflip\":%d}",
           tinyLast.cls, tinyLast.p[0], tinyLast.p[1], tinyLast.p[2], tinyLast.p[3], tinyLast.msDecode, tinyLast.msInfer, millis() - tinyLast.at, (unsigned)tinyArenaBytes, tinyArenaInternal,
           (unsigned)heap_caps_get_free_size(MALLOC_CAP_INTERNAL), WiFi.SSID().c_str(), panNow, tiltNow, servoMoving(), servoOk,
           trackOn, tState, tBox[0], tBox[1], tBox[2], tBox[3], tAim[0], tAim[1], (unsigned)tMs, tHz, trackPs, trackTs, tFlips);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, buf);
}
esp_err_t setHandler(httpd_req_t *req) {
  char q[64], v[8];
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) {
    if (httpd_query_key_value(q, "mode", v, sizeof(v)) == ESP_OK) tinyEnabled = strcmp(v, "gpu") != 0;
    if (httpd_query_key_value(q, "led", v, sizeof(v)) == ESP_OK && strchr("grbyo", v[0])) {
      const uint8_t L[5][3] = {{0, 40, 0}, {40, 0, 0}, {0, 0, 30}, {30, 20, 0}, {0, 0, 0}};
      const uint8_t *c = L[strchr("grbyo", v[0]) - "grbyo"];
      rgbLedWrite(RGB_PIN, c[0], c[1], c[2]);
    }
  }
  return httpd_resp_sendstr(req, tinyEnabled ? "tiny" : "gpu");
}
// GET /servo?pan=<deg>&tilt=<deg>  -> point the pan-tilt mount (either value may be left out)
esp_err_t servoHandler(httpd_req_t *req) {
  char q[64], v[12], buf[200];
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) {
    float pan = panGoal, tilt = tiltGoal;
    if (httpd_query_key_value(q, "pan", v, sizeof(v)) == ESP_OK) pan = atof(v);
    if (httpd_query_key_value(q, "tilt", v, sizeof(v)) == ESP_OK) tilt = atof(v);
    servoGoto(pan, tilt);
  }
  snprintf(buf, sizeof(buf), "{\"pan\":%.1f,\"tilt\":%.1f,\"moving\":%d,\"ok\":%d,\"i2c\":\"%s\"}", panNow, tiltNow, servoMoving(), servoOk, i2cSeen);
  httpd_resp_set_type(req, "application/json");
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, buf);
}
// GET /track?on=1&ps=1&ts=1  -> plant tracking on the ESP32 itself (ps/ts: +1 or -1, turning direction)
esp_err_t trackHandler(httpd_req_t *req) {
  char q[64], v[8];
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) {
    int on = trackOn, ps = trackPs, ts = trackTs;
    if (httpd_query_key_value(q, "on", v, sizeof(v)) == ESP_OK) on = atoi(v);
    if (httpd_query_key_value(q, "ps", v, sizeof(v)) == ESP_OK) ps = atoi(v);
    if (httpd_query_key_value(q, "ts", v, sizeof(v)) == ESP_OK) ts = atoi(v);
    trackSet(on, ps, ts);
  }
  httpd_resp_set_hdr(req, "Access-Control-Allow-Origin", "*");
  return httpd_resp_sendstr(req, trackOn ? "tracking on" : "tracking off");
}
String urlDecode(const char *s) {
  String out;
  for (; *s; s++) {
    if (*s == '+') out += ' ';
    else if (*s == '%' && s[1] && s[2]) { char h[3] = {s[1], s[2], 0}; out += (char)strtol(h, NULL, 16); s += 2; }
    else out += *s;
  }
  return out;
}
esp_err_t wifiHandler(httpd_req_t *req) {
  char q[200], ssid[64] = "", pass[64] = "";
  if (httpd_req_get_url_query_str(req, q, sizeof(q)) == ESP_OK) {
    httpd_query_key_value(q, "ssid", ssid, sizeof(ssid));
    httpd_query_key_value(q, "pass", pass, sizeof(pass));
  }
  if (!ssid[0]) return httpd_resp_sendstr(req, "missing ssid");
  httpd_resp_sendstr(req, "saved, reconnecting");
  delay(200);
  saveWiFi(urlDecode(ssid), urlDecode(pass));
  return ESP_OK;
}
void startTinyServer() {
  httpd_config_t cfg = HTTPD_DEFAULT_CONFIG();
  cfg.server_port = 82;
  cfg.ctrl_port = 32770;
  httpd_handle_t server = NULL;
  httpd_uri_t a = {"/tiny", HTTP_GET, tinyHandler, NULL}, b = {"/set", HTTP_GET, setHandler, NULL},
              w = {"/wifi", HTTP_GET, wifiHandler, NULL}, sv = {"/servo", HTTP_GET, servoHandler, NULL},
              tk = {"/track", HTTP_GET, trackHandler, NULL};
  if (httpd_start(&server, &cfg) == ESP_OK) {
    httpd_register_uri_handler(server, &a);
    httpd_register_uri_handler(server, &b);
    httpd_register_uri_handler(server, &w);
    httpd_register_uri_handler(server, &sv);
    httpd_register_uri_handler(server, &tk);
  }
}

int wifiTry = 0;
Preferences prefs;
String savedSsid, savedPass;  // set from the web page (/wifi on port 82, or 'W' over USB), kept after reboot
void loadWiFi() {
  prefs.begin("wifi", true);
  savedSsid = prefs.getString("ssid", "");
  savedPass = prefs.getString("pass", "");
  prefs.end();
}
void saveWiFi(const String &ssid, const String &pass) {
  prefs.begin("wifi", false);
  prefs.putString("ssid", ssid);
  prefs.putString("pass", pass);
  prefs.end();
  savedSsid = ssid; savedPass = pass;
  wifiTry = 0;
  Serial.printf("WiFi: saved %s, reconnecting\n", ssid.c_str());
  WiFi.disconnect();
  WiFi.begin(ssid.c_str(), pass.c_str());
}
void connectWiFi() {  // non-blocking: the camera, USB and TinyML keep running while WiFi connects
  if (WiFi.status() == WL_CONNECTED) return;
  String list[3][2] = {{savedSsid, savedPass}, {WIFI_SSID, WIFI_PASS}, {WIFI_SSID2, WIFI_PASS2}};
  int k;
  do { k = wifiTry++ % 3; } while (list[k][0].isEmpty());
  Serial.printf("WiFi: trying %s\n", list[k][0].c_str());
  WiFi.disconnect();
  WiFi.begin(list[k][0].c_str(), list[k][1].c_str());
}

void fetchConfig() {
  HTTPClient http;
  WiFiClient *client;
  begin(http, client, String(SERVER_URL) + "/config");
  int code = http.GET();
  if (code == 200) {
    String body = http.getString();
    intervalS = max(5, (int)jsonValue(body, "interval_s").toInt());
    threshold = jsonValue(body, "threshold").toFloat();
    flash = jsonValue(body, "flash") == "true";
    frameSize = jsonValue(body, "frame_size");
    framesize_t fs = toFrameSize(frameSize);
    if (fs > maxFrame) fs = (framesize_t)maxFrame;  // can't exceed the buffer allocated at boot
    esp_camera_sensor_get()->set_framesize(esp_camera_sensor_get(), fs);
    Serial.printf("Config: interval %ds, threshold %.2f, flash %s, frame %s\n",
                  intervalS, threshold, flash ? "on" : "off", frameSize.c_str());
  } else {
    Serial.printf("Config: GET failed (%d)\n", code);
  }
  http.end();
  delete client;
}

void takeAndSend() {
  if (flash && FLASH_PIN >= 0) {
    digitalWrite(FLASH_PIN, HIGH);
    delay(150);
  }
  camera_fb_t *fb = grab();
  if (fb) {
    esp_camera_fb_return(fb);  // drop a stale frame
    fb = grab();
  }
  if (FLASH_PIN >= 0) digitalWrite(FLASH_PIN, LOW);
  if (!fb) {
    Serial.println("Camera: capture failed");
    return;
  }

  HTTPClient http;
  WiFiClient *client;
  begin(http, client, String(SERVER_URL) + "/predict");
  http.setTimeout(20000);
  http.addHeader("Content-Type", "image/jpeg");
  http.addHeader("X-Device-Id", DEVICE_ID);
  http.addHeader("X-Device-Ip", WiFi.localIP().toString());
  http.addHeader("X-API-Key", API_KEY);
  Serial.printf("Photo %ux%u, %u bytes -> ", fb->width, fb->height, fb->len);
  int code = http.POST(fb->buf, fb->len);
  esp_camera_fb_return(fb);

  if (code == 200) {
    String body = http.getString();
    Serial.printf("%s (%.1f%%)\n", jsonValue(body, "label").c_str(), jsonValue(body, "confidence").toFloat() * 100);
    Serial.println("  " + body);
  } else {
    Serial.printf("POST failed (%d) %s\n", code, code > 0 ? http.getString().c_str() : http.errorToString(code).c_str());
  }
  http.end();
  delete client;
}

void setup() {
  Serial.begin(115200);
  // USB log: the frequent lines (tracking reports, status) are only sent while the PC talks to the board over
  // USB (usbHost()). With nobody reading USB each print can block up to ~2 s; dropping output instead
  // (setTxTimeoutMs(0)) cut USB camera frames short, so the normal waiting stays on.
  delay(1500);
  if (FLASH_PIN >= 0) {
    pinMode(FLASH_PIN, OUTPUT);
    digitalWrite(FLASH_PIN, LOW);
  }

  camera_config_t c = {};
  c.pin_pwdn = PWDN_GPIO_NUM;     c.pin_reset = RESET_GPIO_NUM;  c.pin_xclk = XCLK_GPIO_NUM;
  c.pin_sccb_sda = SIOD_GPIO_NUM; c.pin_sccb_scl = SIOC_GPIO_NUM;
  c.pin_d7 = Y9_GPIO_NUM; c.pin_d6 = Y8_GPIO_NUM; c.pin_d5 = Y7_GPIO_NUM; c.pin_d4 = Y6_GPIO_NUM;
  c.pin_d3 = Y5_GPIO_NUM; c.pin_d2 = Y4_GPIO_NUM; c.pin_d1 = Y3_GPIO_NUM; c.pin_d0 = Y2_GPIO_NUM;
  c.pin_vsync = VSYNC_GPIO_NUM;   c.pin_href = HREF_GPIO_NUM;    c.pin_pclk = PCLK_GPIO_NUM;
  c.xclk_freq_hz = 20000000;
  c.ledc_timer = LEDC_TIMER_0;
  c.ledc_channel = LEDC_CHANNEL_0;
  c.pixel_format = PIXFORMAT_JPEG;
  c.frame_size = FRAMESIZE_UXGA;  // allocate for the largest size, real size comes from /config
  c.jpeg_quality = 12;
  c.fb_count = 2;
  c.fb_location = CAMERA_FB_IN_PSRAM;
  c.grab_mode = CAMERA_GRAB_LATEST;
  if (!psramFound()) {  // PSRAM is off on this board: one frame buffer in normal RAM
    c.frame_size = FRAMESIZE_XGA;  // 1024x768: bigger leaves in the picture = detection from farther away
    c.fb_count = 1;
    c.fb_location = CAMERA_FB_IN_DRAM;
  }
  esp_err_t err = esp_camera_init(&c);
  if (err != ESP_OK && c.frame_size > FRAMESIZE_VGA) {  // not enough RAM: fall back to 640x480
    Serial.printf("Camera at max size failed (0x%x), trying VGA\n", err);
    esp_camera_deinit();
    c.frame_size = FRAMESIZE_VGA;
    err = esp_camera_init(&c);
  }
  maxFrame = c.frame_size;
  if (err != ESP_OK) {
    while (true) {  // repeat so a monitor opened later still sees it
      Serial.printf("Camera init failed: 0x%x (check board pins), PSRAM %s\n", err, psramFound() ? "yes" : "no");
      delay(2000);
    }
  }
  sensor_t *s = esp_camera_sensor_get();
  s->set_framesize(s, (framesize_t)maxFrame);
  s->set_vflip(s, 1);    // this board mounts the camera upside down
  s->set_hmirror(s, 1);
  setColours(false);  // tested: 'vivid' made this sensor brighter, not more colourful, so normal is the default
  servoInit();        // PCA9685 servo board: pan-tilt to the centre (90/90)
  if (maxFrame > FRAMESIZE_XGA) s->set_framesize(s, FRAMESIZE_XGA);  // XGA until /config says otherwise
  // TinyML is loaded later in loop(): after WiFi and its web servers have taken their RAM
  Serial.printf("Camera ready, max frame %s, free RAM %u bytes\n",
                maxFrame == FRAMESIZE_XGA ? "1024x768" : maxFrame == FRAMESIZE_VGA ? "640x480" : "large",
                (unsigned)ESP.getFreeHeap());

  if (!USE_WIFI) {
    Serial.println("WiFi not set: USB mode only (run usb_view.py on the PC)");
    return;
  }
  loadWiFi();
  connectWiFi();
}

// USB mode: PC sends 'S', board answers "FRAME <len>\n" + JPEG bytes.
// 'V' / 'N' switch vivid / normal colours (for comparing on the same scene). 'P<pan> <tilt>' moves the servos.
unsigned long lastUsbFrame = 0, lastTinyCmd = 0, lastTinyAuto = 0;
bool wifiUp = false;

void serveUsbFrame() {
  while (Serial.available()) {
    char c = Serial.read();
    usbLastRx = millis();  // a PC is talking to the board over USB
    if (c == 'V' || c == 'N') {
      setColours(c == 'V');
      Serial.printf("colours: %s\n", c == 'V' ? "vivid" : "normal");
    }
    if (strchr("grbyo", c)) {  // LED colour from the PC (GPU mode shows its answer on the board too)
      const uint8_t L[5][3] = {{0, 40, 0}, {40, 0, 0}, {0, 0, 30}, {30, 20, 0}, {0, 0, 0}};
      const uint8_t *v = L[strchr("grbyo", c) - "grbyo"];
      rgbLedWrite(RGB_PIN, v[0], v[1], v[2]);
      continue;
    }
    if (c == 'I') { tinySendInput(); continue; }
    if (c == 'C') {  // colour check: mean R G B of the 1/8 decode read big- and little-endian, then that frame
      camera_fb_t *fb = grab();
      if (!fb) continue;
      int w = fb->width / 8, h = fb->height / 8;
      static uint8_t *dbg = nullptr;
      if (!dbg) dbg = (uint8_t *)heap_caps_malloc(200 * 150 * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
      if (dbg && w * h <= 200 * 150 && jpg2rgb565(fb->buf, fb->len, dbg, JPG_SCALE_8X)) {
        double be[3] = {0, 0, 0}, le[3] = {0, 0, 0};
        for (int i = 0; i < w * h; i++) {
          uint16_t b = (dbg[2 * i] << 8) | dbg[2 * i + 1], l = (dbg[2 * i + 1] << 8) | dbg[2 * i];
          be[0] += (b >> 11) << 3; be[1] += ((b >> 5) & 63) << 2; be[2] += (b & 31) << 3;
          le[0] += (l >> 11) << 3; le[1] += ((l >> 5) & 63) << 2; le[2] += (l & 31) << 3;
        }
        int n = w * h;
        Serial.printf("COLOUR BE %.0f %.0f %.0f LE %.0f %.0f %.0f\n", be[0] / n, be[1] / n, be[2] / n, le[0] / n, le[1] / n, le[2] / n);
      }
      Serial.printf("FRAME %u\n", fb->len);
      Serial.write(fb->buf, fb->len);
      Serial.flush();
      esp_camera_fb_return(fb);
      continue;
    }
    if (c == 'K') {  // "K<on> <pan_sign> <tilt_sign>\n": plant tracking on the ESP32 itself
      int on = Serial.parseInt(), ps = Serial.parseInt(), ts = Serial.parseInt();
      Serial.readStringUntil('\n');
      trackSet(on, ps, ts);
      continue;
    }
    if (c == 'Q') {  // I2C scan for the PCA9685 servo board
      if (!servoOk) servoOk = pcaFind() && pcaStart();
      Serial.printf("I2C %s | PCA9685 %s\n", i2cSeen, servoOk ? "OK" : "not found");
      continue;
    }
    if (c == 'P') {  // "P<pan> <tilt>\n": point the pan-tilt mount
      float pan = Serial.parseFloat(), tilt = Serial.parseFloat();
      Serial.readStringUntil('\n');
      servoGoto(pan, tilt);
      Serial.printf("SERVO %.1f %.1f %d\n", panGoal, tiltGoal, servoOk);  // last: 1 = PCA9685 found
      continue;
    }
    if (c == 'W') {  // "W<ssid>\t<pass>\n" from the web page over USB
      String ssid = Serial.readStringUntil('\t'), pass = Serial.readStringUntil('\n');
      if (ssid.length()) saveWiFi(ssid, pass);
      continue;
    }
    if (c != 'S' && c != 'T') continue;
    if (c == 'S') lastUsbFrame = millis();
    camera_fb_t *fb = grab();
    if (!fb) continue;
    if (c == 'T') {  // TinyML on this chip: result line, then the frame it looked at
      lastTinyCmd = millis();
      if (tinyRun(fb))
        Serial.printf("TINY %d %.4f %.4f %.4f %.4f %u %u\n", tinyLast.cls, tinyLast.p[0], tinyLast.p[1], tinyLast.p[2],
                      tinyLast.p[3], tinyLast.msDecode, tinyLast.msInfer);  // no_leaf healthy sick dry
      else
        Serial.println("TINY -1 0 0 0 0 0 0");
    }
    Serial.printf("FRAME %u\n", fb->len);
    Serial.write(fb->buf, fb->len);
    Serial.flush();
    esp_camera_fb_return(fb);
  }
}

unsigned long lastWiFiTry = millis();

unsigned long lastStatus = 0;

bool tinyTried = false;

void loop() {
  servoUpdate();
  trackStep();
  if (!tinyTried && (wifiUp || millis() > 20000)) {  // WiFi servers first, then the model gets the RAM that is left
    tinyTried = true;
    tinyInit();
  }
  serveUsbFrame();
  if (millis() - lastStatus > 5000) {
    lastStatus = millis();
    if (usbHost()) Serial.println(WiFi.status() == WL_CONNECTED ? "status: WiFi OK, video http://" + WiFi.localIP().toString() + ":81/stream"
                                                 : String("status: no WiFi"));
  }
  // standalone TinyML: with no PC asking (USB idle for 3 s), the board checks a frame every second by itself
  // (paused while the ESP32 tracks: one TinyML run blocks the chip for seconds and the servos would stall)
  if (tinyNet && tinyEnabled && !trackOn && millis() - lastUsbFrame > 3000 && millis() - lastTinyCmd > 3000 && millis() - lastTinyAuto > 1000) {
    lastTinyAuto = millis();
    camera_fb_t *fb = grab();
    if (fb) { tinyRun(fb); esp_camera_fb_return(fb); }
  }
  if (!USE_WIFI) return;
  if (WiFi.status() != WL_CONNECTED) {
    wifiUp = false;
    if (millis() - lastWiFiTry > 60000) {
      lastWiFiTry = millis();
      connectWiFi();
    }
    return;
  }
  if (!wifiUp) {  // just connected
    wifiUp = true;
    Serial.println("WiFi OK, IP " + WiFi.localIP().toString());
    static bool streamStarted = false;
    if (!streamStarted) { startStream(); startTinyServer(); streamStarted = true; }
    fetchConfig();
    lastConfig = millis();
  }
  if (millis() - lastConfig >= CONFIG_EVERY_MS) {
    fetchConfig();
    lastConfig = millis();
  }
  if (lastShot == 0 || millis() - lastShot >= (unsigned long)intervalS * 1000) {
    lastShot = millis();
    takeAndSend();
  }
  delay(10);
}

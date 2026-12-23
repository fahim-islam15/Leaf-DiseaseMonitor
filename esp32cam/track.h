// Plant tracking on the ESP32 itself (no laptop needed): find the leaves in a small copy of each frame with the
// leaf colour table trained on the reference photos (leaf_lut.h, made by server/train_leaf_colour.py), and turn the
// pan-tilt servos until the crosshair (picture centre) is on the middle of the leaves; then it holds still and keeps
// watching, and follows when the plant is moved. It learns the servo directions: if a move takes the leaves further
// from the crosshair twice in a row, that servo's direction is flipped. Same rules as server/framer.py.
//   USB:  "K<on> <pan_sign> <tilt_sign>\n"     e.g. "K1 1 -1"
//   WiFi: GET :82/track?on=1&ps=1&ts=1
// While on, every measurement prints "TRK <state> <x1> <y1> <x2> <y2> <pan> <tilt> <ms> <hz> <servo_ok> <aim_x> <aim_y>
// <pan_sign> <tilt_sign> <flips>" on USB (state 0 no plant, 1 turning, 2 crosshair on the leaves, holding still;
// box and aim as 0..1 of the picture); /tiny shows the same.
#pragma once
#include "img_converters.h"
#include "servo.h"
#include "leaf_lut.h"

const float T_HFOV = 54, T_VFOV = 42;  // camera view, degrees across the picture
const float T_GAIN = 0.45f;            // turn this share of the error per step
const float T_DEAD = 0.04f;            // centred when within 4 % of the middle
const float T_HOLD = 0.08f;            // a centred plant must move this far before the camera follows again
const float T_MIN_STEP = 0.6f;         // degrees: smaller corrections are skipped (servo dead band)
const uint32_t T_SETTLE_MS = 120;      // wait after the servos stop before trusting a frame

bool trackOn = false;
int trackPs = 1, trackTs = 1, tState = 0, tStable = 0, tDrift = 0, tLost = 0, tSearch = 0;
float tBox[4] = {0, 0, 0, 0}, tAim[2] = {0.5f, 0.5f}, tHz = 0;
uint32_t tMs = 0;
unsigned long trackNext = 0, tLast = 0;
// direction check: what the last move should have done, and how often a servo turned away from the plant
bool tMoved = false;
float tBeforeX = 0, tBeforeY = 0, tTurnP = 0, tTurnT = 0;
int tWrongP = 0, tWrongT = 0, tFlips = 0;
int tFlipP = 0, tFlipT = 0;          // direction flips per axis since it last worked
bool tStuckP = false, tStuckT = false;  // that servo does not turn the camera: axis left out
float tAnchor[2] = {0.5f, 0.5f};     // where the leaves were when the camera locked on them
uint8_t *trackBuf = nullptr;
const int T_BUF_W = 200, T_BUF_H = 150;  // 1/8 of UXGA, the largest frame

void trackSet(bool on, int ps, int ts) {
  trackOn = on;
  trackPs = ps < 0 ? -1 : 1;
  trackTs = ts < 0 ? -1 : 1;
  tState = tStable = tDrift = tLost = tSearch = tWrongP = tWrongT = tFlipP = tFlipT = 0;
  tStuckP = tStuckT = false;
  tMoved = false;
  tHz = 0; tLast = 0; trackNext = 0;
  Serial.printf("Tracking on the ESP32: %s (pan sign %d, tilt sign %d)\n", on ? "ON" : "off", trackPs, trackTs);
}

// leaf or not: the pixel's colour as OpenCV-style HSV (H 0-179, S and V 0-255) looked up in the trained table
static inline bool plantColour(uint16_t c) {
  int r = (c >> 11) << 3, g = ((c >> 5) & 63) << 2, b = (c & 31) << 3;
  int v = max(r, max(g, b)), mn = min(r, min(g, b)), d = v - mn;
  if (v == 0 || d == 0) return false;  // black / grey: never a leaf
  int s = (d * 255 + v / 2) / v, h;
  if (v == r) h = 60 * (g - b) / d;
  else if (v == g) h = 120 + 60 * (b - r) / d;
  else h = 240 + 60 * (r - g) / d;
  if (h < 0) h += 360;
  h /= 2;
  int idx = (h * LUT_HB / 180) * (LUT_SB * LUT_VB) + (s * LUT_SB / 256) * LUT_VB + v * LUT_VB / 256;
  return (LEAF_LUT[idx >> 3] >> (idx & 7)) & 1;
}

// The picture is cut into 8x8-pixel cells; a cell is "plant" when >= 40 % of its pixels have plant colour.
// The plant = the biggest group of touching plant cells (so scattered green specks, a pale green cast or a
// small green object elsewhere don't count), plus other big groups right next to it (leaves not touching).
const int CELL = 8, GW = T_BUF_W / CELL, GH = T_BUF_H / CELL;  // up to 25 x 18 cells
static uint8_t cellPlant[GH][GW], cellGroup[GH][GW], cellCount[GH][GW];

struct Group { int n, x1, y1, x2, y2; };

static int flood(int gx, int gy, int gw, int gh, uint8_t id, Group &g) {
  static int16_t stack[GW * GH][2];
  int top = 0;
  stack[top][0] = gx; stack[top][1] = gy; top++;
  cellGroup[gy][gx] = id;
  g = {0, gx, gy, gx, gy};
  while (top) {
    top--;
    int x = stack[top][0], y = stack[top][1];
    g.n++;
    g.x1 = min(g.x1, x); g.x2 = max(g.x2, x); g.y1 = min(g.y1, y); g.y2 = max(g.y2, y);
    const int dx[4] = {1, -1, 0, 0}, dy[4] = {0, 0, 1, -1};
    for (int k = 0; k < 4; k++) {
      int nx = x + dx[k], ny = y + dy[k];
      if (nx >= 0 && ny >= 0 && nx < gw && ny < gh && cellPlant[ny][nx] && !cellGroup[ny][nx]) {
        cellGroup[ny][nx] = id;
        stack[top][0] = nx; stack[top][1] = ny; top++;
      }
    }
  }
  return g.n;
}

// fills tBox and tAim (0..1 of the picture; aim = centre of the leaf pixels of the plant's cells); false = no plant
static bool plantGroup(int w, int h) {
  int gw = w / CELL, gh = h / CELL;
  memset(cellGroup, 0, sizeof(cellGroup));
  Group groups[64];
  int ng = 0, best = -1;
  for (int y = 0; y < gh; y++)
    for (int x = 0; x < gw; x++)
      if (cellPlant[y][x] && !cellGroup[y][x] && ng < 64) {
        flood(x, y, gw, gh, ng + 1, groups[ng]);
        if (best < 0 || groups[ng].n > groups[best].n) best = ng;
        ng++;
      }
  if (best < 0 || groups[best].n < 3) return false;  // fewer than 3 cells: no plant
  Group p = groups[best];
  bool keep[65] = {false};
  keep[best + 1] = true;
  for (int i = 0; i < ng; i++) {  // other big groups next to the main one belong to the same plant
    Group &o = groups[i];
    if (i == best || o.n * 5 < groups[best].n) continue;
    int gap = max(max(p.x1 - o.x2, o.x1 - p.x2), max(p.y1 - o.y2, o.y1 - p.y2));
    if (gap <= 2) { keep[i + 1] = true; p.x1 = min(p.x1, o.x1); p.y1 = min(p.y1, o.y1); p.x2 = max(p.x2, o.x2); p.y2 = max(p.y2, o.y2); }
  }
  float sx = 0, sy = 0, sw = 0;  // aim: centre of the leaf pixels in the plant's cells (weighted by leaf pixels)
  for (int y = 0; y < gh; y++)
    for (int x = 0; x < gw; x++)
      if (keep[cellGroup[y][x]]) { sx += (x + 0.5f) * cellCount[y][x]; sy += (y + 0.5f) * cellCount[y][x]; sw += cellCount[y][x]; }
  tAim[0] = sx / sw / gw; tAim[1] = sy / sw / gh;
  tBox[0] = float(p.x1) / gw; tBox[1] = float(p.y1) / gh;
  tBox[2] = float(p.x2 + 1) / gw; tBox[3] = float(p.y2 + 1) / gh;
  return true;
}

// a PC has talked to the board over USB in the last 5 s (set in serveUsbFrame): only then are the frequent
// log lines sent; with nobody reading USB each line could block the program for up to ~2 s
unsigned long usbLastRx = 0;
static inline bool usbHost() { return usbLastRx && millis() - usbLastRx < 5000; }

void trackReport() {
  if (!usbHost()) return;
  Serial.printf("TRK %d %.3f %.3f %.3f %.3f %.1f %.1f %u %.1f %d %.3f %.3f %d %d %d\n", tState, tBox[0], tBox[1], tBox[2],
                tBox[3], panGoal, tiltGoal, (unsigned)tMs, tHz, servoOk, tAim[0], tAim[1], trackPs, trackTs, tFlips);
}

// After a turn the leaves should come closer to the crosshair by about as much as the camera turned; if two turns
// in a row did not bring them closer (they stayed put or went further away), this servo turns the other way round:
// flip it. If it was flipped both ways and neither helped, the servo is not turning the camera: leave that axis out.
static void learnAxis(float before, float turned, float now, float fov, int &wrong, int &sign, int &flips, bool &stuck,
                      const char *name) {
  if (stuck || fabsf(turned) < 2 || fabsf(before) < 0.06f) return;  // axis hardly moved / plant nearly centred
  float expected = fabsf(turned) / fov, improved = fabsf(before) - fabsf(now);
  if (improved >= 0.3f * expected) { wrong = 0; flips = 0; return; }  // came closer: the direction is right
  if (++wrong < 2) return;                                             // no closer after a real turn
  wrong = 0;
  if (++flips > 2) {
    stuck = true;
    Serial.printf("Tracking on the ESP32: the %s servo is not turning the camera, tracking with the other one\n", name);
    return;
  }
  sign = -sign; tFlips++;
  Serial.printf("Tracking on the ESP32: the camera turned away from the plant, %s direction flipped\n", name);
}

void trackStep() {  // call often from loop()
  if (!trackOn) return;
  unsigned long now = millis();
  if (!servoOk) {  // no servo board: report it now and then
    if (now >= trackNext) { trackNext = now + 1000; tState = 0; trackReport(); }
    return;
  }
  if (servoMoving()) { trackNext = now + T_SETTLE_MS; return; }  // picture blurred while turning
  if (now < trackNext) return;
  if (!trackBuf) trackBuf = (uint8_t *)heap_caps_malloc(T_BUF_W * T_BUF_H * 2, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
  if (!trackBuf) { Serial.println("Tracking: no memory"); trackOn = false; return; }
  camera_fb_t *fb = grab();
  if (!fb) return;
  uint32_t t0 = millis();
  int w = fb->width / 8, h = fb->height / 8;
  bool ok = w <= T_BUF_W && h <= T_BUF_H && jpg2rgb565(fb->buf, fb->len, trackBuf, JPG_SCALE_8X);
  esp_camera_fb_return(fb);
  if (!ok) { trackNext = millis() + 100; return; }
  memset(cellCount, 0, sizeof(cellCount));
  int gw = w / CELL, gh = h / CELL;
  for (int y = 0; y < gh * CELL; y++) {
    const uint8_t *p = trackBuf + 2 * y * w;
    for (int x = 0; x < gw * CELL; x++, p += 2)
      if (plantColour((p[1] << 8) | p[0])) cellCount[y / CELL][x / CELL]++;  // little-endian RGB565 (checked with 'C')
  }
  for (int y = 0; y < gh; y++)
    for (int x = 0; x < gw; x++) cellPlant[y][x] = cellCount[y][x] >= CELL * CELL * 4 / 10;
  bool found = plantGroup(w, h);
  tMs = millis() - t0;
  if (tLast) tHz = 0.8f * tHz + 0.2f * 1000.0f / max(1UL, now - tLast);
  tLast = now;
  if (!found) {
    tState = tStable = tDrift = 0;
    tMoved = false;  // a search jump says nothing about the turning direction
    trackNext = millis() + 200;
    // no plant for ~2 s: look around (same search grid as the laptop tracker), one position at a time
    // search around the perfect angle (pan 75, tilt 60) first, then further out
    const float SEARCH[][2] = {{75, 60}, {45, 60}, {105, 60}, {75, 35}, {45, 35}, {105, 35},
                               {75, 85}, {45, 85}, {105, 85}, {135, 60}, {25, 60}, {135, 85}};
    if (++tLost >= 8) {
      tLost = 0;
      servoGoto(SEARCH[tSearch][0], SEARCH[tSearch][1]);
      tSearch = (tSearch + 1) % (sizeof(SEARCH) / sizeof(SEARCH[0]));
      trackNext = millis() + 400;  // after the move: let auto exposure catch up
    }
    trackReport();
    return;
  }
  tLost = 0;
  float ex = tAim[0] - 0.5f, ey = tAim[1] - 0.5f;  // + = the leaves are right of / below the crosshair
  if (tMoved) {  // did the last move bring the leaves closer to the crosshair?
    tMoved = false;
    learnAxis(tBeforeX, tTurnP, ex, T_HFOV, tWrongP, trackPs, tFlipP, tStuckP, "pan");
    learnAxis(tBeforeY, tTurnT, ey, T_VFOV, tWrongT, trackTs, tFlipT, tStuckT, "tilt");
  }
  if (tStuckP) ex = 0;  // that servo does not turn the camera: centre with the other one only
  if (tStuckT) ey = 0;
  float off = max(fabsf(ex), fabsf(ey));
  trackNext = millis() + 30;
  if (tState == 2) {  // locked: hold still; track again when the plant moved away from where it was at lock
    float moved = max(fabsf(tAim[0] - tAnchor[0]), fabsf(tAim[1] - tAnchor[1]));
    tDrift = moved > T_HOLD ? tDrift + 1 : 0;
    if (tDrift < 2) { trackReport(); return; }
  } else if (off <= T_DEAD) {
    if (++tStable >= 2) { tState = 2; tDrift = 0; tAnchor[0] = tAim[0]; tAnchor[1] = tAim[1]; }  // lock
    trackReport();
    return;
  }
  tState = 1; tStable = tDrift = 0;
  float dp = trackPs * ex * T_HFOV * T_GAIN, dt = trackTs * ey * T_VFOV * T_GAIN;
  if (fabsf(dp) < T_MIN_STEP) dp = 0;
  if (fabsf(dt) < T_MIN_STEP) dt = 0;
  float p0 = panGoal, t0g = tiltGoal;
  servoGoto(panNow + dp, tiltNow + dt);
  if (fabsf(panGoal - p0) < 0.3f && fabsf(tiltGoal - t0g) < 0.3f) { tState = 2; tDrift = 0; tAnchor[0] = tAim[0]; tAnchor[1] = tAim[1]; }  // range end: lock here
  else { tMoved = true; tBeforeX = ex; tBeforeY = ey; tTurnP = panGoal - p0; tTurnT = tiltGoal - t0g; }
  trackReport();
}

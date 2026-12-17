# IoT-Based Precision Smart Irrigation Using Temporal Transformers and SA-BiLSTM Networks

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SAIRAMSSSS/smart-irrigation-ai/blob/main/Smart_Irrigation_Colab.ipynb)

End-to-end Deep Learning soil moisture forecasting and predictive irrigation scheduling software platform, cleanly decoupled from the standalone ESP32 physical hardware demonstrator.

---

## 1. System Architecture: Software AI vs. Physical Hardware Demonstrator

| Layer | Role | Implementation |
|---|---|---|
| **Standalone Hardware Demonstrator** *(Physical Rig)* | Local closed-loop demonstration: reads capacitive soil sensor (`GPIO 34`), DHT22 temperature/humidity (`GPIO 4`), updates `0.96"` I2C OLED (`0x3C`), and switches a 1-channel active-HIGH relay (`GPIO 25`) + 12V mini diaphragm pump using local ADC hysteresis (`DRY_THRESHOLD=200`, `WET_THRESHOLD=60`, `8s` safety timeout). | [hardware/standalone_local.ino](hardware/standalone_local.ino) |
| **Data Ingestion & Preprocessing** | Loads CSV time-series or generates a physics-informed 4,320-hour (180-day) synthetic dataset; sorts timestamps, interpolates missing values, derives VPD & cyclical time features, and performs **leak-free chronological 70/15/15 splitting** prior to scaler fitting (`lookback=24h`, `horizon=6h`). | `src/data_preprocessing.py` |
| **ESP32 Hardware Adapter** | Parses recorded ESP32 Serial Monitor logs (`Soil: 150 \| Temp: 27.50 \| Hum: 62.00 \| Pump: OFF`) or CSVs, maps 12-bit capacitive ADC to calibrated moisture %, and renders a software mirror of the 128x64 OLED. **Live hardware is not required.** | `src/esp32_adapter.py` |
| **Real-Time Streaming Engine** | Background USB serial reader (`pyserial`) + real-time physics stream (`1.0s`–`5.0s` ticks) feeding `@st.fragment(run_every=...)` live ML inference, rain/pump injection, and rolling decision logs. | `src/realtime_engine.py` |
| **Deep Learning Models (Keras/TF)** | Trains and benchmarks **Baseline 1 (Stacked LSTM)**, **Baseline 2 (Standard Transformer)**, **Proposed 1 (Temporal Transformer)**, and **Proposed 2 (SA-BiLSTM)** on identical inputs and splits. | `src/models.py` |
| **Evaluation & Visualization** | Computes test-set `RMSE (%)`, `MAE (%)`, `MAPE (%)`, `R²`, single-step (`t+1h`) metrics, and inference latency (`ms/sample`), exporting CSV/JSON reports and comparison plots. | `src/train_evaluate.py` |
| **Predictive Irrigation Scheduler** | Combines current moisture, multi-step ML trajectory, rainfall deferral guard, and configurable crop/soil thresholds (`CropSoilProfile`) to output `CRITICAL_DRY / DRY / OPTIMAL / WET`, `PUMP ON / PUMP OFF`, next irrigation timestamp, water volume (L), and run duration (s). | `src/irrigation_scheduler.py` |
| **GCC C Acceleration Engine** | Optional `gcc`-compiled shared library (`libirrigation.so`) implementing the ESP32 trimmed-mean ADC filter, evapotranspiration physics step, pump hysteresis, and fast C metrics — with automatic pure-Python/NumPy fallback for Google Colab. | `c_engine/irrigation_kernels.c`, `src/c_bridge.py` |
| **Interactive Dashboard & Colab** | Streamlit web dashboard (`dashboard.py`) and end-to-end Google Colab notebook (`Smart_Irrigation_Colab.ipynb`). | `dashboard.py`, `Smart_Irrigation_Colab.ipynb` |

---

## 2. Project Structure

```text
smart-irrigation-ai/
├── c_engine/
│   ├── Makefile                  # Builds libirrigation.so & c_engine_test via gcc
│   ├── irrigation_kernels.h
│   ├── irrigation_kernels.c      # Trimmed-mean ADC filter, ET physics, hysteresis, metrics
│   └── test_c_engine.c           # Native C unit tests
├── data/
│   ├── sample_sensor_data.csv    # Generated 4,320-hour sensor dataset
│   └── sample_esp32_log.txt      # Recorded ESP32 Serial Monitor capture
├── outputs/
│   ├── models/                   # Saved .keras models + feature/target scalers
│   ├── plots/                    # actual_vs_predicted.png, rmse_mae_comparison.png, etc.
│   ├── metrics_comparison.csv
│   ├── metrics_comparison.json
│   ├── predictions_test.csv
│   └── experiment_metadata.json
├── src/
│   ├── config.py                 # Seeds, paths, crop/soil profiles, ESP32 calibration
│   ├── c_bridge.py               # ctypes bridge to libirrigation.so + Python fallback
│   ├── data_preprocessing.py     # CSV loader, synthetic generator, leak-free windowing
│   ├── esp32_adapter.py          # ESP32 Serial/CSV parser & OLED mirror
│   ├── inference_service.py      # Shared thread-safe ML inference & state service
│   ├── irrigation_scheduler.py   # Threshold + predictive trajectory decision engine
│   ├── models.py                 # LSTM, Standard Transformer, SA-BiLSTM, Temporal Transformer
│   ├── realtime_engine.py        # Live USB serial + physics stream engine
│   └── train_evaluate.py         # Reproducible training, evaluation, and plotting CLI
├── hardware/
│   ├── esp32_bridge.ino          # Drop-in ESP32 Wi-Fi HTTP/HTTPS + Serial client sketch
│   └── standalone_local.ino      # Offline local threshold backup sketch
├── scripts/
│   ├── start_services.sh         # One-command start/stop for server.py & dashboard.py
│   ├── expose_for_esp32.sh       # Public HTTPS Cloudflare Quick Tunnel for remote ESP32
│   └── verify_esp32_connection.py# Repeated HTTP & PTY serial end-to-end verifier
├── Dockerfile                    # Cloud deployment container for server.py
├── render.yaml                   # One-click Render web service config
├── HANDOVER_ESP32_GUIDE.md       # Simple setup guide for the person holding the ESP32
├── tests/                        # Pytest unit, server, serial, and Streamlit UI tests
├── server.py                     # FastAPI HTTP JSON server (port 5000) for ESP32
├── serial_bridge.py              # Zero-Wi-Fi USB Serial fallback bridge (ON/OFF)
├── dashboard.py                  # Interactive Streamlit UI (real-time + offline modes)
├── Smart_Irrigation_Colab.ipynb  # Google Colab notebook
├── pyproject.toml
└── requirements.txt
```

---

## 3. Dataset Format

CSV files require the following columns (common aliases such as `datetime`, `moisture`, `temp_c`, `rh`, `rain` are normalized automatically):

| Column | Required | Description |
|---|---|---|
| `timestamp` | Yes | ISO timestamp (e.g., `2026-01-01 00:00:00`) |
| `soil_moisture` | Yes | Calibrated volumetric/capacitive soil moisture (`%`, 0–100) |
| `temperature` | Yes | Ambient temperature (`°C`) |
| `humidity` | Yes | Relative humidity (`%`, 0–100) |
| `rainfall` | Optional | Rainfall (`mm`, defaults to `0.0` if omitted) |
| `solar_radiation` | Optional | Solar irradiance (`W/m²`, estimated from hour-of-day if omitted) |

---

## 4. Quickstart (Local & Google Colab)

### A. Local Setup

```bash
cd smart-irrigation-ai
source .venv/bin/activate

# 1. (Optional) Compile and test native C engine with gcc
make -C c_engine all test

# 2. Train & evaluate all 4 models (uses synthetic fallback if --csv is omitted)
python -m src.train_evaluate --hours 4320 --lookback 24 --horizon 6 --epochs 40

# 3. Launch the interactive Streamlit dashboard
streamlit run dashboard.py

# 4. Run full test suite with coverage
pytest -v --cov=src --cov-report=term-missing
```

To train on your own CSV dataset:
```bash
python -m src.train_evaluate --csv path/to/your_data.csv --lookback 24 --horizon 6 --epochs 40
```

### B. Google Colab

1. Upload the `smart-irrigation-ai` folder (or clone your repository) into Colab.
2. Open `Smart_Irrigation_Colab.ipynb` and run all cells.
3. No `gcc` compilation is required in Colab — `src/c_bridge.py` transparently falls back to pure NumPy/Python when `libirrigation.so` is absent.

---

## 5. Computed Test Set Benchmark Results

> **Dataset Disclosure:** The benchmark below was evaluated on the **4,320-hour physics-informed synthetic dataset** (`data/sample_sensor_data.csv`, `619` chronological test windows, `lookback=24h`, `horizon=6h`, `seed=42`). To retrain and evaluate on logged ESP32 CSV sensor data, run: `python -m src.train_evaluate --csv path/to/real_esp32_data.csv`.

| Model | Role | Multi-Step RMSE (%) | Multi-Step MAE (%) | MAPE (%) | R² | Step-1 RMSE (%) | Step-1 MAE (%) | Inference (ms/sample) | Parameters |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Temporal Transformer** | **Proposed 1** | **4.0706** | 2.7573 | 6.553 | **0.5561** | 2.2282 | **1.6445** | 0.8548 | 126,964 |
| Standard Transformer | Baseline 2 | 4.1430 | **2.7022** | **6.236** | 0.5401 | **2.0236** | **1.6445** | 0.4603 | 69,926 |
| **SA-BiLSTM** | **Proposed 2** | 4.5942 | 3.0347 | 7.096 | 0.4345 | 2.3493 | 1.8790 | 1.3726 | 109,382 |
| Stacked LSTM | Baseline 1 | 5.4556 | 4.0181 | 9.398 | 0.2026 | 3.8107 | 3.0438 | **0.3975** | 32,870 |

Key observed findings (RMSE & MAE):
- **Proposed 1 (Temporal Transformer)** achieves the lowest overall 6-hour forecast **RMSE (4.0706%)**, strong **MAE (2.7573%)**, and highest **R² (0.5561)** — a **25.4% RMSE reduction** and **31.4% MAE reduction** over Stacked LSTM (`5.4556%` RMSE / `4.0181%` MAE), plus a **41.5% Step-1 (`t+1h`) RMSE reduction** (`2.2282%` vs `3.8107%`).
- **Proposed 2 (SA-BiLSTM)** achieves **4.5942% RMSE** and **3.0347% MAE** — reducing multi-step RMSE by **15.8%** and MAE by **24.5%** vs Stacked LSTM.

Generated benchmark plots are saved in `outputs/plots/`:
- `outputs/plots/actual_vs_predicted.png`
- `outputs/plots/rmse_mae_comparison.png`
- `outputs/plots/training_loss_curves.png`
- `outputs/plots/error_distribution.png`

---

## 6. Hardware-to-Software Mapping (`sketch_oct11a.ino`)

- **Capacitive Soil Sensor (`GPIO 34`)**: Sampled 20 times in `readSoilStable()`, sorted, and middle-12 averaged (`esp32_read_soil_stable` in `c_engine/`). Raw 12-bit ADC values (`wet ≈ 50`, `dry ≈ 900`) map to calibrated `soil_moisture` (%).
- **DHT22 (`GPIO 4`)**: Supplies `temperature` (°C) and `humidity` (%), used to compute Vapor Pressure Deficit (`vpd`).
- **1-Channel Relay (`GPIO 25`) + 12V Pump**: Hardware executes local reactive hysteresis (`DRY_THRESHOLD = 200`, `WET_THRESHOLD = 60`, `MAX_PUMP_RUN_MS = 8000`). The software platform operates independently as a predictive supervisory scheduler, allowing recorded ESP32 logs (`data/sample_esp32_log.txt`) to be imported without needing a live USB connection.

---

## 7. Client Hardware Integration (Hardware on Client Side, ML Model on Your Laptop/Server)

> **Why off-device inference?** The ESP32 (~520 KB SRAM, no FPU matrix accelerator) handles **local sensing, OLED display, and failsafe relay switching**, while the heavy **Temporal Transformer** (`126,964` params) and **SA-BiLSTM** (`109,382` params) models run on your laptop/server (`server.py` / `serial_bridge.py`) within normal compute and memory limits.

```text
[Client ESP32 + Sensors + Relay + Pump]  (standalone demo unit)
          │  Wi-Fi HTTP POST JSON  (or USB Serial fallback)
          ▼
[Your Laptop / Server]
  server.py (FastAPI :5000) ─► Temporal Transformer / SA-BiLSTM ─► Irrigation Scheduler
          │  JSON response: {"pump": true/false, "predicted_soil": ..., "status": ...}
          ▼
[Client ESP32 receives command] ─► switches GPIO 25 Relay ─► 12V Pump (with 8s local safety)
```

### Step-by-Step Setup & Linking Guide (ESP32 With Remote Teammate)

#### Step A: Start / Deploy the ML Server (Your Side)
Pick **one** hosting option:
- **Option 1 — Permanent Cloud URL via Render (Recommended when ESP32 is remote):**
  1. Connect `SAIRAMSSSS/smart-irrigation-ai` on Render using [`render.yaml`](render.yaml) & [`Dockerfile`](Dockerfile).
  2. Copy your public URL: `https://<your-service>.onrender.com/predict`. *(Note: ESP32 sketch sets `HTTP_TIMEOUT_MS = 15000` to tolerate Render free-tier cold starts.)*
- **Option 2 — Same Wi-Fi / Mobile Hotspot (In-Person Demo):**
  1. Start server & dashboard: `./scripts/start_services.sh` (or `python server.py --port 5000`).
  2. Allow port `5000` through firewall (`sudo ufw allow 5000/tcp`) and ensure hotspot AP isolation is OFF.
  3. Find your laptop IP (`ip -4 addr`) → `http://<YOUR_LAPTOP_IP>:5000/predict`.
- **Option 3 — Zero-Wi-Fi USB Serial Fallback:**
  1. Set `#define USE_WIFI_HTTP 0` in [`hardware/esp32_bridge.ino`](hardware/esp32_bridge.ino) and upload.
  2. Close Arduino Serial Monitor, plug ESP32 via USB, and run:
     ```bash
     python serial_bridge.py --port /dev/ttyUSB0 --baud 115200
     # Or test locally without hardware:
     python serial_bridge.py --simulate
     ```

#### Step B: Flash & Link the ESP32 (Teammate's Side — No Python Needed)
1. **Install the 3 required Arduino libraries** (`Sketch → Include Library → Manage Libraries`):
   - `Adafruit SSD1306`
   - `Adafruit GFX Library`
   - `DHT sensor library` (by Adafruit + `Adafruit Unified Sensor`)
   *(No `ArduinoJson` needed — JSON parsing is built in.)*
2. **Confirm wiring:** Soil `GPIO 34`, DHT22 `GPIO 4`, Active-HIGH Relay `GPIO 25`, OLED (`0x3C`) `SDA 21 / SCL 22`.
3. **Upload [`hardware/esp32_bridge.ino`](hardware/esp32_bridge.ino)** once in Arduino IDE (**ESP32 Dev Module**).
4. **Configure Wi-Fi & URL in Serial Monitor** (`115200` baud, line ending **Newline** or **Both NL & CR** — saved permanently in ESP32 flash, no reflashing needed):
   ```text
   SET_WIFI TheirHotspotName TheirHotspotPassword
   SET_URL https://<your-service>.onrender.com/predict
   GET_CONFIG
   ```
5. **Observe OLED & Dashboard:**
   - ESP32 OLED displays `Soil:<adc> (<pct>%)`, `T:<temp>C H:<hum>%`, `P:<pred>% [AI]` (switches to `[LOC]` automatically if offline), and `PUMP: ON/OFF`.
   - On your laptop dashboard (`http://localhost:8501`), select **Client ESP32 Server Feed (`server.py`)** to view incoming packets and predictions live.

---

### Complete ESP32 Bridge Code (`hardware/esp32_bridge.ino`)

> Keep [`hardware/standalone_local.ino`](hardware/standalone_local.ino) as your standalone offline backup.

```cpp
/*
 * IoT Precision Smart Irrigation - ESP32 Bridge
 * Supports:
 *   1) Wi-Fi HTTP/HTTPS mode -> POST /predict to laptop/Render server ([AI] mode)
 *   2) Local threshold fallback [LOC] if Wi-Fi/server unreachable
 *   3) USB Serial fallback [SER] (set USE_WIFI_HTTP 0)
 *
 * Hardware wiring (confirmed):
 *   Soil Moisture AOUT : GPIO 34
 *   DHT22 DATA         : GPIO 4  (VCC -> 3V3, GND -> GND)
 *   Relay IN           : GPIO 25 (Active-HIGH relay)
 *   OLED I2C 0x3C      : SDA -> GPIO 21, SCL -> GPIO 22
 *
 * Serial commands (115200 baud, line ending = Newline or Both NL & CR):
 *   SET_WIFI <ssid> <password>
 *   SET_URL  <http://IP:5000/predict  OR  https://xxx.onrender.com/predict>
 *   GET_CONFIG
 */

#include <WiFi.h>
#include <WiFiClientSecure.h>
#include <HTTPClient.h>
#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>
#include <Preferences.h>

#define USE_WIFI_HTTP 1   // 1 = Wi-Fi HTTP/HTTPS to server, 0 = USB Serial JSON mode

#define SOIL_PIN   34
#define DHT_PIN    4
#define RELAY_PIN  25
#define DHT_TYPE   DHT22
#define SDA_PIN    21
#define SCL_PIN    22

const int RELAY_ON  = HIGH;
const int RELAY_OFF = LOW;

const int LOCAL_DRY_THRESHOLD = 200; // Above => DRY => Pump ON
const int LOCAL_WET_THRESHOLD = 80;  // Below => WET => Pump OFF

const unsigned long LOOP_INTERVAL_MS      = 2000;
const unsigned long MAX_PUMP_RUN_MS       = 15000;
const unsigned long SWITCH_COOLDOWN_MS    = 4000;
const unsigned long WIFI_RETRY_MS         = 30000;
const unsigned long WIFI_BOOT_TIMEOUT_MS  = 8000;
const unsigned long HTTP_TIMEOUT_MS       = 15000;

Adafruit_SSD1306 display(128, 64, &Wire, -1);
DHT dht(DHT_PIN, DHT_TYPE);
Preferences prefs;

String wifiSSID  = "";
String wifiPass  = "";
String serverUrl = "http://YOUR_SERVER_IP:5000/predict";

bool displayOK = false;
bool pumpOn    = false;
unsigned long pumpStartTime = 0;
unsigned long lastSwitch    = 0;
unsigned long lastLoopTime  = 0;
unsigned long lastWifiTry   = 0;
float lastPredSoil = 0.0;

void setPump(bool on) {
  unsigned long now = millis();
  if (on) {
    if (!pumpOn && (now - lastSwitch > SWITCH_COOLDOWN_MS)) {
      pumpOn = true;
      digitalWrite(RELAY_PIN, RELAY_ON);
      pumpStartTime = now;
    }
  } else {
    if (pumpOn) {
      pumpOn = false;
      digitalWrite(RELAY_PIN, RELAY_OFF);
      lastSwitch = now;
    }
  }
  if (pumpOn && (now - pumpStartTime > MAX_PUMP_RUN_MS)) {
    pumpOn = false;
    digitalWrite(RELAY_PIN, RELAY_OFF);
    lastSwitch = now;
  }
}

int readSoilStable() {
  int s[20];
  for (int i = 0; i < 20; i++) { s[i] = analogRead(SOIL_PIN); delay(5); }
  for (int i = 0; i < 19; i++) {
    for (int j = 0; j < 19 - i; j++) {
      if (s[j] > s[j + 1]) { int t = s[j]; s[j] = s[j + 1]; s[j + 1] = t; }
    }
  }
  long sum = 0;
  for (int i = 4; i < 16; i++) sum += s[i];
  return sum / 12;
}

float getJsonFloat(const String& json, const String& key) {
  String pattern = "\"" + key + "\"";
  int idx = json.indexOf(pattern);
  if (idx < 0) return NAN;
  int colon = json.indexOf(':', idx + pattern.length());
  if (colon < 0) return NAN;
  int i = colon + 1;
  while (i < (int)json.length() && (json[i] == ' ' || json[i] == '\t' || json[i] == '\n' || json[i] == '\r')) i++;
  int start = i;
  while (i < (int)json.length() && (isDigit(json[i]) || json[i] == '-' || json[i] == '.' || json[i] == 'e' || json[i] == 'E' || json[i] == '+')) i++;
  if (i == start) return NAN;
  return json.substring(start, i).toFloat();
}

int getJsonPumpState(const String& json) {
  if (json.indexOf("\"pump\":true") >= 0 || json.indexOf("\"pump\": true") >= 0) return 1;
  if (json.indexOf("\"pump\":false") >= 0 || json.indexOf("\"pump\": false") >= 0) return 0;
  int idx = json.indexOf("\"pump_command\"");
  if (idx >= 0) {
    if (json.indexOf("\"ON\"", idx) >= 0) return 1;
    if (json.indexOf("\"OFF\"", idx) >= 0) return 0;
  }
  return -1;
}

void updateOLED(int soilRaw, int soilPct, float temp, float hum, float pred, const String& modeTag) {
  if (!displayOK) return;
  display.clearDisplay();
  display.setTextSize(1);
  display.setTextColor(WHITE);
  display.setCursor(0, 0);  display.print("Soil:"); display.print(soilRaw); display.print(" ("); display.print(soilPct); display.println("%)");
  display.setCursor(0, 16); display.print("T:"); display.print(temp, 1); display.print("C H:"); display.print(hum, 0); display.println("%");
  display.setCursor(0, 32); display.print("P:"); display.print(pred, 0); display.print("% "); display.println(modeTag);
  display.setCursor(0, 50); display.print("PUMP: "); display.print(pumpOn ? "ON" : "OFF");
  display.display();
}

void connectWiFiWithTimeout() {
  if (wifiSSID.length() == 0) return;
  WiFi.mode(WIFI_STA);
  WiFi.begin(wifiSSID.c_str(), wifiPass.c_str());
  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start < WIFI_BOOT_TIMEOUT_MS)) delay(250);
}

void handleSerialCommands(String line) {
  line.trim();
  if (line.length() == 0) return;
  if (line.startsWith("SET_WIFI ")) {
    String rest = line.substring(9); rest.trim();
    int sp = rest.indexOf(' ');
    if (sp > 0) {
      wifiSSID = rest.substring(0, sp);
      wifiPass = rest.substring(sp + 1); wifiPass.trim();
      prefs.putString("ssid", wifiSSID); prefs.putString("pass", wifiPass);
      WiFi.disconnect(); connectWiFiWithTimeout();
      Serial.println(WiFi.status() == WL_CONNECTED ? "WiFi connected" : "WiFi failed (local mode)");
    } else Serial.println("Usage: SET_WIFI <ssid> <password>");
  } else if (line.startsWith("SET_URL ")) {
    serverUrl = line.substring(8); serverUrl.trim();
    prefs.putString("url", serverUrl);
    Serial.print("URL saved: "); Serial.println(serverUrl);
  } else if (line == "GET_CONFIG") {
    Serial.print("SSID: "); Serial.println(wifiSSID);
    Serial.print("URL : "); Serial.println(serverUrl);
    Serial.print("IP  : "); Serial.println(WiFi.localIP());
  }
}

void setup() {
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, RELAY_OFF);
  Serial.begin(115200); delay(200);
  analogReadResolution(12);
  analogSetPinAttenuation(SOIL_PIN, ADC_11db);

  prefs.begin("irrig", false);
  wifiSSID  = prefs.getString("ssid", "");
  wifiPass  = prefs.getString("pass", "");
  serverUrl = prefs.getString("url", serverUrl);

  Wire.begin(SDA_PIN, SCL_PIN);
  if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    displayOK = true;
    display.clearDisplay(); display.setTextSize(1); display.setTextColor(WHITE);
    display.setCursor(10, 25); display.println("Irrigation Ready"); display.display();
  }
  dht.begin();
#if USE_WIFI_HTTP
  connectWiFiWithTimeout();
#endif
}

void loop() {
  if (Serial.available()) handleSerialCommands(Serial.readStringUntil('\n'));
  unsigned long now = millis();
  if (now - lastLoopTime < LOOP_INTERVAL_MS) return;
  lastLoopTime = now;

  int soilRaw = readSoilStable();
  int soilPct = constrain(map(soilRaw, 900, 50, 0, 100), 0, 100);
  float temp = dht.readTemperature(); if (isnan(temp)) temp = 0.0;
  float hum  = dht.readHumidity();    if (isnan(hum))  hum  = 0.0;
  String modeTag = "[LOC]";

#if USE_WIFI_HTTP
  if (WiFi.status() != WL_CONNECTED && (now - lastWifiTry > WIFI_RETRY_MS)) {
    lastWifiTry = now;
    if (wifiSSID.length() > 0) { WiFi.disconnect(); WiFi.begin(wifiSSID.c_str(), wifiPass.c_str()); }
  }
  if (WiFi.status() == WL_CONNECTED && serverUrl.startsWith("http")) {
    HTTPClient http;
    WiFiClientSecure secureClient;
    http.setTimeout(HTTP_TIMEOUT_MS);
    http.setConnectTimeout(HTTP_TIMEOUT_MS);
    if (serverUrl.startsWith("https://")) { secureClient.setInsecure(); http.begin(secureClient, serverUrl); }
    else { http.begin(serverUrl); }
    http.addHeader("Content-Type", "application/json");
    String payload = "{\"soil\":" + String(soilRaw) + ",\"soil_pct\":" + String(soilPct) +
                     ",\"is_raw_adc\":true,\"temp\":" + String(temp, 2) + ",\"hum\":" + String(hum, 2) + "}";
    int code = http.POST(payload);
    if (code == 200) {
      String resp = http.getString();
      float pred = getJsonFloat(resp, "predicted_soil");
      if (!isnan(pred)) lastPredSoil = pred;
      int pumpCmd = getJsonPumpState(resp);
      if (pumpCmd == 1) setPump(true);
      else if (pumpCmd == 0) setPump(false);
      modeTag = "[AI]";
    } else {
      if (soilRaw > LOCAL_DRY_THRESHOLD) setPump(true);
      else if (soilRaw < LOCAL_WET_THRESHOLD) setPump(false);
      lastPredSoil = soilPct;
    }
    http.end();
  } else {
    if (soilRaw > LOCAL_DRY_THRESHOLD) setPump(true);
    else if (soilRaw < LOCAL_WET_THRESHOLD) setPump(false);
    lastPredSoil = soilPct;
  }
#else
  String outJson = "{\"soil\":" + String(soilRaw) + ",\"soil_pct\":" + String(soilPct) +
                   ",\"is_raw_adc\":true,\"temp\":" + String(temp, 2) + ",\"hum\":" + String(hum, 2) + "}";
  Serial.println(outJson);
  unsigned long waitStart = millis();
  while (millis() - waitStart < 500) {
    if (Serial.available()) {
      String reply = Serial.readStringUntil('\n'); reply.trim();
      if (reply == "ON" || reply.indexOf("\"pump\":true") >= 0) { setPump(true); break; }
      else if (reply == "OFF" || reply.indexOf("\"pump\":false") >= 0) { setPump(false); break; }
    }
  }
  modeTag = "[SER]";
#endif

  if (pumpOn && (millis() - pumpStartTime > MAX_PUMP_RUN_MS)) setPump(false);
  updateOLED(soilRaw, soilPct, temp, hum, lastPredSoil, modeTag);

  Serial.print("Soil: "); Serial.print(soilRaw);
  Serial.print(" | Temp: "); Serial.print(temp, 2);
  Serial.print(" | Hum: "); Serial.print(hum, 2);
  Serial.print(" | Pred: "); Serial.print(lastPredSoil, 1);
  Serial.print(" | Pump: "); Serial.print(pumpOn ? "ON" : "OFF");
  Serial.print(" | Mode: "); Serial.println(modeTag);
}
```

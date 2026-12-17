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
 * Required Arduino Libraries:
 *   1. Adafruit SSD1306
 *   2. Adafruit GFX Library
 *   3. DHT sensor library (by Adafruit + Adafruit Unified Sensor)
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

// ================= MODE =================
#define USE_WIFI_HTTP 1   // 1 = Wi-Fi HTTP/HTTPS to server, 0 = USB Serial JSON mode

// ================= PINS =================
#define SOIL_PIN   34
#define DHT_PIN    4
#define RELAY_PIN  25
#define DHT_TYPE   DHT22
#define SDA_PIN    21
#define SCL_PIN    22

// ================= RELAY (Active-HIGH) =================
const int RELAY_ON  = HIGH;
const int RELAY_OFF = LOW;

// ================= LOCAL FALLBACK THRESHOLDS =================
const int LOCAL_DRY_THRESHOLD = 200; // Above => DRY => Pump ON
const int LOCAL_WET_THRESHOLD = 80;  // Below => WET => Pump OFF

// ================= SAFETY TIMING =================
const unsigned long LOOP_INTERVAL_MS      = 2000;  // 2s between packets
const unsigned long MAX_PUMP_RUN_MS       = 15000; // Hard safety cap 15s
const unsigned long SWITCH_COOLDOWN_MS    = 4000;  // 4s cooldown
const unsigned long WIFI_RETRY_MS         = 30000; // Retry Wi-Fi every 30s
const unsigned long WIFI_BOOT_TIMEOUT_MS  = 8000;  // Max 8s wait at boot
const unsigned long HTTP_TIMEOUT_MS       = 15000; // Render cold-start tolerance

// ================= OBJECTS =================
Adafruit_SSD1306 display(128, 64, &Wire, -1);
DHT dht(DHT_PIN, DHT_TYPE);
Preferences prefs;

// ================= STATE =================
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

// ================= HELPERS =================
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

  // Hard safety: force off if max run exceeded
  if (pumpOn && (now - pumpStartTime > MAX_PUMP_RUN_MS)) {
    pumpOn = false;
    digitalWrite(RELAY_PIN, RELAY_OFF);
    lastSwitch = now;
  }
}

int readSoilStable() {
  int s[20];
  for (int i = 0; i < 20; i++) {
    s[i] = analogRead(SOIL_PIN);
    delay(5);
  }
  for (int i = 0; i < 19; i++) {
    for (int j = 0; j < 19 - i; j++) {
      if (s[j] > s[j + 1]) {
        int t = s[j]; s[j] = s[j + 1]; s[j + 1] = t;
      }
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

// Returns 1 = ON, 0 = OFF, -1 = unknown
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

  display.setCursor(0, 0);
  display.print("Soil:");
  display.print(soilRaw);
  display.print(" (");
  display.print(soilPct);
  display.println("%)");

  display.setCursor(0, 16);
  display.print("T:");
  display.print(temp, 1);
  display.print("C H:");
  display.print(hum, 0);
  display.println("%");

  display.setCursor(0, 32);
  display.print("P:");
  display.print(pred, 0);
  display.print("% ");
  display.println(modeTag);

  display.setCursor(0, 50);
  display.print("PUMP: ");
  display.print(pumpOn ? "ON" : "OFF");

  display.display();
}

void connectWiFiWithTimeout() {
  if (wifiSSID.length() == 0) return;

  WiFi.mode(WIFI_STA);
  WiFi.begin(wifiSSID.c_str(), wifiPass.c_str());

  unsigned long start = millis();
  while (WiFi.status() != WL_CONNECTED && (millis() - start < WIFI_BOOT_TIMEOUT_MS)) {
    delay(250);
  }
}

void handleSerialCommands(String line) {
  line.trim();
  if (line.length() == 0) return;

  if (line.startsWith("SET_WIFI ")) {
    String rest = line.substring(9);
    rest.trim();
    int sp = rest.indexOf(' ');
    if (sp > 0) {
      wifiSSID = rest.substring(0, sp);
      wifiPass = rest.substring(sp + 1);
      wifiPass.trim();
      prefs.putString("ssid", wifiSSID);
      prefs.putString("pass", wifiPass);
      Serial.println("WiFi saved. Reconnecting...");
      WiFi.disconnect();
      connectWiFiWithTimeout();
      Serial.println(WiFi.status() == WL_CONNECTED ? "WiFi connected" : "WiFi failed (local mode)");
    } else {
      Serial.println("Usage: SET_WIFI <ssid> <password>");
    }
  } else if (line.startsWith("SET_URL ")) {
    serverUrl = line.substring(8);
    serverUrl.trim();
    prefs.putString("url", serverUrl);
    Serial.print("URL saved: ");
    Serial.println(serverUrl);
  } else if (line == "GET_CONFIG") {
    Serial.print("SSID: "); Serial.println(wifiSSID);
    Serial.print("URL : "); Serial.println(serverUrl);
    Serial.print("IP  : "); Serial.println(WiFi.localIP());
  }
}

void setup() {
  // Relay safe OFF first
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, RELAY_OFF);

  Serial.begin(115200);
  delay(200);

  analogReadResolution(12);
  analogSetPinAttenuation(SOIL_PIN, ADC_11db);

  // Load saved Wi-Fi & URL from NVS
  prefs.begin("irrig", false);
  wifiSSID  = prefs.getString("ssid", "");
  wifiPass  = prefs.getString("pass", "");
  serverUrl = prefs.getString("url", serverUrl);

  // Non-blocking OLED init
  Wire.begin(SDA_PIN, SCL_PIN);
  if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    displayOK = true;
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(WHITE);
    display.setCursor(10, 25);
    display.println("Irrigation Ready");
    display.display();
    Serial.println("OLED: OK");
  } else {
    displayOK = false;
    Serial.println("OLED: NOT DETECTED (continuing without OLED)");
  }

  dht.begin();

#if USE_WIFI_HTTP
  connectWiFiWithTimeout();
  Serial.print("WiFi status: ");
  Serial.println(WiFi.status() == WL_CONNECTED ? "CONNECTED" : "OFFLINE (LOCAL FALLBACK)");
#else
  Serial.println("USB SERIAL MODE READY");
#endif
}

void loop() {
  // Always read serial commands for SET_WIFI / SET_URL / GET_CONFIG
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    handleSerialCommands(line);
  }

  unsigned long now = millis();
  if (now - lastLoopTime < LOOP_INTERVAL_MS) return;
  lastLoopTime = now;

  // Read sensors
  int soilRaw = readSoilStable();
  int soilPct = map(soilRaw, 900, 50, 0, 100);
  soilPct = constrain(soilPct, 0, 100);

  float temp = dht.readTemperature();
  float hum  = dht.readHumidity();
  if (isnan(temp)) temp = 0.0;
  if (isnan(hum))  hum  = 0.0;

  String modeTag = "[LOC]";

#if USE_WIFI_HTTP
  // Retry Wi-Fi periodically if disconnected
  if (WiFi.status() != WL_CONNECTED && (now - lastWifiTry > WIFI_RETRY_MS)) {
    lastWifiTry = now;
    if (wifiSSID.length() > 0) {
      WiFi.disconnect();
      WiFi.begin(wifiSSID.c_str(), wifiPass.c_str());
    }
  }

  if (WiFi.status() == WL_CONNECTED && serverUrl.startsWith("http")) {
    HTTPClient http;
    WiFiClientSecure secureClient;
    http.setTimeout(HTTP_TIMEOUT_MS);
    http.setConnectTimeout(HTTP_TIMEOUT_MS);

    if (serverUrl.startsWith("https://")) {
      secureClient.setInsecure();
      http.begin(secureClient, serverUrl);
    } else {
      http.begin(serverUrl);
    }
    http.addHeader("Content-Type", "application/json");

    String payload = "{\"soil\":" + String(soilRaw) +
                     ",\"soil_pct\":" + String(soilPct) +
                     ",\"is_raw_adc\":true" +
                     ",\"temp\":" + String(temp, 2) +
                     ",\"hum\":" + String(hum, 2) + "}";

    int code = http.POST(payload);
    if (code == 200) {
      String resp = http.getString();
      Serial.print("Server resp: ");
      Serial.println(resp);

      float pred = getJsonFloat(resp, "predicted_soil");
      if (!isnan(pred)) lastPredSoil = pred;

      int pumpCmd = getJsonPumpState(resp);
      if (pumpCmd == 1) setPump(true);
      else if (pumpCmd == 0) setPump(false);

      modeTag = "[AI]";
    } else {
      // Fallback to local thresholds
      if (soilRaw > LOCAL_DRY_THRESHOLD) setPump(true);
      else if (soilRaw < LOCAL_WET_THRESHOLD) setPump(false);
      lastPredSoil = soilPct;
      modeTag = "[LOC]";
    }
    http.end();
  } else {
    // Offline local thresholds
    if (soilRaw > LOCAL_DRY_THRESHOLD) setPump(true);
    else if (soilRaw < LOCAL_WET_THRESHOLD) setPump(false);
    lastPredSoil = soilPct;
    modeTag = "[LOC]";
  }

#else
  // ================= USB SERIAL MODE =================
  String outJson = "{\"soil\":" + String(soilRaw) +
                   ",\"soil_pct\":" + String(soilPct) +
                   ",\"is_raw_adc\":true" +
                   ",\"temp\":" + String(temp, 2) +
                   ",\"hum\":" + String(hum, 2) + "}";
  Serial.println(outJson);

  // Wait briefly for reply from serial_bridge.py
  unsigned long waitStart = millis();
  while (millis() - waitStart < 500) {
    if (Serial.available()) {
      String reply = Serial.readStringUntil('\n');
      reply.trim();
      if (reply == "ON" || reply.indexOf("\"pump\":true") >= 0) {
        setPump(true);
        break;
      } else if (reply == "OFF" || reply.indexOf("\"pump\":false") >= 0) {
        setPump(false);
        break;
      }
      float pred = getJsonFloat(reply, "predicted_soil");
      if (!isnan(pred)) lastPredSoil = pred;
    }
  }
  modeTag = "[SER]";
#endif

  // Local safety cap even in AI mode
  if (pumpOn && (millis() - pumpStartTime > MAX_PUMP_RUN_MS)) {
    setPump(false);
  }

  // Mirror to OLED
  updateOLED(soilRaw, soilPct, temp, hum, lastPredSoil, modeTag);

  // Helpful serial log (also parsed by serial_bridge.py)
  Serial.print("Soil: "); Serial.print(soilRaw);
  Serial.print(" | Temp: "); Serial.print(temp, 2);
  Serial.print(" | Hum: "); Serial.print(hum, 2);
  Serial.print(" | Pred: "); Serial.print(lastPredSoil, 1);
  Serial.print(" | Pump: "); Serial.print(pumpOn ? "ON" : "OFF");
  Serial.print(" | Mode: "); Serial.println(modeTag);
}

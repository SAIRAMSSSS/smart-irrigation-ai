/*
 * ESP32 Drop-In Bridge Sketch for Precision Smart Irrigation
 * Matches exact physical prototype wiring from standalone_local.ino:
 *   SDA=21, SCL=22, SOIL_PIN=34, RELAY_PIN=25 (Active-HIGH), DHT_PIN=4 (DHT22)
 *
 * Designed for EASY remote linking when the ESP32 is with another person/teammate:
 *   - Supports BOTH http:// (same Wi-Fi/hotspot) AND https:// (Cloudflare Tunnel / Cloud Server)
 *   - Runtime configuration via Serial Monitor (saved to ESP32 Flash Preferences - NO reflashing!):
 *       SET_URL https://xxxx.trycloudflare.com/predict
 *       SET_WIFI MyHotspot MyPassword
 *       SHOW_CFG
 *       RESET_CFG
 *   - Mode toggle:
 *       USE_WIFI_HTTP 1 : Wi-Fi HTTP/HTTPS POST to ML server
 *       USE_WIFI_HTTP 0 : USB Serial fallback (serial_bridge.py)
 *   - Failsafe: Falls back automatically to local DRY_THRESHOLD/WET_THRESHOLD hysteresis
 *     and always enforces MAX_PUMP_RUN_MS (8000 ms) locally.
 */

#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>

#define USE_WIFI_HTTP 1   // Set to 0 for USB Serial fallback (serial_bridge.py)

#if USE_WIFI_HTTP
  #include <WiFi.h>
  #include <WiFiClientSecure.h>
  #include <HTTPClient.h>
  #include <Preferences.h>

  // Default placeholders (override anytime via Serial Monitor: SET_WIFI / SET_URL)
  const char* DEFAULT_WIFI_SSID     = "YOUR_HOTSPOT_OR_WIFI";
  const char* DEFAULT_WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";
  const char* DEFAULT_SERVER_URL    = "http://YOUR_SERVER_OR_TUNNEL_URL:5000/predict";

  Preferences prefs;
  String wifiSsid;
  String wifiPass;
  String serverUrl;
#endif

// --- PIN DEFINITIONS (Matches standalone hardware rig) ---
#define SDA_PIN   21
#define SCL_PIN   22
#define SOIL_PIN  34
#define RELAY_PIN 25
#define DHT_PIN   4
#define DHT_TYPE  DHT22

const int RELAY_ON  = HIGH;
const int RELAY_OFF = LOW;

// --- LOCAL FAILSAFE THRESHOLDS ---
const int DRY_THRESHOLD = 200;
const int WET_THRESHOLD = 60;
const unsigned long MAX_PUMP_RUN_MS = 8000;
const unsigned long SWITCH_COOLDOWN = 4000;
const unsigned long WIFI_RETRY_MS   = 15000;

Adafruit_SSD1306 display(128, 64, &Wire, -1);
DHT dht(DHT_PIN, DHT_TYPE);

bool pumpOn = false;
bool displayOK = false;
bool serverConnected = false;
float predictedSoilPct = -1.0;
unsigned long pumpStartTime = 0;
unsigned long lastSwitch = 0;
unsigned long lastWifiRetry = 0;

int readSoilStable() {
  int s[20];
  for (int i = 0; i < 20; i++) {
    s[i] = analogRead(SOIL_PIN);
    delay(5);
  }
  for (int i = 0; i < 19; i++) {
    for (int j = 0; j < 19 - i; j++) {
      if (s[j] > s[j + 1]) { int t = s[j]; s[j] = s[j + 1]; s[j + 1] = t; }
    }
  }
  long sum = 0;
  for (int i = 4; i < 16; i++) sum += s[i];
  return sum / 12;
}

void setPump(bool wantOn) {
  if (wantOn && !pumpOn && (millis() - lastSwitch > SWITCH_COOLDOWN)) {
    pumpOn = true;
    digitalWrite(RELAY_PIN, RELAY_ON);
    pumpStartTime = millis();
  } else if (!wantOn && pumpOn) {
    pumpOn = false;
    digitalWrite(RELAY_PIN, RELAY_OFF);
    lastSwitch = millis();
  }
}

float parsePredictedSoil(const String& resp) {
  int keyIdx = resp.indexOf("\"predicted_soil\"");
  if (keyIdx < 0) return -1.0;
  int colonIdx = resp.indexOf(':', keyIdx);
  if (colonIdx < 0) return -1.0;
  int endIdx = resp.indexOf(',', colonIdx + 1);
  if (endIdx < 0) endIdx = resp.indexOf('}', colonIdx + 1);
  if (endIdx < 0) return -1.0;
  String numStr = resp.substring(colonIdx + 1, endIdx);
  numStr.trim();
  return numStr.toFloat();
}

#if USE_WIFI_HTTP
void connectWifi() {
  WiFi.disconnect(true);
  WiFi.mode(WIFI_STA);
  WiFi.begin(wifiSsid.c_str(), wifiPass.c_str());
  Serial.print("Connecting Wi-Fi: ");
  Serial.println(wifiSsid);
  unsigned long t0 = millis();
  while (WiFi.status() != WL_CONNECTED && millis() - t0 < 10000) {
    delay(300);
    Serial.print(".");
  }
  Serial.println(WiFi.status() == WL_CONNECTED ? "\nWi-Fi OK" : "\nWi-Fi offline (local fallback)");
}

void handleSerialConfigCommands() {
  while (Serial.available()) {
    String cmd = Serial.readStringUntil('\n');
    cmd.trim();
    if (cmd.startsWith("SET_URL ")) {
      serverUrl = cmd.substring(8);
      serverUrl.trim();
      prefs.putString("url", serverUrl);
      Serial.println("Saved SERVER_URL: " + serverUrl);
    } else if (cmd.startsWith("SET_WIFI ")) {
      String rest = cmd.substring(9);
      rest.trim();
      int sp = rest.indexOf(' ');
      if (sp > 0) {
        wifiSsid = rest.substring(0, sp);
        wifiPass = rest.substring(sp + 1);
        wifiPass.trim();
        prefs.putString("ssid", wifiSsid);
        prefs.putString("pass", wifiPass);
        Serial.println("Saved Wi-Fi SSID: " + wifiSsid);
        connectWifi();
      } else {
        Serial.println("Usage: SET_WIFI <ssid> <password>");
      }
    } else if (cmd == "SHOW_CFG") {
      Serial.println("SSID: " + wifiSsid);
      Serial.println("URL:  " + serverUrl);
    } else if (cmd == "RESET_CFG") {
      prefs.clear();
      wifiSsid = DEFAULT_WIFI_SSID;
      wifiPass = DEFAULT_WIFI_PASSWORD;
      serverUrl = DEFAULT_SERVER_URL;
      Serial.println("Config reset to defaults.");
      connectWifi();
    }
  }
}
#endif

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(SOIL_PIN, ADC_11db);
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, RELAY_OFF);

  Wire.begin(SDA_PIN, SCL_PIN);
  if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    displayOK = true;
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(WHITE);
    display.setCursor(0, 20);
    display.println("Smart Irrigation");
    display.println("Bridge Ready");
    display.display();
  }
  dht.begin();

#if USE_WIFI_HTTP
  prefs.begin("irrig-cfg", false);
  wifiSsid  = prefs.getString("ssid", DEFAULT_WIFI_SSID);
  wifiPass  = prefs.getString("pass", DEFAULT_WIFI_PASSWORD);
  serverUrl = prefs.getString("url", DEFAULT_SERVER_URL);
  Serial.println("Commands: SET_URL <url> | SET_WIFI <ssid> <pass> | SHOW_CFG");
  connectWifi();
#endif
}

void loop() {
#if USE_WIFI_HTTP
  handleSerialConfigCommands();
#endif

  int soilRaw = readSoilStable();
  float temp = dht.readTemperature();
  float hum  = dht.readHumidity();
  if (isnan(temp)) temp = 25.0;
  if (isnan(hum))  hum  = 60.0;

  String jsonPayload = "{\"soil\":" + String(soilRaw) +
                       ",\"temp\":" + String(temp, 2) +
                       ",\"hum\":" + String(hum, 2) +
                       ",\"is_raw_adc\":true}";

  bool gotRemoteDecision = false;
  bool remotePump = false;

#if USE_WIFI_HTTP
  if (WiFi.status() != WL_CONNECTED && (millis() - lastWifiRetry > WIFI_RETRY_MS)) {
    lastWifiRetry = millis();
    WiFi.reconnect();
  }

  if (WiFi.status() == WL_CONNECTED && serverUrl.startsWith("http")) {
    HTTPClient http;
    WiFiClientSecure secureClient;
    int code = -1;

    if (serverUrl.startsWith("https://")) {
      secureClient.setInsecure();  // Allows Cloudflare Quick Tunnel / self-signed HTTPS
      http.begin(secureClient, serverUrl);
    } else {
      http.begin(serverUrl);
    }

    http.addHeader("Content-Type", "application/json");
    http.setTimeout(3500);
    code = http.POST(jsonPayload);
    if (code == 200) {
      String resp = http.getString();
      gotRemoteDecision = true;
      serverConnected = true;
      remotePump = (resp.indexOf("\"pump\":true") >= 0 || resp.indexOf("\"pump\": true") >= 0);
      float parsedPred = parsePredictedSoil(resp);
      if (parsedPred >= 0.0) predictedSoilPct = parsedPred;
      Serial.println("SERVER -> " + resp);
    } else {
      serverConnected = false;
      Serial.println("HTTP ERR: " + String(code));
    }
    http.end();
  }
#else
  // USB Serial fallback mode: send JSON, read "ON" or "OFF" from serial_bridge.py
  Serial.println(jsonPayload);
  unsigned long waitStart = millis();
  while (millis() - waitStart < 800) {
    if (Serial.available()) {
      String cmd = Serial.readStringUntil('\n');
      cmd.trim();
      if (cmd == "ON")  { gotRemoteDecision = true; serverConnected = true; remotePump = true; break; }
      if (cmd == "OFF") { gotRemoteDecision = true; serverConnected = true; remotePump = false; break; }
    }
  }
#endif

  // Apply remote ML decision, or fallback cleanly to local threshold hysteresis
  if (gotRemoteDecision) {
    setPump(remotePump);
  } else {
    serverConnected = false;
    predictedSoilPct = -1.0;
    if (!pumpOn && soilRaw > DRY_THRESHOLD) setPump(true);
    if (pumpOn && soilRaw < WET_THRESHOLD)  setPump(false);
  }

  // Hardware safety timeout (always enforced locally)
  if (pumpOn && (millis() - pumpStartTime > MAX_PUMP_RUN_MS)) {
    setPump(false);
  }

  if (displayOK) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(WHITE);
    display.setCursor(0, 0);
    display.print("Soil: "); display.print(soilRaw);
    if (predictedSoilPct >= 0.0) {
      display.print(" P:"); display.print(predictedSoilPct, 0); display.print("%");
    }
    display.println();
    display.setCursor(0, 16); display.print("Temp: "); display.print(temp, 1); display.println(" C");
    display.setCursor(0, 32); display.print("Hum:  "); display.print(hum, 1); display.println(" %");
    display.setCursor(0, 48);
    display.print("PUMP: "); display.print(pumpOn ? "ON " : "OFF ");
    display.println(serverConnected ? "[AI]" : "[LOC]");
    display.display();
  }

  delay(1500);
}

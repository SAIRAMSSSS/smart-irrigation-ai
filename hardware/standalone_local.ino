#include <Wire.h>
#include <Adafruit_GFX.h>
#include <Adafruit_SSD1306.h>
#include <DHT.h>

// --- PIN DEFINITIONS ---
#define SDA_PIN 21
#define SCL_PIN 22
#define SOIL_PIN 34
#define RELAY_PIN 25          // Physical solder on D25
#define DHT_PIN 4
#define DHT_TYPE DHT22

// --- RELAY POLARITY (Active-HIGH relay) ---
const int RELAY_ON  = HIGH;
const int RELAY_OFF = LOW;

// --- SOIL THRESHOLDS ---
// Water ≈ 0, damp towel ≈ 50-200, dry air/desk ≈ 200-900
const int DRY_THRESHOLD = 200;  // Above this => DRY => Pump ON
const int WET_THRESHOLD = 60;   // Below this => WET => Pump OFF

// --- PUMP SAFETY TIMING ---
const unsigned long MAX_PUMP_RUN_MS = 8000;  // Max 8 sec continuous
const unsigned long SWITCH_COOLDOWN = 4000;  // 4 sec cooldown

Adafruit_SSD1306 display(128, 64, &Wire, -1);
DHT dht(DHT_PIN, DHT_TYPE);

bool pumpOn = false;
bool displayOK = false;
unsigned long pumpStartTime = 0;
unsigned long lastSwitch = 0;

int readSoilStable() {
  int s[20];
  for (int i = 0; i < 20; i++) {
    s[i] = analogRead(SOIL_PIN);
    delay(5);
  }
  // Sort ascending
  for (int i = 0; i < 19; i++) {
    for (int j = 0; j < 19 - i; j++) {
      if (s[j] > s[j + 1]) {
        int t = s[j];
        s[j] = s[j + 1];
        s[j + 1] = t;
      }
    }
  }
  // Average middle 12 readings
  long sum = 0;
  for (int i = 4; i < 16; i++) sum += s[i];
  return sum / 12;
}

void setup() {
  Serial.begin(115200);
  analogReadResolution(12);
  analogSetPinAttenuation(SOIL_PIN, ADC_11db);

  // Relay setup
  pinMode(RELAY_PIN, OUTPUT);
  digitalWrite(RELAY_PIN, RELAY_OFF);

  // I2C + OLED
  Wire.begin(SDA_PIN, SCL_PIN);
  if (display.begin(SSD1306_SWITCHCAPVCC, 0x3C)) {
    displayOK = true;
    Serial.println("OLED: OK");
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(WHITE);
    display.setCursor(10, 25);
    display.println("Starting...");
    display.display();
  } else {
    displayOK = false;
    Serial.println("OLED: NOT DETECTED");
  }

  dht.begin();

  // --- STARTUP PUMP TEST (1.5 sec) ---
  Serial.println(">>> Startup pump test ON");
  digitalWrite(RELAY_PIN, RELAY_ON);
  delay(1500);
  digitalWrite(RELAY_PIN, RELAY_OFF);
  Serial.println(">>> Startup pump test OFF");

  Serial.println("System Ready");
  delay(500);
}

void loop() {
  int soilRaw = readSoilStable();

  // Turn pump ON if dry
  if (!pumpOn && soilRaw > DRY_THRESHOLD && (millis() - lastSwitch > SWITCH_COOLDOWN)) {
    pumpOn = true;
    digitalWrite(RELAY_PIN, RELAY_ON);
    pumpStartTime = millis();
    Serial.println(">>> PUMP ON (Soil DRY)");
  }

  // Turn pump OFF if wet or safety timeout
  if (pumpOn) {
    if (soilRaw < WET_THRESHOLD || (millis() - pumpStartTime > MAX_PUMP_RUN_MS)) {
      pumpOn = false;
      digitalWrite(RELAY_PIN, RELAY_OFF);
      lastSwitch = millis();
      Serial.println(">>> PUMP OFF");
    }
  }

  // Read DHT22
  float temp = dht.readTemperature();
  float hum = dht.readHumidity();
  bool dhtError = isnan(temp) || isnan(hum);

  // Serial Monitor
  Serial.print("Soil: "); Serial.print(soilRaw);
  Serial.print(" | Temp: "); Serial.print(dhtError ? 0 : temp);
  Serial.print(" | Hum: "); Serial.print(dhtError ? 0 : hum);
  Serial.print(" | Pump: "); Serial.println(pumpOn ? "ON" : "OFF");

  // OLED
  if (displayOK) {
    display.clearDisplay();
    display.setTextSize(1);
    display.setTextColor(WHITE);

    display.setCursor(0, 0);
    display.print("Soil: "); display.println(soilRaw);

    display.setCursor(0, 18);
    display.print("Temp: ");
    if (dhtError) display.println("--");
    else { display.print(temp); display.println(" C"); }

    display.setCursor(0, 34);
    display.print("Hum:  ");
    if (dhtError) display.println("--");
    else { display.print(hum); display.println(" %"); }

    display.setCursor(0, 52);
    display.print("PUMP: "); display.println(pumpOn ? "ON" : "OFF");

    display.display();
  }

  delay(1500);
}
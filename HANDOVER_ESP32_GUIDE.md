# ESP32 Remote Link Guide (For Hardware Unit Holder)

This guide is for the person holding the physical **ESP32 + Capacitive Soil + DHT22 + 0.96" OLED + Relay + 12V Pump** unit. You do **not** need Python or TensorFlow installed on your computer.

---

## Required Arduino Libraries (Only 3)

Install via Arduino IDE → **Sketch → Include Library → Manage Libraries**:
1. **Adafruit SSD1306**
2. **Adafruit GFX Library**
3. **DHT sensor library** (by Adafruit + **Adafruit Unified Sensor**)

*(No `ArduinoJson` library required — JSON parsing is built in.)*

---

## Step 1: Flash Once (`hardware/esp32_bridge.ino`)

1. Open `hardware/esp32_bridge.ino` in Arduino IDE.
   - *(Keep `hardware/standalone_local.ino` as your 100% offline local threshold backup.)*
2. Confirm wiring:
   - Soil Moisture AOUT: `GPIO 34`
   - DHT22 DATA: `GPIO 4` (`VCC -> 3V3`, `GND -> GND`)
   - Relay IN (**Active-HIGH**): `GPIO 25`
   - OLED I2C (`0x3C`): `SDA -> GPIO 21`, `SCL -> GPIO 22`
3. Select **Board: ESP32 Dev Module** and click **Upload** once.

---

## Step 2: Configure Wi-Fi & Server URL (No Reflashing Needed)

1. Open **Tools → Serial Monitor** at **`115200` baud**.
2. Set line ending to **Newline** (or **Both NL & CR**).
3. Paste these two commands (saved permanently in ESP32 NVS flash):
   ```text
   SET_WIFI YourHotspotName YourHotspotPassword
   SET_URL https://your-service.onrender.com/predict
   ```
   *(If using your laptop on the same hotspot instead of Render, use `http://<YOUR_LAPTOP_IP>:5000/predict`.)*
4. Type `GET_CONFIG` to verify the saved SSID, URL, and ESP32 IP.

---

## Step 3: Verify Operation

- **OLED Display:**
  - Line 1: `Soil:<adc> (<pct>%)`
  - Line 2: `T:<temp>C H:<hum>%`
  - Line 3: `P:<pred>% [AI]` (or `[LOC]` if Wi-Fi/server is unreachable, `[SER]` in USB mode)
  - Line 4: `PUMP: ON` / `PUMP: OFF`
- **Hard Safety:** Even in `[AI]` mode, the ESP32 locally enforces `MAX_PUMP_RUN_MS = 15000` (15s cap) and `SWITCH_COOLDOWN_MS = 4000`, and automatically falls back to `[LOC]` thresholds (`DRY > 200`, `WET < 80`) if disconnected.

---

## Optional: USB Serial Fallback (No Wi-Fi Needed)

1. Change `#define USE_WIFI_HTTP 0` in `hardware/esp32_bridge.ino` and upload.
2. Close Arduino Serial Monitor, plug the ESP32 into the laptop running the ML repo, and run:
   ```bash
   python serial_bridge.py --port /dev/ttyUSB0 --baud 115200
   ```

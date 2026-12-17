# ESP32 Remote Link Guide (For Hardware Unit Holder)

This guide is for the person holding the physical **ESP32 + Capacitive Soil + DHT22 + 0.96" OLED + Relay + 12V Pump** unit. You do **not** need to install Python or TensorFlow on your computer.

---

## 1. Flash Once (`hardware/esp32_bridge.ino`)

1. Open `hardware/esp32_bridge.ino` in Arduino IDE.
   - *(Keep `hardware/standalone_local.ino` as your 100% offline local backup.)*
2. Verify the pinout matches your rig:
   - Soil Sensor: `GPIO 34` | DHT22: `GPIO 4` | Relay (Active-HIGH): `GPIO 25` | OLED (`0x3C`): `SDA 21`, `SCL 22`
3. Upload `hardware/esp32_bridge.ino` to the ESP32.

---

## 2. Connect Without Reflashing (Serial Monitor Setup)

Open Arduino **Serial Monitor** at `115200` baud and type these two commands (saved permanently in ESP32 flash `Preferences`):

```text
SET_WIFI YourHotspotName YourHotspotPassword
SET_URL https://xxxx.trycloudflare.com/predict
```

*(Replace `https://xxxx.trycloudflare.com/predict` with the public tunnel URL or local server URL shared by the ML server host.)*

Useful Serial Monitor commands:
- `SHOW_CFG` — prints saved Wi-Fi SSID and server URL
- `RESET_CFG` — clears saved settings back to defaults

---

## 3. What You Will See on the OLED & Serial Monitor

- When connected to the ML server:
  - OLED top line shows `Soil: <adc> P:<pred>%`
  - OLED bottom line shows `PUMP: ON [AI]` or `PUMP: OFF [AI]`
  - Serial Monitor prints `SERVER -> {"predicted_soil":..., "pump":true/false, ...}`
- If Wi-Fi or the remote server is offline:
  - OLED bottom line switches to `[LOC]` and safely runs local threshold control (`DRY_THRESHOLD=200`, `WET_THRESHOLD=60`, `8s` max pump safety timeout).

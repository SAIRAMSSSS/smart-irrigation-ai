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

### Option 1: Easiest Remote Link (ESP32 is With Another Person — Any Wi-Fi)
1. Run the one-command tunnel launcher on your laptop:
   ```bash
   ./scripts/expose_for_esp32.sh
   ```
   It starts `server.py` (`:5000`), `dashboard.py` (`:8501`), and opens a public `https://xxxx.trycloudflare.com` URL.
2. Send your teammate [HANDOVER_ESP32_GUIDE.md](HANDOVER_ESP32_GUIDE.md) and the printed `SET_URL https://xxxx.trycloudflare.com/predict` command.
   - They flash [hardware/esp32_bridge.ino](hardware/esp32_bridge.ino) **once** and set Wi-Fi + URL in Arduino Serial Monitor (`SET_WIFI` / `SET_URL`) with zero reflashing!
   - Alternatively, deploy `server.py` permanently via `Dockerfile` / `render.yaml`.

### Option 2: Same Hotspot / LAN Wi-Fi Mode
1. Start the inference server on your laptop/hotspot network:
   ```bash
   python server.py --port 5000
   ```
   *(If `ufw` firewall is active, run `sudo ufw allow 5000/tcp` and ensure hotspot AP isolation is OFF.)*
2. Flash [hardware/esp32_bridge.ino](hardware/esp32_bridge.ino) onto the client ESP32 (with `USE_WIFI_HTTP 1` and `SET_WIFI` / `SET_URL http://<YOUR_LAPTOP_IP>:5000/predict`).
3. The ESP32 POSTs `{"soil": 215, "temp": 29.1, "hum": 58.0, "is_raw_adc": true}` to `POST /predict` and receives:
   ```json
   {
     "predicted_soil": 34.12,
     "pump": true,
     "pump_command": "ON",
     "status": "DRY",
     "next_irrigation": "Immediate (...)",
     "recommended_water_liters": 5.6,
     "recommended_duration_sec": 168
   }
   ```
4. View incoming client ESP32 packets live in the dashboard (`streamlit run dashboard.py` → select **Client ESP32 Server Feed (`server.py`)**).

### Option 3: Zero-Wi-Fi USB Serial Fallback
1. Set `#define USE_WIFI_HTTP 0` in `hardware/esp32_bridge.ino` (or use the original `hardware/standalone_local.ino` serial output).
2. Run on your laptop:
   ```bash
   python serial_bridge.py --port /dev/ttyUSB0 --baud 115200
   # Or test without hardware attached:
   python serial_bridge.py --simulate
   ```
3. `serial_bridge.py` reads each serial packet, runs the ML model, and writes `ON` or `OFF` back over USB serial to actuate the relay.

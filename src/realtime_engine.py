"""Real-time telemetry streaming engine for live ESP32 USB serial and physics simulation.

Provides:
    - Non-blocking serial port discovery (`list_serial_ports`)
    - Thread-safe live ESP32 USB serial packet reader (`SerialTelemetryReader`)
    - Real-time rolling telemetry & physics stream (`RealTimeSensorStream`) that
      seamlessly consumes live ESP32 packets when attached or runs a real-time
      physics-grounded sensor simulator (using the gcc C engine when available).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.c_bridge import (
    adc_to_moisture_pct,
    compute_evapotranspiration_step,
    esp32_read_soil_stable,
    moisture_pct_to_adc,
)
from src.config import ESP32Calibration, SEED
from src.esp32_adapter import parse_esp32_serial_lines


@dataclass(frozen=True)
class TelemetryPacket:
    """Single real-time sensor reading packet."""

    timestamp: datetime
    soil_moisture: float
    temperature: float
    humidity: float
    rainfall: float
    solar_radiation: float
    soil_raw_adc: int
    hardware_pump_on: bool
    source: str

    def to_dict(self) -> dict[str, Any]:
        """Convert packet to row dict."""
        return {
            "timestamp": self.timestamp,
            "soil_moisture": self.soil_moisture,
            "temperature": self.temperature,
            "humidity": self.humidity,
            "rainfall": self.rainfall,
            "solar_radiation": self.solar_radiation,
            "soil_raw_adc": self.soil_raw_adc,
            "hardware_pump_on": self.hardware_pump_on,
            "source": self.source,
        }


def list_serial_ports() -> list[str]:
    """Return available serial port device names (empty if pyserial missing or none attached)."""
    try:
        from serial.tools import list_ports  # type: ignore[import-not-found]

        return [p.device for p in list_ports.comports()]
    except Exception:  # noqa: BLE001
        return []


class SerialTelemetryReader:
    """Background reader thread consuming live ESP32 Serial Monitor packets."""

    def __init__(
        self,
        port: str,
        baudrate: int = 115200,
        calibration: ESP32Calibration = ESP32Calibration(),
        max_buffer: int = 200,
    ) -> None:
        self.port = port
        self.baudrate = baudrate
        self.calibration = calibration
        self._buffer: deque[TelemetryPacket] = deque(maxlen=max_buffer)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self.last_error: str | None = None
        self.connected: bool = False

    def start(self) -> bool:
        """Start background serial reading; returns False cleanly if unavailable."""
        try:
            import serial  # type: ignore[import-not-found]
        except ImportError as exc:
            self.last_error = f"pyserial not installed: {exc}"
            return False

        try:
            ser = serial.Serial(port=self.port, baudrate=self.baudrate, timeout=1.0)
        except Exception as exc:  # noqa: BLE001
            self.last_error = str(exc)
            self.connected = False
            return False

        self.connected = True
        self.last_error = None
        self._stop_event.clear()

        def _reader_loop() -> None:
            try:
                while not self._stop_event.is_set():
                    raw = ser.readline().decode("utf-8", errors="ignore").strip()
                    if not raw:
                        continue
                    try:
                        parsed = parse_esp32_serial_lines([raw], calibration=self.calibration)
                    except ValueError:
                        continue
                    row = parsed.iloc[0]
                    now = datetime.now().replace(microsecond=0)
                    hour_frac = now.hour + now.minute / 60.0
                    solar = max(0.0, float(np.sin(np.pi * (hour_frac - 6.0) / 12.0)) * 850.0) if 6 <= hour_frac <= 18 else 0.0
                    pkt = TelemetryPacket(
                        timestamp=now,
                        soil_moisture=float(row["soil_moisture"]),
                        temperature=float(row["temperature"]),
                        humidity=float(row["humidity"]),
                        rainfall=0.0,
                        solar_radiation=round(solar, 2),
                        soil_raw_adc=int(row["soil_raw_adc"]),
                        hardware_pump_on=bool(row["hardware_pump_on"]),
                        source=f"esp32_usb:{self.port}",
                    )
                    with self._lock:
                        self._buffer.append(pkt)
            except Exception as exc:  # noqa: BLE001
                self.last_error = str(exc)
            finally:
                self.connected = False
                ser.close()

        self._thread = threading.Thread(target=_reader_loop, daemon=True)
        self._thread.start()
        return True

    def drain_latest(self) -> list[TelemetryPacket]:
        """Pop all buffered packets since last poll."""
        with self._lock:
            items = list(self._buffer)
            self._buffer.clear()
            return items

    def stop(self) -> None:
        """Stop background reader thread."""
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self.connected = False


class RealTimeSensorStream:
    """Maintains a rolling live telemetry window for real-time ML inference & scheduling."""

    def __init__(
        self,
        seed_df: pd.DataFrame | None = None,
        window_capacity: int = 120,
        calibration: ESP32Calibration = ESP32Calibration(),
        seed: int = SEED,
        log_csv_path: str | Path | None = None,
    ) -> None:
        self.window_capacity = max(30, window_capacity)
        self.calibration = calibration
        self._rng = np.random.default_rng(seed)
        self._history: deque[dict[str, Any]] = deque(maxlen=self.window_capacity)
        self._decision_log: deque[dict[str, Any]] = deque(maxlen=50)
        self._pending_rain_mm: float = 0.0
        self._pending_irrig_mm: float = 0.0
        self._hw_pump_on: bool = False
        self._tick_count: int = 0
        self._serial_reader: SerialTelemetryReader | None = None
        self.log_csv_path = Path(log_csv_path) if log_csv_path else None

        now = datetime.now().replace(microsecond=0)
        if seed_df is not None and len(seed_df) > 0:
            tail = seed_df.tail(min(48, len(seed_df))).reset_index(drop=True)
            n = len(tail)
            for idx, row in tail.iterrows():
                ts = now - timedelta(seconds=(n - 1 - int(idx)) * 2)
                moisture = float(row["soil_moisture"])
                adc = moisture_pct_to_adc(moisture, calibration.wet_adc, calibration.dry_adc)
                self._history.append(
                    {
                        "timestamp": ts,
                        "soil_moisture": round(moisture, 2),
                        "temperature": round(float(row["temperature"]), 2),
                        "humidity": round(float(row["humidity"]), 2),
                        "rainfall": round(float(row.get("rainfall", 0.0)), 2),
                        "solar_radiation": round(float(row.get("solar_radiation", 350.0)), 2),
                        "soil_raw_adc": adc,
                        "hardware_pump_on": adc > calibration.sketch_dry_threshold_adc,
                        "source": "seed_history",
                    }
                )
        else:
            for idx in range(30):
                ts = now - timedelta(seconds=(29 - idx) * 2)
                self._history.append(
                    {
                        "timestamp": ts,
                        "soil_moisture": 44.0 - idx * 0.25,
                        "temperature": 27.5,
                        "humidity": 61.0,
                        "rainfall": 0.0,
                        "solar_radiation": 420.0,
                        "soil_raw_adc": moisture_pct_to_adc(44.0 - idx * 0.25, calibration.wet_adc, calibration.dry_adc),
                        "hardware_pump_on": False,
                        "source": "sim_init",
                    }
                )

    def attach_serial(self, port: str, baudrate: int = 115200) -> tuple[bool, str]:
        """Attempt to attach a live ESP32 USB serial stream."""
        self.detach_serial()
        reader = SerialTelemetryReader(port=port, baudrate=baudrate, calibration=self.calibration)
        if reader.start():
            self._serial_reader = reader
            return True, f"Streaming live from ESP32 on {port} @ {baudrate} baud"
        return False, reader.last_error or f"Could not open {port}"

    def detach_serial(self) -> None:
        """Detach active USB serial reader if running."""
        if self._serial_reader is not None:
            self._serial_reader.stop()
            self._serial_reader = None

    @property
    def is_serial_connected(self) -> bool:
        """True if an active USB serial reader is streaming."""
        return self._serial_reader is not None and self._serial_reader.connected

    def inject_rainfall(self, rain_mm: float = 6.0) -> None:
        """Inject a live simulated rainfall pulse on the next stream tick."""
        self._pending_rain_mm += max(0.0, float(rain_mm))

    def inject_irrigation(self, irrig_mm: float = 10.0) -> None:
        """Inject a live virtual pump irrigation pulse on the next stream tick."""
        self._pending_irrig_mm += max(0.0, float(irrig_mm))

    def step(self) -> dict[str, Any]:
        """Advance stream by one real-time tick (USB serial packet if available, else physics step)."""
        self._tick_count += 1

        # 1. Consume real ESP32 USB packets if connected and buffered
        if self._serial_reader is not None:
            packets = self._serial_reader.drain_latest()
            if packets:
                for pkt in packets:
                    self._append_record(pkt.to_dict())
                return self._history[-1]

        # 2. Real-time physics simulation tick (mirrors ESP32 ADC stabilization + ET balance)
        prev = self._history[-1]
        now = datetime.now().replace(microsecond=0)
        if now <= prev["timestamp"]:
            now = prev["timestamp"] + timedelta(seconds=1)

        rain = round(self._pending_rain_mm, 2)
        irrig = round(self._pending_irrig_mm, 2)
        self._pending_rain_mm = 0.0
        self._pending_irrig_mm = 0.0

        temp_next = float(np.clip(prev["temperature"] + self._rng.normal(0.0, 0.18) - 0.08 * rain, 12.0, 44.0))
        hum_next = float(np.clip(prev["humidity"] + self._rng.normal(0.0, 0.45) + 1.4 * rain, 18.0, 98.0))

        hour_frac = now.hour + now.minute / 60.0
        daylight = max(0.0, float(np.sin(np.pi * (hour_frac - 6.0) / 12.0)))
        solar_norm = daylight if 6.0 <= hour_frac <= 18.0 else 0.15
        solar_wm2 = solar_norm * 880.0

        # Use C kernel evapotranspiration physics step
        moisture_phys = compute_evapotranspiration_step(
            soil_moisture=float(prev["soil_moisture"]),
            temp_c=temp_next,
            humidity_pct=hum_next,
            solar_norm=solar_norm,
            rain_mm=rain,
            irrigation_mm=irrig,
            drainage_rate=0.055,
        )

        # Simulate ESP32 20-sample ADC jitter + C trimmed-mean stabilization
        ideal_adc = moisture_pct_to_adc(moisture_phys, self.calibration.wet_adc, self.calibration.dry_adc)
        noisy_samples = [
            int(np.clip(ideal_adc + int(self._rng.normal(0.0, 6.0)), 0, 4095))
            for _ in range(20)
        ]
        # Add 2 transient ADC spikes to demonstrate trimmed-mean rejection
        noisy_samples[0] = min(4095, ideal_adc + 120)
        noisy_samples[-1] = max(0, ideal_adc - 110)

        stable_adc = esp32_read_soil_stable(noisy_samples)
        calibrated_pct = adc_to_moisture_pct(stable_adc, self.calibration.wet_adc, self.calibration.dry_adc)

        # Local hardware rig threshold hysteresis (sketch_oct11a.ino)
        if not self._hw_pump_on and stable_adc > self.calibration.sketch_dry_threshold_adc:
            self._hw_pump_on = True
        elif self._hw_pump_on and stable_adc < self.calibration.sketch_wet_threshold_adc:
            self._hw_pump_on = False

        record = {
            "timestamp": now,
            "soil_moisture": round(float(calibrated_pct), 2),
            "temperature": round(temp_next, 2),
            "humidity": round(hum_next, 2),
            "rainfall": rain,
            "solar_radiation": round(solar_wm2, 2),
            "soil_raw_adc": stable_adc,
            "hardware_pump_on": self._hw_pump_on,
            "source": "realtime_simulator",
        }
        self._append_record(record)
        return record

    def _append_record(self, record: dict[str, Any]) -> None:
        self._history.append(record)
        if self.log_csv_path is not None:
            self.log_csv_path.parent.mkdir(parents=True, exist_ok=True)
            write_header = not self.log_csv_path.exists()
            pd.DataFrame([record]).to_csv(
                self.log_csv_path, mode="a", header=write_header, index=False
            )

    def record_decision(self, decision_dict: dict[str, Any], latency_ms: float) -> None:
        """Append a live ML decision snapshot to the rolling telemetry log."""
        self._decision_log.appendleft(
            {
                "Timestamp": decision_dict["timestamp"],
                "Moisture (%)": decision_dict["current_moisture_pct"],
                "t+1h Pred (%)": decision_dict["predicted_next_pct"],
                "Status": decision_dict["irrigation_status"],
                "Pump": decision_dict["pump_recommendation"],
                "Next Irrigation": decision_dict["next_irrigation_time"],
                "Latency (ms)": round(latency_ms, 2),
            }
        )

    def get_dataframe(self) -> pd.DataFrame:
        """Return rolling window as a DataFrame ready for ML inference."""
        return pd.DataFrame(list(self._history))

    def get_decision_log(self) -> pd.DataFrame:
        """Return recent real-time decisions newest-first."""
        return pd.DataFrame(list(self._decision_log))

    @property
    def tick_count(self) -> int:
        return self._tick_count

"""ESP32 hardware demonstrator ingestion adapter and state mirror.

Hardware context:
    Standalone physical demonstrator built with ESP32, capacitive soil moisture
    sensor (GPIO 34, 12-bit ADC), DHT22 (GPIO 4), 0.96" I2C OLED (SDA 21 / SCL 22),
    1-channel active-HIGH relay (GPIO 25), and 12V mini diaphragm pump.

    Matches the exact Serial Monitor format emitted by `sketch_oct11a.ino`:
        Soil: <raw_adc> | Temp: <temp_c> | Hum: <hum_pct> | Pump: <ON|OFF>

The software ML platform runs completely independently without requiring a live
USB/serial connection; this adapter lets recorded hardware logs or optional
live serial snapshots be imported and compared against ML predictions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.c_bridge import adc_to_moisture_pct, esp32_read_soil_stable, moisture_pct_to_adc
from src.config import ESP32Calibration

_SERIAL_LINE_RE = re.compile(
    r"Soil:\s*(?P<soil>-?\d+)\s*\|\s*"
    r"Temp:\s*(?P<temp>-?\d+(?:\.\d+)?)\s*\|\s*"
    r"Hum:\s*(?P<hum>-?\d+(?:\.\d+)?)\s*\|\s*"
    r"Pump:\s*(?P<pump>ON|OFF)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class HardwareSnapshot:
    """Single reading snapshot from the standalone ESP32 demonstrator."""

    timestamp: datetime
    soil_raw_adc: int
    soil_moisture_pct: float
    temperature_c: float
    humidity_pct: float
    hardware_pump_on: bool
    source: str = "recorded_log"

    def to_oled_lines(self) -> list[str]:
        """Format lines matching the 128x64 I2C OLED layout in sketch_oct11a.ino."""
        return [
            f"Soil: {self.soil_raw_adc} ({self.soil_moisture_pct:.1f}%)",
            f"Temp: {self.temperature_c:.1f} C",
            f"Hum:  {self.humidity_pct:.1f} %",
            f"PUMP: {'ON' if self.hardware_pump_on else 'OFF'}",
        ]


def parse_esp32_serial_lines(
    lines: Iterable[str],
    start_time: datetime | None = None,
    sample_interval_sec: float = 1.5,
    calibration: ESP32Calibration = ESP32Calibration(),
) -> pd.DataFrame:
    """Parse recorded ESP32 Serial Monitor lines into a standardized DataFrame.

    Args:
        lines: Iterable of text lines from the ESP32 Serial Monitor.
        start_time: Timestamp assigned to the first valid packet (defaults to now - N*interval).
        sample_interval_sec: Delay between samples in `sketch_oct11a.ino` (1.5s default).
        calibration: ADC-to-moisture percentage calibration parameters.

    Returns:
        DataFrame with columns: timestamp, soil_raw_adc, soil_moisture, temperature,
        humidity, hardware_pump_on, rainfall.
    """
    records: list[dict[str, object]] = []
    for raw_line in lines:
        match = _SERIAL_LINE_RE.search(raw_line.strip())
        if not match:
            continue
        soil_adc = int(match.group("soil"))
        temp_c = float(match.group("temp"))
        hum_pct = float(match.group("hum"))
        pump_state = match.group("pump").upper() == "ON"
        moisture_pct = adc_to_moisture_pct(
            soil_adc, wet_adc=calibration.wet_adc, dry_adc=calibration.dry_adc
        )
        records.append(
            {
                "soil_raw_adc": soil_adc,
                "soil_moisture": round(moisture_pct, 2),
                "temperature": round(temp_c, 2),
                "humidity": round(hum_pct, 2),
                "hardware_pump_on": pump_state,
                "rainfall": 0.0,
            }
        )

    if not records:
        raise ValueError(
            "No valid ESP32 packets found. Expected format: "
            "'Soil: 150 | Temp: 27.50 | Hum: 62.00 | Pump: OFF'"
        )

    base_ts = start_time or (
        datetime.now().replace(microsecond=0)
        - timedelta(seconds=sample_interval_sec * len(records))
    )
    for idx, rec in enumerate(records):
        rec["timestamp"] = base_ts + timedelta(seconds=idx * sample_interval_sec)

    df = pd.DataFrame(records)
    ordered_cols = [
        "timestamp",
        "soil_raw_adc",
        "soil_moisture",
        "temperature",
        "humidity",
        "rainfall",
        "hardware_pump_on",
    ]
    return df[ordered_cols]


def load_esp32_log_file(
    path: str | Path,
    calibration: ESP32Calibration = ESP32Calibration(),
) -> pd.DataFrame:
    """Load recorded ESP32 logs from either a .txt/.log serial capture or a .csv file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"ESP32 log file not found: {file_path}")

    if file_path.suffix.lower() == ".csv":
        df = pd.read_csv(file_path)
        if "soil_raw_adc" in df.columns and "soil_moisture" not in df.columns:
            df["soil_moisture"] = df["soil_raw_adc"].apply(
                lambda x: round(
                    adc_to_moisture_pct(int(x), calibration.wet_adc, calibration.dry_adc), 2
                )
            )
        if "timestamp" not in df.columns:
            base_ts = datetime.now().replace(microsecond=0) - timedelta(seconds=1.5 * len(df))
            df["timestamp"] = [base_ts + timedelta(seconds=1.5 * i) for i in range(len(df))]
        else:
            df["timestamp"] = pd.to_datetime(df["timestamp"])
        if "rainfall" not in df.columns:
            df["rainfall"] = 0.0
        return df

    text = file_path.read_text(encoding="utf-8", errors="ignore")
    return parse_esp32_serial_lines(text.splitlines(), calibration=calibration)


def simulate_esp32_hardware_mirror(
    soil_moisture_pct: float,
    temperature_c: float,
    humidity_pct: float,
    calibration: ESP32Calibration = ESP32Calibration(),
    raw_adc_samples: list[int] | None = None,
) -> HardwareSnapshot:
    """Create a hardware mirror snapshot showing how the standalone ESP32 rig reacts.

    Demonstrates the difference between the hardware's reactive threshold logic
    (DRY_THRESHOLD=200, WET_THRESHOLD=60 in sketch_oct11a.ino) and the software's
    predictive Deep Learning schedule.
    """
    if raw_adc_samples:
        stable_adc = esp32_read_soil_stable(raw_adc_samples)
        calibrated_pct = adc_to_moisture_pct(
            stable_adc, wet_adc=calibration.wet_adc, dry_adc=calibration.dry_adc
        )
    else:
        stable_adc = moisture_pct_to_adc(
            soil_moisture_pct, wet_adc=calibration.wet_adc, dry_adc=calibration.dry_adc
        )
        calibrated_pct = float(soil_moisture_pct)

    hw_pump_on = stable_adc > calibration.sketch_dry_threshold_adc
    return HardwareSnapshot(
        timestamp=datetime.now().replace(microsecond=0),
        soil_raw_adc=stable_adc,
        soil_moisture_pct=round(calibrated_pct, 2),
        temperature_c=round(float(temperature_c), 2),
        humidity_pct=round(float(humidity_pct), 2),
        hardware_pump_on=hw_pump_on,
        source="software_mirror",
    )


def read_serial_snapshot_stub(port: str = "/dev/ttyUSB0", baudrate: int = 115200) -> dict[str, object]:
    """Optional serial adapter stub for live ESP32 USB ingestion.

    Never required for the software platform to run. Returns a clean status dict
    explaining whether `pyserial` and the device port are available.
    """
    try:
        import serial  # type: ignore[import-not-found]
    except ImportError:
        return {
            "connected": False,
            "port": port,
            "baudrate": baudrate,
            "message": "pyserial not installed; running in CSV / synthetic ingestion mode.",
        }

    try:
        with serial.Serial(port=port, baudrate=baudrate, timeout=2.0) as ser:
            for _ in range(5):
                line = ser.readline().decode("utf-8", errors="ignore").strip()
                if _SERIAL_LINE_RE.search(line):
                    df = parse_esp32_serial_lines([line])
                    row = df.iloc[0].to_dict()
                    return {"connected": True, "port": port, "baudrate": baudrate, "snapshot": row}
    except Exception as exc:  # noqa: BLE001
        return {
            "connected": False,
            "port": port,
            "baudrate": baudrate,
            "message": f"Serial port {port} unavailable ({exc}); using offline CSV/synthetic mode.",
        }

    return {
        "connected": False,
        "port": port,
        "baudrate": baudrate,
        "message": f"No valid ESP32 packet received on {port}.",
    }

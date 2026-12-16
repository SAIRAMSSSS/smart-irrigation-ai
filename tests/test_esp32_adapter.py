"""Tests for ESP32 serial log ingestion adapter and hardware mirror."""

from __future__ import annotations

from pathlib import Path

from src.esp32_adapter import (
    load_esp32_log_file,
    parse_esp32_serial_lines,
    read_serial_snapshot_stub,
    simulate_esp32_hardware_mirror,
)


def test_parse_esp32_serial_lines_matches_sketch_format() -> None:
    lines = [
        "OLED: OK",
        "System Ready",
        "Soil: 220 | Temp: 29.10 | Hum: 55.40 | Pump: ON",
        "Soil: 140 | Temp: 28.90 | Hum: 58.20 | Pump: ON",
        "Soil: 55 | Temp: 28.50 | Hum: 62.00 | Pump: OFF",
    ]
    df = parse_esp32_serial_lines(lines)
    assert len(df) == 3
    assert df["soil_raw_adc"].tolist() == [220, 140, 55]
    assert df["hardware_pump_on"].tolist() == [True, True, False]
    assert df["soil_moisture"].iloc[2] > df["soil_moisture"].iloc[0]


def test_load_sample_esp32_log_file() -> None:
    sample_path = Path(__file__).resolve().parent.parent / "data" / "sample_esp32_log.txt"
    df = load_esp32_log_file(sample_path)
    assert len(df) >= 10
    assert {"timestamp", "soil_moisture", "temperature", "humidity", "hardware_pump_on"}.issubset(df.columns)


def test_hardware_mirror_and_serial_stub() -> None:
    snap = simulate_esp32_hardware_mirror(soil_moisture_pct=25.0, temperature_c=30.0, humidity_pct=50.0)
    oled = snap.to_oled_lines()
    assert len(oled) == 4
    assert snap.hardware_pump_on is True  # 25% maps above DRY_THRESHOLD=200

    stub = read_serial_snapshot_stub(port="/dev/nonexistent_tty_99")
    assert stub["connected"] is False

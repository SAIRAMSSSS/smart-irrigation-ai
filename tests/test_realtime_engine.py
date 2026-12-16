"""Tests for the real-time telemetry streaming engine."""

from __future__ import annotations

from pathlib import Path

from src.data_preprocessing import generate_synthetic_irrigation_dataset
from src.realtime_engine import RealTimeSensorStream, list_serial_ports


def test_realtime_stream_ticks_and_logs(tmp_path: Path) -> None:
    seed_df = generate_synthetic_irrigation_dataset(n_hours=240, seed=42)
    log_csv = tmp_path / "live_telemetry.csv"
    stream = RealTimeSensorStream(seed_df=seed_df, log_csv_path=log_csv)

    initial_len = len(stream.get_dataframe())
    pkt1 = stream.step()
    assert pkt1["source"] == "realtime_simulator"
    assert 0.0 <= pkt1["soil_moisture"] <= 100.0
    assert 0 <= pkt1["soil_raw_adc"] <= 4095
    assert len(stream.get_dataframe()) == initial_len + 1
    assert log_csv.exists()

    # Inject rain pulse and verify moisture rises or stays cushioned
    before_rain = pkt1["soil_moisture"]
    stream.inject_rainfall(15.0)
    pkt2 = stream.step()
    assert pkt2["rainfall"] == 15.0
    assert pkt2["soil_moisture"] > before_rain


def test_list_serial_ports_safe() -> None:
    ports = list_serial_ports()
    assert isinstance(ports, list)


def test_attach_missing_serial_graceful_fallback() -> None:
    stream = RealTimeSensorStream()
    ok, msg = stream.attach_serial("/dev/tty_nonexistent_999")
    assert ok is False
    assert isinstance(msg, str)
    assert stream.is_serial_connected is False

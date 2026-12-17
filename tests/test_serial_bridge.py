"""Tests for USB Serial fallback bridge (serial_bridge.py)."""

from __future__ import annotations

from pathlib import Path

from serial_bridge import parse_bridge_line, process_serial_line
from src.inference_service import InferenceService


def test_parse_bridge_line_json_and_text() -> None:
    p_json = parse_bridge_line('{"soil": 215, "temp": 29.1, "hum": 58.0, "is_raw_adc": true}')
    assert p_json is not None
    assert p_json["soil"] == 215.0
    assert p_json["is_raw_adc"] is True

    p_text = parse_bridge_line("Soil: 145 | Temp: 27.30 | Hum: 63.40 | Pump: OFF")
    assert p_text is not None
    assert p_text["soil"] == 145.0
    assert p_text["temp"] == 27.30

    assert parse_bridge_line("OLED: OK") is None


def test_process_serial_line_returns_on_off(tmp_path: Path) -> None:
    svc = InferenceService(state_file=tmp_path / "serial_state.json")

    out_dry = process_serial_line('{"soil": 780, "temp": 33.0, "hum": 42.0, "is_raw_adc": true}', svc)
    assert out_dry is not None
    cmd_dry, res_dry = out_dry
    assert cmd_dry == "ON"
    assert res_dry["pump"] is True

    out_wet = process_serial_line('{"soil": 80.0, "temp": 24.0, "hum": 75.0, "is_raw_adc": false}', svc)
    assert out_wet is not None
    cmd_wet, res_wet = out_wet
    assert cmd_wet == "OFF"
    assert res_wet["pump"] is False

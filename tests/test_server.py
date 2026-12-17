"""Tests for FastAPI ESP32 client integration server (server.py)."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from server import create_app
from src.inference_service import InferenceService


def test_server_health_predict_latest_and_reset(tmp_path: Path) -> None:
    svc = InferenceService(state_file=tmp_path / "live_state.json")
    app = create_app(service=svc)
    client = TestClient(app)

    health = client.get("/health")
    assert health.status_code == 200
    h_json = health.json()
    assert h_json["status"] == "ok"
    assert "Temporal_Transformer" in h_json["models_loaded"]

    # Dry raw ADC packet (750 -> ~17.6% moisture) should trigger pump=True
    resp_dry = client.post(
        "/predict",
        json={"soil": 750, "temp": 32.5, "hum": 44.0, "is_raw_adc": True},
    )
    assert resp_dry.status_code == 200
    d_json = resp_dry.json()
    assert d_json["pump"] is True
    assert d_json["pump_command"] == "ON"
    assert d_json["status"] in {"DRY", "CRITICAL_DRY"}
    assert "predicted_soil" in d_json
    assert "next_irrigation" in d_json

    # Wet percentage packet (75%) should keep pump=False
    resp_wet = client.post(
        "/predict",
        json={"soil": 75.0, "temp": 24.0, "hum": 78.0, "is_raw_adc": False},
    )
    assert resp_wet.status_code == 200
    w_json = resp_wet.json()
    assert w_json["pump"] is False
    assert w_json["pump_command"] == "OFF"
    assert w_json["status"] == "WET"

    # Wet ADC packet with soil_pct (soil=60 <= 100 must still be treated as raw ADC)
    resp_wet_adc = client.post(
        "/predict",
        json={"soil": 60, "soil_pct": 98, "temp": 25.0, "hum": 70.0},
    )
    assert resp_wet_adc.status_code == 200
    assert resp_wet_adc.json()["pump"] is False
    assert resp_wet_adc.json()["status"] == "WET"

    latest = client.get("/latest")
    assert latest.status_code == 200
    assert latest.json()["packets_received"] == 3

    rst = client.post("/reset")
    assert rst.status_code == 200
    assert client.get("/latest").json()["packets_received"] == 0

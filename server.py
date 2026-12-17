"""FastAPI server bridging the client ESP32 hardware unit to the ML forecasting models.

Run on your laptop / server:
    python server.py

Client ESP32 sends HTTP POST JSON to `http://<YOUR_LAPTOP_IP>:5000/predict`:
    {"soil": 220, "temp": 29.4, "hum": 58.2, "is_raw_adc": true}

Server responds with:
    {
      "predicted_soil": 34.12,
      "pump": true,
      "pump_command": "ON",
      "status": "DRY",
      "next_irrigation": "Immediate (...)",
      ...
    }
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.c_bridge import is_c_engine_available  # noqa: E402
from src.inference_service import InferenceService  # noqa: E402


class SensorPayload(BaseModel):
    """JSON payload sent by the client's ESP32 (or test client)."""

    soil: float = Field(..., description="Raw 12-bit ESP32 ADC (0-4095) or calibrated moisture % (0-100)")
    soil_pct: float | None = Field(
        None,
        description="Optional pre-scaled moisture % sent alongside raw `soil` ADC",
    )
    temp: float = Field(..., description="Temperature in Celsius from DHT22")
    hum: float = Field(..., description="Relative humidity (%) from DHT22")
    rainfall: float = Field(0.0, ge=0.0, description="Optional rainfall (mm)")
    is_raw_adc: bool | None = Field(
        None,
        description="Set true if `soil` is raw ESP32 ADC; auto-detected (>100 or soil_pct provided) if omitted",
    )
    model: str | None = Field(None, description="Optional model override (e.g. Temporal_Transformer, SA_BiLSTM)")
    crop_profile: str | None = Field(None, description="Optional crop/soil profile preset name")


def create_app(service: InferenceService | None = None) -> FastAPI:
    """Create and configure the FastAPI inference server."""
    svc = service or InferenceService()

    app = FastAPI(
        title="Precision Smart Irrigation ML Server",
        description=(
            "Hosts Temporal Transformer & SA-BiLSTM models off-device for the standalone "
            "ESP32 hardware prototype."
        ),
        version="1.0.0",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.state.service = svc

    @app.get("/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "models_loaded": sorted(svc.models.keys()),
            "default_model": svc.default_model,
            "c_engine_active": is_c_engine_available(),
            "packets_received": svc.packets_received,
        }

    @app.post("/predict")
    @app.post("/ingest")
    @app.post("/api/v1/predict")
    def predict(payload: SensorPayload) -> dict[str, object]:
        inferred_raw_adc = (
            payload.is_raw_adc
            if payload.is_raw_adc is not None
            else (True if payload.soil_pct is not None else None)
        )
        return svc.process_reading(
            soil=payload.soil,
            temp=payload.temp,
            hum=payload.hum,
            rainfall=payload.rainfall,
            is_raw_adc=inferred_raw_adc,
            model_name=payload.model,
            crop_profile=payload.crop_profile,
            source="esp32_http",
        )

    @app.get("/latest")
    def latest() -> dict[str, object]:
        return svc.get_latest_state()

    @app.post("/reset")
    def reset() -> dict[str, str]:
        svc.reset()
        return {"status": "reset"}

    return app


app = create_app()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Smart Irrigation FastAPI Server for ESP32 integration.")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Bind address (0.0.0.0 for LAN/hotspot)")
    parser.add_argument("--port", type=int, default=5000, help="HTTP server port (default: 5000)")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    print(f"Starting Precision Smart Irrigation Server on http://{args.host}:{args.port}")
    print("Endpoints: GET /health | POST /predict | GET /latest | POST /reset")
    uvicorn.run(app, host=args.host, port=args.port)

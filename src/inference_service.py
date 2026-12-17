"""Shared real-time inference & scheduling service used by HTTP server and Serial bridge."""

from __future__ import annotations

import json
import os
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf

from src.c_bridge import adc_to_moisture_pct, moisture_pct_to_adc
from src.config import (
    CROP_PROFILES,
    DATA_DIR,
    DEFAULT_LOOKBACK,
    ESP32Calibration,
    MODEL_NAMES,
    MODELS_DIR,
    OUTPUT_DIR,
)
from src.data_preprocessing import (
    engineer_features,
    generate_synthetic_irrigation_dataset,
    load_sensor_csv,
)
from src.irrigation_scheduler import compute_irrigation_decision
from src.models import (
    AttentionPoolingLayer,
    FeatureGatingLayer,
    LastStepSlice,
    LearnablePositionalEncoding,
    SinusoidalPositionalEncoding,
)

CUSTOM_OBJECTS = {
    "SinusoidalPositionalEncoding": SinusoidalPositionalEncoding,
    "LearnablePositionalEncoding": LearnablePositionalEncoding,
    "LastStepSlice": LastStepSlice,
    "FeatureGatingLayer": FeatureGatingLayer,
    "AttentionPoolingLayer": AttentionPoolingLayer,
}

LIVE_STATE_PATH = OUTPUT_DIR / "live_esp32_state.json"


class InferenceService:
    """Thread-safe service holding trained models, rolling context buffer, and scheduler."""

    def __init__(
        self,
        default_model: str = "Temporal_Transformer",
        default_crop_profile: str = "Tomato (Loam)",
        state_file: Path | None = LIVE_STATE_PATH,
    ) -> None:
        self._lock = threading.Lock()
        self.calibration = ESP32Calibration()
        self.default_model = default_model
        self.default_crop_profile = default_crop_profile
        self.state_file = state_file
        self.packets_received = 0
        self.latest_response: dict[str, Any] | None = None

        self.models: dict[str, tf.keras.Model] = {}
        self.feature_scaler = None
        self.target_scaler = None
        self.metadata: dict[str, Any] = {}
        self.lookback = DEFAULT_LOOKBACK
        self.feature_columns = [
            "soil_moisture",
            "temperature",
            "humidity",
            "rainfall",
            "solar_radiation",
            "vpd",
            "hour_sin",
            "hour_cos",
            "day_sin",
            "day_cos",
        ]

        self._load_artifacts()
        self._history: deque[dict[str, Any]] = deque(maxlen=120)
        self._seed_buffer()

    def _load_artifacts(self) -> None:
        feat_path = MODELS_DIR / "feature_scaler.joblib"
        tgt_path = MODELS_DIR / "target_scaler.joblib"
        if feat_path.exists() and tgt_path.exists():
            self.feature_scaler = joblib.load(feat_path)
            self.target_scaler = joblib.load(tgt_path)

        meta_path = OUTPUT_DIR / "experiment_metadata.json"
        if meta_path.exists():
            self.metadata = json.loads(meta_path.read_text(encoding="utf-8"))
            self.lookback = int(self.metadata.get("lookback", DEFAULT_LOOKBACK))
            self.feature_columns = list(self.metadata.get("feature_columns", self.feature_columns))

        for name in MODEL_NAMES:
            m_path = MODELS_DIR / f"{name}.keras"
            if m_path.exists():
                self.models[name] = tf.keras.models.load_model(m_path, custom_objects=CUSTOM_OBJECTS)

    def _seed_buffer(self) -> None:
        self._history.clear()
        sample_csv = DATA_DIR / "sample_sensor_data.csv"
        if sample_csv.exists():
            df = load_sensor_csv(sample_csv).tail(max(36, self.lookback + 6))
        else:
            df = generate_synthetic_irrigation_dataset(n_hours=240).tail(max(36, self.lookback + 6))

        now = datetime.now().replace(microsecond=0)
        n = len(df)
        for idx, (_, row) in enumerate(df.iterrows()):
            ts = now - timedelta(seconds=(n - 1 - idx) * 2)
            moisture = float(row["soil_moisture"])
            self._history.append(
                {
                    "timestamp": ts,
                    "soil_moisture": round(moisture, 2),
                    "temperature": round(float(row["temperature"]), 2),
                    "humidity": round(float(row["humidity"]), 2),
                    "rainfall": round(float(row.get("rainfall", 0.0)), 2),
                    "solar_radiation": round(float(row.get("solar_radiation", 350.0)), 2),
                    "soil_raw_adc": moisture_pct_to_adc(
                        moisture, self.calibration.wet_adc, self.calibration.dry_adc
                    ),
                }
            )

    def reset(self) -> None:
        """Reset rolling telemetry buffer and packet counter."""
        with self._lock:
            self.packets_received = 0
            self.latest_response = None
            self._seed_buffer()

    def process_reading(
        self,
        soil: float,
        temp: float,
        hum: float,
        rainfall: float = 0.0,
        is_raw_adc: bool | None = None,
        model_name: str | None = None,
        crop_profile: str | None = None,
        source: str = "esp32_http",
    ) -> dict[str, Any]:
        """Ingest one ESP32 reading, run Deep Learning forecast, and return irrigation command."""
        with self._lock:
            now = datetime.now().replace(microsecond=0)
            if self._history and now <= self._history[-1]["timestamp"]:
                now = self._history[-1]["timestamp"] + timedelta(seconds=1)

            # Auto-detect 12-bit ESP32 ADC values (> 100) vs calibrated % (0..100)
            treat_as_adc = bool(is_raw_adc) if is_raw_adc is not None else (soil > 100.0)
            if treat_as_adc:
                raw_adc = int(max(0, min(4095, round(soil))))
                soil_pct = adc_to_moisture_pct(
                    raw_adc, wet_adc=self.calibration.wet_adc, dry_adc=self.calibration.dry_adc
                )
            else:
                soil_pct = float(max(0.0, min(100.0, soil)))
                raw_adc = moisture_pct_to_adc(
                    soil_pct, wet_adc=self.calibration.wet_adc, dry_adc=self.calibration.dry_adc
                )

            hour_frac = now.hour + now.minute / 60.0
            solar = (
                max(0.0, float(np.sin(np.pi * (hour_frac - 6.0) / 12.0)) * 880.0)
                if 6.0 <= hour_frac <= 18.0
                else 0.0
            )

            self._history.append(
                {
                    "timestamp": now,
                    "soil_moisture": round(soil_pct, 2),
                    "temperature": round(float(temp), 2),
                    "humidity": round(float(hum), 2),
                    "rainfall": round(max(0.0, float(rainfall)), 2),
                    "solar_radiation": round(solar, 2),
                    "soil_raw_adc": raw_adc,
                }
            )
            self.packets_received += 1

            chosen_model = model_name if model_name in self.models else self.default_model
            if chosen_model not in self.models and self.models:
                chosen_model = next(iter(self.models))

            t0 = time.perf_counter()
            df_win = pd.DataFrame(list(self._history))
            df_feat = engineer_features(df_win).tail(self.lookback)

            if chosen_model in self.models and self.feature_scaler is not None and self.target_scaler is not None:
                X_raw = df_feat[self.feature_columns].to_numpy(dtype=np.float64)
                X_scaled = self.feature_scaler.transform(X_raw).reshape(
                    1, self.lookback, len(self.feature_columns)
                )
                pred_scaled = self.models[chosen_model](X_scaled, training=False).numpy()
                pred_traj = np.clip(
                    self.target_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel(),
                    0.0,
                    100.0,
                )
            else:
                pred_traj = np.array([max(5.0, soil_pct - 0.5 * (i + 1)) for i in range(6)])
                chosen_model = "physics_fallback"

            latency_ms = (time.perf_counter() - t0) * 1000.0

            prof_key = crop_profile if crop_profile in CROP_PROFILES else self.default_crop_profile
            profile = CROP_PROFILES[prof_key]

            decision = compute_irrigation_decision(
                current_moisture_pct=soil_pct,
                predicted_trajectory_pct=pred_traj,
                profile=profile,
                current_temp_c=float(temp),
                current_humidity_pct=float(hum),
                rainfall_forecast_mm=float(rainfall),
                current_time=now,
            )

            # Enforce immediate threshold safety if sensor is directly dry OR predictive model triggers
            pump_bool = decision.pump_recommendation == "PUMP ON"
            response = {
                "predicted_soil": round(float(pred_traj[0]), 2),
                "predicted_trajectory": [round(float(x), 2) for x in pred_traj],
                "pump": pump_bool,
                "pump_command": "ON" if pump_bool else "OFF",
                "status": decision.irrigation_status,
                "next_irrigation": decision.next_irrigation_time,
                "recommended_water_liters": decision.recommended_water_liters,
                "recommended_duration_sec": decision.recommended_duration_sec,
                "current_soil_pct": round(soil_pct, 2),
                "soil_raw_adc": raw_adc,
                "temperature_c": round(float(temp), 2),
                "humidity_pct": round(float(hum), 2),
                "crop_profile": prof_key,
                "model": chosen_model,
                "inference_ms": round(latency_ms, 2),
                "reason": decision.reason,
                "timestamp": decision.timestamp,
                "packets_received": self.packets_received,
                "source": source,
            }
            self.latest_response = response
            self._persist_live_state(response)
            return response

    def _persist_live_state(self, response: dict[str, Any]) -> None:
        if self.state_file is None:
            return
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        history_serializable = [
            {**row, "timestamp": row["timestamp"].strftime("%Y-%m-%d %H:%M:%S")}
            for row in list(self._history)[-60:]
        ]
        payload = {
            "latest": response,
            "history": history_serializable,
        }
        tmp_path = self.state_file.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, self.state_file)

    def get_latest_state(self) -> dict[str, Any]:
        """Return latest response and recent history buffer."""
        with self._lock:
            history_serializable = [
                {**row, "timestamp": row["timestamp"].strftime("%Y-%m-%d %H:%M:%S")}
                for row in list(self._history)[-60:]
            ]
            return {
                "packets_received": self.packets_received,
                "latest": self.latest_response,
                "history": history_serializable,
            }

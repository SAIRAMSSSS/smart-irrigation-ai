"""Tests for predictive irrigation decision & scheduling engine."""

from __future__ import annotations

from datetime import datetime

from src.config import CROP_PROFILES
from src.irrigation_scheduler import compute_irrigation_decision


def test_predictive_trigger_before_dry_threshold() -> None:
    profile = CROP_PROFILES["Tomato (Loam)"]
    decision = compute_irrigation_decision(
        current_moisture_pct=34.5,  # Still slightly above 32% dry threshold
        predicted_trajectory_pct=[33.0, 31.2, 29.8, 28.5, 27.4, 26.8],
        profile=profile,
        current_temp_c=33.0,
        current_humidity_pct=42.0,
        current_time=datetime(2026, 5, 10, 14, 0, 0),
    )
    assert decision.pump_recommendation == "PUMP ON"
    assert decision.hours_until_next_irrigation == 0.0
    assert decision.recommended_water_liters > 0.0
    assert decision.recommended_duration_sec > 0
    assert "Predictive trigger" in decision.reason


def test_rain_delay_suppresses_pump() -> None:
    profile = CROP_PROFILES["Tomato (Loam)"]
    decision = compute_irrigation_decision(
        current_moisture_pct=30.0,
        predicted_trajectory_pct=[29.0, 28.5, 28.0],
        profile=profile,
        rainfall_forecast_mm=8.5,
    )
    assert decision.rain_delay_active is True
    assert decision.pump_recommendation == "PUMP OFF"


def test_wet_soil_turns_pump_off() -> None:
    profile = CROP_PROFILES["Tomato (Loam)"]
    decision = compute_irrigation_decision(
        current_moisture_pct=72.0,
        predicted_trajectory_pct=[70.5, 69.0, 68.0],
        profile=profile,
        current_pump_on=True,
    )
    assert decision.irrigation_status == "WET"
    assert decision.pump_recommendation == "PUMP OFF"
    assert decision.recommended_water_liters == 0.0

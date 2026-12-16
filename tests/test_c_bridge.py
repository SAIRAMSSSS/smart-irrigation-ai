"""Tests for C engine ctypes bridge and Python fallbacks."""

from __future__ import annotations

import numpy as np
import pytest

from src import c_bridge


def test_c_engine_loaded() -> None:
    """Verify libirrigation.so compiled via gcc is loaded locally."""
    assert c_bridge.is_c_engine_available() is True


def test_esp32_read_soil_stable_rejects_outliers() -> None:
    samples = [5, 150, 151, 149, 152, 150, 150, 148, 151, 999]
    assert 149 <= c_bridge.esp32_read_soil_stable(samples) <= 152
    with pytest.raises(ValueError):
        c_bridge.esp32_read_soil_stable([])


def test_adc_moisture_roundtrip() -> None:
    assert c_bridge.adc_to_moisture_pct(50, wet_adc=50, dry_adc=900) == pytest.approx(100.0)
    assert c_bridge.adc_to_moisture_pct(900, wet_adc=50, dry_adc=900) == pytest.approx(0.0)
    assert c_bridge.adc_to_moisture_pct(475, wet_adc=50, dry_adc=900) == pytest.approx(50.0)
    assert c_bridge.moisture_pct_to_adc(50.0, wet_adc=50, dry_adc=900) == 475


def test_evapotranspiration_physics() -> None:
    dry_step = c_bridge.compute_evapotranspiration_step(
        soil_moisture=45.0, temp_c=34.0, humidity_pct=35.0, solar_norm=0.9, rain_mm=0.0, irrigation_mm=0.0
    )
    assert dry_step < 45.0

    irrigated_step = c_bridge.compute_evapotranspiration_step(
        soil_moisture=30.0, temp_c=24.0, humidity_pct=70.0, solar_norm=0.1, rain_mm=0.0, irrigation_mm=15.0
    )
    assert irrigated_step > 38.0


def test_regression_metrics_fast() -> None:
    y_true = np.array([20.0, 40.0, 60.0, 80.0])
    y_pred = np.array([22.0, 38.0, 62.0, 78.0])
    metrics = c_bridge.compute_regression_metrics_fast(y_true, y_pred)
    assert metrics["rmse"] == pytest.approx(2.0, abs=1e-6)
    assert metrics["mae"] == pytest.approx(2.0, abs=1e-6)
    assert metrics["r2"] > 0.98

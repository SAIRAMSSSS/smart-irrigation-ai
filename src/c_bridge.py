"""Optional ctypes bridge to the gcc-compiled C engine with pure-Python/NumPy fallbacks.

Ensures 100% portability in Google Colab (pure Python fallback) while providing native
C acceleration and bit-accurate ESP32 ADC stabilization locally when libirrigation.so
is compiled via `make` in `c_engine/`.
"""

from __future__ import annotations

import ctypes
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from src.config import C_ENGINE_DIR

_LIB_PATH = C_ENGINE_DIR / "libirrigation.so"
_C_LIB: ctypes.CDLL | None = None


def _load_c_library() -> ctypes.CDLL | None:
    global _C_LIB
    if _C_LIB is not None:
        return _C_LIB
    if not _LIB_PATH.exists():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_PATH))
        lib.esp32_read_soil_stable.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int32]
        lib.esp32_read_soil_stable.restype = ctypes.c_int32

        lib.adc_to_moisture_pct.argtypes = [ctypes.c_int32, ctypes.c_int32, ctypes.c_int32]
        lib.adc_to_moisture_pct.restype = ctypes.c_double

        lib.moisture_pct_to_adc.argtypes = [ctypes.c_double, ctypes.c_int32, ctypes.c_int32]
        lib.moisture_pct_to_adc.restype = ctypes.c_int32

        lib.compute_evapotranspiration_step.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.compute_evapotranspiration_step.restype = ctypes.c_double

        lib.evaluate_pump_hysteresis.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int32,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.evaluate_pump_hysteresis.restype = ctypes.c_int32

        lib.compute_regression_metrics.argtypes = [
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        lib.compute_regression_metrics.restype = ctypes.c_int32

        _C_LIB = lib
        return _C_LIB
    except OSError:
        return None


def is_c_engine_available() -> bool:
    """Return True if the gcc-compiled C shared library is loaded."""
    return _load_c_library() is not None


def get_c_library_path() -> Path:
    """Return expected path to the compiled C shared library."""
    return _LIB_PATH


def esp32_read_soil_stable(samples: Sequence[int]) -> int:
    """Stabilize raw ESP32 ADC samples via trimmed mean (matches sketch_oct11a.ino)."""
    if not samples:
        raise ValueError("samples must not be empty")
    lib = _load_c_library()
    if lib is not None:
        arr = (ctypes.c_int32 * len(samples))(*[int(v) for v in samples])
        res = int(lib.esp32_read_soil_stable(arr, len(samples)))
        if res >= 0:
            return res

    sorted_vals = sorted(int(v) for v in samples)
    trim = len(sorted_vals) // 5
    trimmed = sorted_vals[trim : len(sorted_vals) - trim] or sorted_vals
    return int(sum(trimmed) // len(trimmed))


def adc_to_moisture_pct(raw_adc: int, wet_adc: int = 50, dry_adc: int = 900) -> float:
    """Convert raw 12-bit capacitive ADC reading to calibrated moisture percentage [0, 100]."""
    lib = _load_c_library()
    if lib is not None:
        return float(lib.adc_to_moisture_pct(int(raw_adc), int(wet_adc), int(dry_adc)))
    if wet_adc == dry_adc:
        return 50.0
    pct = ((dry_adc - raw_adc) / (dry_adc - wet_adc)) * 100.0
    return float(max(0.0, min(100.0, pct)))


def moisture_pct_to_adc(moisture_pct: float, wet_adc: int = 50, dry_adc: int = 900) -> int:
    """Convert calibrated soil moisture percentage [0, 100] to estimated ESP32 raw ADC."""
    lib = _load_c_library()
    if lib is not None:
        return int(lib.moisture_pct_to_adc(float(moisture_pct), int(wet_adc), int(dry_adc)))
    clamped = max(0.0, min(100.0, float(moisture_pct))) / 100.0
    adc = dry_adc - clamped * (dry_adc - wet_adc)
    return int(max(0, min(4095, round(adc))))


def compute_evapotranspiration_step(
    soil_moisture: float,
    temp_c: float,
    humidity_pct: float,
    solar_norm: float,
    rain_mm: float = 0.0,
    irrigation_mm: float = 0.0,
    drainage_rate: float = 0.05,
) -> float:
    """Compute a 1-hour physics-informed soil water balance step."""
    lib = _load_c_library()
    if lib is not None:
        return float(
            lib.compute_evapotranspiration_step(
                float(soil_moisture),
                float(temp_c),
                float(humidity_pct),
                float(solar_norm),
                float(rain_mm),
                float(irrigation_mm),
                float(drainage_rate),
            )
        )

    hum_clamped = max(5.0, min(100.0, float(humidity_pct)))
    solar_clamped = max(0.0, min(1.0, float(solar_norm)))
    es = 0.6108 * math.exp((17.27 * temp_c) / (temp_c + 237.3))
    ea = es * (hum_clamped / 100.0)
    vpd = max(0.0, es - ea)
    et_loss = (0.12 + 0.36 * vpd + 0.45 * solar_clamped) * max(0.25, min(1.25, soil_moisture / 35.0))
    drainage = drainage_rate * max(0.0, soil_moisture - 65.0)
    gain = rain_mm * 0.85 + irrigation_mm * 0.92
    return float(max(5.0, min(95.0, soil_moisture - et_loss - drainage + gain)))


def evaluate_pump_hysteresis(
    current_moisture: float,
    predicted_min_moisture: float,
    dry_threshold: float,
    wet_threshold: float,
    current_pump_on: bool = False,
    elapsed_since_switch_sec: float = 60.0,
    cooldown_sec: float = 4.0,
) -> bool:
    """Evaluate deterministic pump hysteresis state."""
    lib = _load_c_library()
    if lib is not None:
        res = lib.evaluate_pump_hysteresis(
            float(current_moisture),
            float(predicted_min_moisture),
            float(dry_threshold),
            float(wet_threshold),
            1 if current_pump_on else 0,
            float(elapsed_since_switch_sec),
            float(cooldown_sec),
        )
        return bool(res)

    effective_moisture = min(current_moisture, predicted_min_moisture)
    if current_pump_on:
        return current_moisture < wet_threshold
    return elapsed_since_switch_sec >= cooldown_sec and effective_moisture <= dry_threshold


def compute_regression_metrics_fast(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE (%), and R^2 via C kernel when available, else NumPy."""
    yt = np.ascontiguousarray(np.asarray(y_true, dtype=np.float64).ravel())
    yp = np.ascontiguousarray(np.asarray(y_pred, dtype=np.float64).ravel())
    if yt.size == 0 or yt.size != yp.size:
        raise ValueError("y_true and y_pred must be non-empty arrays of identical length")

    lib = _load_c_library()
    if lib is not None:
        rmse = ctypes.c_double()
        mae = ctypes.c_double()
        mape = ctypes.c_double()
        r2 = ctypes.c_double()
        rc = lib.compute_regression_metrics(
            yt.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            yp.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            int(yt.size),
            ctypes.byref(rmse),
            ctypes.byref(mae),
            ctypes.byref(mape),
            ctypes.byref(r2),
        )
        if rc == 0:
            return {
                "rmse": float(rmse.value),
                "mae": float(mae.value),
                "mape": float(mape.value),
                "r2": float(r2.value),
            }

    err = yp - yt
    rmse_val = float(np.sqrt(np.mean(err**2)))
    mae_val = float(np.mean(np.abs(err)))
    nonzero = np.abs(yt) > 1e-6
    mape_val = float(np.mean(np.abs(err[nonzero] / yt[nonzero])) * 100.0) if np.any(nonzero) else 0.0
    ss_res = float(np.sum(err**2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    r2_val = float(1.0 - ss_res / ss_tot) if ss_tot > 1e-12 else 0.0
    return {"rmse": rmse_val, "mae": mae_val, "mape": mape_val, "r2": r2_val}

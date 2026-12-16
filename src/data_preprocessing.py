"""Data ingestion, synthetic dataset generation, feature engineering, and leak-free preprocessing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

from src.c_bridge import compute_evapotranspiration_step
from src.config import (
    ALL_FEATURE_COLUMNS,
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VAL_RATIO,
    SEED,
    TARGET_COLUMN,
)


@dataclass
class PreparedDatasets:
    """Container holding leak-free scaled train/val/test sequences and fitted scalers."""

    X_train: np.ndarray
    y_train: np.ndarray
    ts_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    ts_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    ts_test: np.ndarray
    feature_scaler: MinMaxScaler | StandardScaler
    target_scaler: MinMaxScaler | StandardScaler
    feature_columns: list[str]
    lookback: int
    horizon: int
    df_processed: pd.DataFrame
    split_indices: tuple[int, int]

    def inverse_transform_target(self, values: np.ndarray) -> np.ndarray:
        """Convert scaled target values back to soil moisture percentage (%)."""
        arr = np.asarray(values, dtype=np.float64)
        orig_shape = arr.shape
        flat = arr.reshape(-1, 1)
        inv = self.target_scaler.inverse_transform(flat)
        return inv.reshape(orig_shape)


def generate_synthetic_irrigation_dataset(
    n_hours: int = 4320,
    start_date: str = "2026-01-01 00:00:00",
    seed: int = SEED,
    save_path: str | Path | None = None,
) -> pd.DataFrame:
    """Generate a realistic multi-month hourly precision irrigation time-series dataset.

    Models:
        - Seasonal + diurnal temperature and inverse relative humidity dynamics
        - Solar radiation bell curve during daylight hours with cloud variability
        - Stochastic convective rainfall clusters
        - Physics-informed soil water balance (ET loss, deep percolation drainage, rain/irrigation gain)
        - Realistic irrigation pulses when soil drops into dry stress

    Returns:
        DataFrame with columns: timestamp, soil_moisture, temperature, humidity,
        rainfall, solar_radiation, irrigation_applied_mm.
    """
    if n_hours < 200:
        raise ValueError("n_hours must be at least 200 for train/val/test windowing")

    rng = np.random.default_rng(seed)
    timestamps = pd.date_range(start=start_date, periods=n_hours, freq="1h")

    hours = np.arange(n_hours, dtype=np.float64)
    hour_of_day = hours % 24.0
    day_of_year = (hours / 24.0) % 365.0

    # Cloud factor (slowly varying AR(1) process)
    cloud = np.zeros(n_hours, dtype=np.float64)
    cloud[0] = 0.2
    for t in range(1, n_hours):
        cloud[t] = np.clip(0.85 * cloud[t - 1] + 0.15 * rng.uniform(0.0, 0.8), 0.0, 0.9)

    # Solar radiation (normalized 0..1, scaled to W/m^2)
    daylight = np.maximum(0.0, np.sin(np.pi * (hour_of_day - 6.0) / 12.0))
    solar_norm = np.where((hour_of_day >= 6.0) & (hour_of_day <= 18.0), daylight * (1.0 - 0.65 * cloud), 0.0)
    solar_wm2 = solar_norm * 920.0

    # Diurnal + seasonal temperature (°C)
    seasonal_temp = 26.0 + 6.0 * np.sin(2.0 * np.pi * (day_of_year - 30.0) / 365.0)
    diurnal_temp = 6.5 * np.sin(2.0 * np.pi * (hour_of_day - 9.0) / 24.0) * (1.0 - 0.35 * cloud)
    temp_noise = rng.normal(0.0, 0.45, size=n_hours)
    temperature = np.clip(seasonal_temp + diurnal_temp + temp_noise, 10.0, 44.0)

    # Stochastic rainfall events (clusters of 2-6 hours)
    rainfall = np.zeros(n_hours, dtype=np.float64)
    t_idx = 0
    while t_idx < n_hours:
        if rng.random() < 0.018:
            duration = int(rng.integers(2, 7))
            intensity = rng.uniform(1.5, 9.5)
            for k in range(duration):
                if t_idx + k < n_hours:
                    rainfall[t_idx + k] = round(float(intensity * rng.uniform(0.5, 1.3)), 2)
            t_idx += duration + int(rng.integers(12, 48))
        else:
            t_idx += 1

    # Relative humidity (%) anti-correlated with temperature and boosted by rain
    base_hum = 62.0 - 2.1 * (temperature - 25.0) + 18.0 * cloud + np.where(rainfall > 0, 16.0, 0.0)
    humidity = np.clip(base_hum + rng.normal(0.0, 2.0, size=n_hours), 18.0, 98.0)

    # Soil moisture (%) trajectory using physics kernel + realistic multi-hour drip irrigation pulses
    soil_moisture = np.zeros(n_hours, dtype=np.float64)
    irrigation_mm = np.zeros(n_hours, dtype=np.float64)
    soil_moisture[0] = 52.0
    hours_since_irrig = 24
    irrig_steps_left = 0

    for t in range(1, n_hours):
        irrig = 0.0
        # Trigger a 3-hour scheduled irrigation cycle when soil drops below 32%
        if irrig_steps_left > 0:
            irrig = 6.5
            irrig_steps_left -= 1
            hours_since_irrig = 0
        elif soil_moisture[t - 1] < 32.0 and hours_since_irrig >= 12 and rainfall[t] < 0.5:
            irrig = 6.5
            irrig_steps_left = 2  # 3 total hours of controlled irrigation (~19.5 mm)
            hours_since_irrig = 0
        else:
            hours_since_irrig += 1

        irrigation_mm[t] = round(irrig, 2)
        next_m = compute_evapotranspiration_step(
            soil_moisture=float(soil_moisture[t - 1]),
            temp_c=float(temperature[t]),
            humidity_pct=float(humidity[t]),
            solar_norm=float(solar_norm[t]),
            rain_mm=float(rainfall[t]),
            irrigation_mm=irrig,
            drainage_rate=0.055,
        )
        # Small sensor measurement jitter
        soil_moisture[t] = float(np.clip(next_m + rng.normal(0.0, 0.25), 8.0, 92.0))

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "soil_moisture": np.round(soil_moisture, 3),
            "temperature": np.round(temperature, 3),
            "humidity": np.round(humidity, 3),
            "rainfall": np.round(rainfall, 3),
            "solar_radiation": np.round(solar_wm2, 2),
            "irrigation_applied_mm": irrigation_mm,
        }
    )

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out_path, index=False)

    return df


def _normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize common CSV header variants to canonical column names."""
    renamed = df.copy()
    renamed.columns = [str(c).strip().lower().replace(" ", "_") for c in renamed.columns]

    alias_map = {
        "datetime": "timestamp",
        "date": "timestamp",
        "time": "timestamp",
        "moisture": "soil_moisture",
        "soil_moisture_pct": "soil_moisture",
        "soil": "soil_moisture",
        "temp": "temperature",
        "temp_c": "temperature",
        "temperature_c": "temperature",
        "hum": "humidity",
        "humidity_pct": "humidity",
        "rh": "humidity",
        "rain": "rainfall",
        "rain_mm": "rainfall",
        "precipitation": "rainfall",
        "solar": "solar_radiation",
    }
    for old_col, new_col in alias_map.items():
        if old_col in renamed.columns and new_col not in renamed.columns:
            renamed = renamed.rename(columns={old_col: new_col})
    return renamed


def load_sensor_csv(source: str | Path | Any) -> pd.DataFrame:
    """Load and validate a sensor CSV file or file-like buffer.

    Required columns (after alias normalization):
        timestamp, soil_moisture, temperature, humidity
    Optional columns:
        rainfall, solar_radiation
    """
    df = pd.read_csv(source)
    df = _normalize_column_names(df)

    required = {"timestamp", "soil_moisture", "temperature", "humidity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {sorted(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    if "rainfall" not in df.columns:
        df["rainfall"] = 0.0

    numeric_cols = ["soil_moisture", "temperature", "humidity", "rainfall"]
    if "solar_radiation" in df.columns:
        numeric_cols.append("solar_radiation")

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # Impute missing numeric values cleanly via linear interpolation + edge fill
    df[numeric_cols] = df[numeric_cols].interpolate(method="linear", limit_direction="both")
    df[numeric_cols] = df[numeric_cols].ffill().bfill()

    # Clamp physical ranges
    df["soil_moisture"] = df["soil_moisture"].clip(0.0, 100.0)
    df["humidity"] = df["humidity"].clip(0.0, 100.0)
    df["rainfall"] = df["rainfall"].clip(0.0, None)

    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add thermodynamic (VPD) and cyclical temporal features without leakage."""
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"])

    hour_frac = ts.dt.hour + ts.dt.minute / 60.0
    day_of_year = ts.dt.dayofyear.astype(np.float64)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour_frac / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour_frac / 24.0)
    out["day_sin"] = np.sin(2.0 * np.pi * day_of_year / 365.25)
    out["day_cos"] = np.cos(2.0 * np.pi * day_of_year / 365.25)

    if "solar_radiation" not in out.columns:
        daylight = np.maximum(0.0, np.sin(np.pi * (hour_frac - 6.0) / 12.0))
        out["solar_radiation"] = np.where((hour_frac >= 6.0) & (hour_frac <= 18.0), daylight * 850.0, 0.0)

    # Vapor Pressure Deficit (kPa) via Tetens formula
    temp = out["temperature"].to_numpy(dtype=np.float64)
    hum = out["humidity"].to_numpy(dtype=np.float64)
    es = 0.6108 * np.exp((17.27 * temp) / (temp + 237.3))
    ea = es * (np.clip(hum, 0.0, 100.0) / 100.0)
    out["vpd"] = np.maximum(0.0, es - ea)

    return out


def create_sliding_windows(
    features: np.ndarray,
    targets: np.ndarray,
    timestamps: np.ndarray,
    lookback: int,
    horizon: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build sliding window sequences `(X, y, target_timestamps)` from contiguous arrays."""
    n_rows = len(features)
    max_start = n_rows - lookback - horizon + 1
    if max_start <= 0:
        raise ValueError(
            f"Not enough rows ({n_rows}) for lookback={lookback} and horizon={horizon}"
        )

    X_list = []
    y_list = []
    ts_list = []
    for i in range(max_start):
        X_list.append(features[i : i + lookback])
        y_list.append(targets[i + lookback : i + lookback + horizon, 0])
        ts_list.append(timestamps[i + lookback])

    return (
        np.asarray(X_list, dtype=np.float32),
        np.asarray(y_list, dtype=np.float32),
        np.asarray(ts_list),
    )


def prepare_datasets(
    df: pd.DataFrame,
    lookback: int = DEFAULT_LOOKBACK,
    horizon: int = DEFAULT_HORIZON,
    train_ratio: float = DEFAULT_TRAIN_RATIO,
    val_ratio: float = DEFAULT_VAL_RATIO,
    scaler_type: Literal["minmax", "standard"] = "minmax",
    feature_columns: list[str] | None = None,
) -> PreparedDatasets:
    """Chronologically split, fit scalers strictly on training data, and create windows.

    Guarantees zero temporal and scaling data leakage between train, validation, and test sets.
    """
    if not (0.4 <= train_ratio <= 0.85) or not (0.05 <= val_ratio <= 0.35):
        raise ValueError("Invalid train/val split ratios")
    if train_ratio + val_ratio >= 0.98:
        raise ValueError("train_ratio + val_ratio must leave room for test split")

    df_proc = engineer_features(df)
    cols = feature_columns or list(ALL_FEATURE_COLUMNS)

    n = len(df_proc)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    df_train = df_proc.iloc[:train_end].reset_index(drop=True)
    df_val = df_proc.iloc[train_end:val_end].reset_index(drop=True)
    df_test = df_proc.iloc[val_end:].reset_index(drop=True)

    scaler_cls = MinMaxScaler if scaler_type == "minmax" else StandardScaler
    feature_scaler = scaler_cls()
    target_scaler = scaler_cls()

    # Fit ONLY on training partition
    X_train_scaled = feature_scaler.fit_transform(df_train[cols].to_numpy(dtype=np.float64))
    y_train_scaled = target_scaler.fit_transform(df_train[[TARGET_COLUMN]].to_numpy(dtype=np.float64))

    X_val_scaled = feature_scaler.transform(df_val[cols].to_numpy(dtype=np.float64))
    y_val_scaled = target_scaler.transform(df_val[[TARGET_COLUMN]].to_numpy(dtype=np.float64))

    X_test_scaled = feature_scaler.transform(df_test[cols].to_numpy(dtype=np.float64))
    y_test_scaled = target_scaler.transform(df_test[[TARGET_COLUMN]].to_numpy(dtype=np.float64))

    X_train, y_train, ts_train = create_sliding_windows(
        X_train_scaled, y_train_scaled, df_train["timestamp"].to_numpy(), lookback, horizon
    )
    X_val, y_val, ts_val = create_sliding_windows(
        X_val_scaled, y_val_scaled, df_val["timestamp"].to_numpy(), lookback, horizon
    )
    X_test, y_test, ts_test = create_sliding_windows(
        X_test_scaled, y_test_scaled, df_test["timestamp"].to_numpy(), lookback, horizon
    )

    return PreparedDatasets(
        X_train=X_train,
        y_train=y_train,
        ts_train=ts_train,
        X_val=X_val,
        y_val=y_val,
        ts_val=ts_val,
        X_test=X_test,
        y_test=y_test,
        ts_test=ts_test,
        feature_scaler=feature_scaler,
        target_scaler=target_scaler,
        feature_columns=cols,
        lookback=lookback,
        horizon=horizon,
        df_processed=df_proc,
        split_indices=(train_end, val_end),
    )

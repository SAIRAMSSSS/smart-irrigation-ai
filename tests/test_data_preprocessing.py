"""Tests for data generation, CSV ingestion, feature engineering, and leak-free splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data_preprocessing import (
    generate_synthetic_irrigation_dataset,
    load_sensor_csv,
    prepare_datasets,
)


def test_synthetic_dataset_shape_and_bounds() -> None:
    df = generate_synthetic_irrigation_dataset(n_hours=300, seed=42)
    assert len(df) == 300
    assert {"timestamp", "soil_moisture", "temperature", "humidity", "rainfall"}.issubset(df.columns)
    assert df["soil_moisture"].between(5.0, 95.0).all()
    assert df["humidity"].between(10.0, 100.0).all()
    assert not df.isna().any().any()


def test_load_sensor_csv_aliases_and_missing_values(tmp_path: Path) -> None:
    csv_file = tmp_path / "sensor.csv"
    df_in = pd.DataFrame(
        {
            "datetime": ["2026-01-01 02:00", "2026-01-01 00:00", "2026-01-01 01:00"],
            "moisture": [42.0, 45.0, np.nan],
            "temp_c": [26.0, 24.0, 25.0],
            "rh": [60.0, 65.0, 62.0],
        }
    )
    df_in.to_csv(csv_file, index=False)

    df_out = load_sensor_csv(csv_file)
    assert list(df_out["soil_moisture"]) == pytest.approx([45.0, 43.5, 42.0])
    assert "rainfall" in df_out.columns
    assert df_out["timestamp"].is_monotonic_increasing


def test_load_sensor_csv_missing_required_raises(tmp_path: Path) -> None:
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame({"timestamp": ["2026-01-01"], "temperature": [25.0]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_sensor_csv(bad_csv)


def test_prepare_datasets_zero_leakage_and_shapes() -> None:
    df = generate_synthetic_irrigation_dataset(n_hours=360, seed=7)
    prepared = prepare_datasets(df, lookback=24, horizon=6, scaler_type="minmax")

    assert prepared.X_train.shape[1:] == (24, len(prepared.feature_columns))
    assert prepared.y_train.shape[1] == 6
    assert prepared.X_val.shape[1:] == (24, len(prepared.feature_columns))
    assert prepared.X_test.shape[1:] == (24, len(prepared.feature_columns))

    # Chronological order strictly preserved across splits
    assert pd.Timestamp(prepared.ts_train[-1]) < pd.Timestamp(prepared.ts_val[0])
    assert pd.Timestamp(prepared.ts_val[-1]) < pd.Timestamp(prepared.ts_test[0])

    # Inverse transform preserves original % range
    inv = prepared.inverse_transform_target(prepared.y_test)
    assert inv.min() >= 5.0
    assert inv.max() <= 95.0

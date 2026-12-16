"""End-to-end training, evaluation, comparison plotting, and artifact saving."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.c_bridge import compute_regression_metrics_fast
from src.config import (
    DATA_DIR,
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    MODELS_DIR,
    OUTPUT_DIR,
    PLOTS_DIR,
    SEED,
)
from src.data_preprocessing import (
    PreparedDatasets,
    generate_synthetic_irrigation_dataset,
    load_sensor_csv,
    prepare_datasets,
)
from src.models import build_model


def set_global_seeds(seed: int = SEED) -> None:
    """Fix Python, NumPy, and TensorFlow random seeds for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _plot_training_curves(histories: dict[str, dict[str, list[float]]], out_path: Path) -> None:
    """Plot training vs validation MSE loss curves across all four models."""
    sns.set_theme(style="whitegrid")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False)
    axes_flat = axes.ravel()

    for idx, model_name in enumerate(MODEL_NAMES):
        ax = axes_flat[idx]
        hist = histories.get(model_name, {})
        epochs = range(1, len(hist.get("loss", [])) + 1)
        if epochs:
            ax.plot(epochs, hist["loss"], label="Train Loss (MSE)", linewidth=2.0, color="#1f77b4")
            ax.plot(epochs, hist["val_loss"], label="Val Loss (MSE)", linewidth=2.0, linestyle="--", color="#ff7f0e")
        ax.set_title(MODEL_DISPLAY_NAMES.get(model_name, model_name), fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Scaled MSE Loss")
        ax.legend(loc="upper right", fontsize=9)
        ax.grid(True, alpha=0.3)

    fig.suptitle("Training vs Validation Loss Curves (All 4 Architectures)", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_rmse_mae_comparison(metrics_df: pd.DataFrame, out_path: Path) -> None:
    """Generate grouped bar chart comparing RMSE and MAE across all four models."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5.5))

    x = np.arange(len(metrics_df))
    width = 0.36
    bars_rmse = ax.bar(x - width / 2, metrics_df["RMSE (%)"], width, label="RMSE (%)", color="#2563eb")
    bars_mae = ax.bar(x + width / 2, metrics_df["MAE (%)"], width, label="MAE (%)", color="#10b981")

    ax.set_ylabel("Error (% Soil Moisture)", fontsize=11)
    ax.set_title("Model Benchmark: Test Set RMSE & MAE Comparison", fontsize=13, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_df["Model"], rotation=12, ha="right", fontsize=10)
    max_err = max(float(metrics_df["RMSE (%)"].max()), float(metrics_df["MAE (%)"].max()))
    ax.set_ylim(0.0, max_err * 1.18)
    ax.legend(loc="upper right", ncol=2, fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    for bar in list(bars_rmse) + list(bars_mae):
        height = bar.get_height()
        ax.annotate(
            f"{height:.3f}",
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_actual_vs_predicted(
    timestamps: np.ndarray,
    y_actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_path: Path,
    max_points: int = 240,
) -> None:
    """Plot Actual vs Predicted step-1 soil moisture trajectory on the test split."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(14, 5.5))

    n_show = min(max_points, len(y_actual))
    ts_slice = pd.to_datetime(timestamps[:n_show])
    actual_slice = y_actual[:n_show, 0]

    ax.plot(ts_slice, actual_slice, label="Actual Soil Moisture", color="#111827", linewidth=2.4, zorder=5)

    palette = {
        "LSTM": ("#9ca3af", ":"),
        "Standard_Transformer": ("#f59e0b", "--"),
        "SA_BiLSTM": ("#10b981", "-."),
        "Temporal_Transformer": ("#2563eb", "-"),
    }
    for model_name in MODEL_NAMES:
        if model_name not in predictions:
            continue
        color, linestyle = palette.get(model_name, ("#6366f1", "-"))
        ax.plot(
            ts_slice,
            predictions[model_name][:n_show, 0],
            label=model_name.replace("_", " "),
            color=color,
            linestyle=linestyle,
            linewidth=1.8,
            alpha=0.92,
        )

    ax.set_title("Test Set Soil Moisture Forecast (t+1h): Actual vs Predicted", fontsize=13, fontweight="bold")
    ax.set_xlabel("Timestamp")
    ax.set_ylabel("Soil Moisture (%)")
    ax.legend(loc="best", ncol=3, fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def _plot_error_distribution(
    y_actual: np.ndarray,
    predictions: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot prediction residual distributions across all four models."""
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(10, 5))

    residuals = []
    for model_name in MODEL_NAMES:
        if model_name in predictions:
            err = (predictions[model_name][:, 0] - y_actual[:, 0]).ravel()
            for val in err:
                residuals.append({"Model": model_name.replace("_", " "), "Error (%)": float(val)})

    res_df = pd.DataFrame(residuals)
    sns.boxplot(data=res_df, x="Model", y="Error (%)", hue="Model", legend=False, ax=ax, palette="Set2")
    ax.axhline(0.0, color="#ef4444", linestyle="--", linewidth=1.2)
    ax.set_title("Test Set Residual Error Distribution (t+1h)", fontsize=13, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_training_and_evaluation(
    csv_path: str | Path | None = None,
    n_synthetic_hours: int = 4320,
    lookback: int = DEFAULT_LOOKBACK,
    horizon: int = DEFAULT_HORIZON,
    epochs: int = 35,
    batch_size: int = 32,
    scaler_type: str = "minmax",
    output_dir: str | Path = OUTPUT_DIR,
    seed: int = SEED,
    verbose: int = 1,
) -> dict[str, Any]:
    """Run full pipeline: ingest/generate -> preprocess -> train 4 models -> evaluate -> export."""
    set_global_seeds(seed)

    out_root = Path(output_dir)
    models_dir = out_root / "models"
    plots_dir = out_root / "plots"
    models_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data Loading or Realistic Synthetic Fallback
    if csv_path is not None and Path(csv_path).exists():
        df = load_sensor_csv(csv_path)
        data_source = str(csv_path)
    else:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        default_csv = DATA_DIR / "sample_sensor_data.csv"
        df = generate_synthetic_irrigation_dataset(
            n_hours=n_synthetic_hours,
            seed=seed,
            save_path=default_csv,
        )
        data_source = f"synthetic_physics_generator ({default_csv})"

    # 2. Leak-free Preprocessing
    prepared: PreparedDatasets = prepare_datasets(
        df=df,
        lookback=lookback,
        horizon=horizon,
        scaler_type=scaler_type,  # type: ignore[arg-type]
    )

    joblib.dump(prepared.feature_scaler, models_dir / "feature_scaler.joblib")
    joblib.dump(prepared.target_scaler, models_dir / "target_scaler.joblib")

    y_test_actual = prepared.inverse_transform_target(prepared.y_test)
    input_shape = (prepared.X_train.shape[1], prepared.X_train.shape[2])

    histories: dict[str, dict[str, list[float]]] = {}
    predictions_pct: dict[str, np.ndarray] = {}
    metrics_rows: list[dict[str, Any]] = []

    # 3. Train & Evaluate Each Model Identically
    for model_name in MODEL_NAMES:
        tf.keras.backend.clear_session()
        set_global_seeds(seed)

        model = build_model(model_name, input_shape=input_shape, horizon=horizon)
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=7,
                restore_best_weights=True,
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor="val_loss",
                factor=0.5,
                patience=3,
                min_lr=1e-5,
            ),
        ]

        t_train_start = time.perf_counter()
        hist = model.fit(
            prepared.X_train,
            prepared.y_train,
            validation_data=(prepared.X_val, prepared.y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
        )
        train_time_sec = time.perf_counter() - t_train_start

        model_path = models_dir / f"{model_name}.keras"
        model.save(model_path)

        histories[model_name] = {
            k: [float(v) for v in vals] for k, vals in hist.history.items()
        }

        # Warmup once, then measure inference latency on test set
        _ = model.predict(prepared.X_test[:1], verbose=0)
        t_inf_start = time.perf_counter()
        y_pred_scaled = model.predict(prepared.X_test, batch_size=batch_size, verbose=0)
        inf_total_ms = (time.perf_counter() - t_inf_start) * 1000.0
        inf_per_sample_ms = inf_total_ms / max(1, len(prepared.X_test))

        y_pred_pct = prepared.inverse_transform_target(y_pred_scaled)
        predictions_pct[model_name] = y_pred_pct

        # Compute overall multi-horizon metrics AND step-1 (t+1h) metrics
        overall_metrics = compute_regression_metrics_fast(y_test_actual, y_pred_pct)
        step1_metrics = compute_regression_metrics_fast(y_test_actual[:, 0], y_pred_pct[:, 0])

        metrics_rows.append(
            {
                "Model": model_name.replace("_", " "),
                "Model_Key": model_name,
                "Display_Name": MODEL_DISPLAY_NAMES[model_name],
                "RMSE (%)": round(overall_metrics["rmse"], 4),
                "MAE (%)": round(overall_metrics["mae"], 4),
                "MAPE (%)": round(overall_metrics["mape"], 3),
                "R2": round(overall_metrics["r2"], 4),
                "Step1_RMSE (%)": round(step1_metrics["rmse"], 4),
                "Step1_MAE (%)": round(step1_metrics["mae"], 4),
                "Inference_ms_per_sample": round(inf_per_sample_ms, 4),
                "Train_Time_sec": round(train_time_sec, 2),
                "Epochs_Trained": len(hist.history["loss"]),
                "Parameters": int(model.count_params()),
            }
        )

    metrics_df = pd.DataFrame(metrics_rows).sort_values("RMSE (%)").reset_index(drop=True)
    metrics_df.to_csv(out_root / "metrics_comparison.csv", index=False)
    (out_root / "metrics_comparison.json").write_text(
        metrics_df.to_json(orient="records", indent=2),
        encoding="utf-8",
    )

    # Save training histories
    (out_root / "training_histories.json").write_text(
        json.dumps(histories, indent=2),
        encoding="utf-8",
    )

    # Save test set actual vs predicted table (step-1 + full horizon JSON)
    pred_table = pd.DataFrame(
        {
            "timestamp": pd.to_datetime(prepared.ts_test).astype(str),
            "actual_t1": np.round(y_test_actual[:, 0], 3),
        }
    )
    for model_name in MODEL_NAMES:
        pred_table[f"pred_{model_name}_t1"] = np.round(predictions_pct[model_name][:, 0], 3)
        if horizon > 1:
            pred_table[f"pred_{model_name}_t{horizon}"] = np.round(predictions_pct[model_name][:, -1], 3)
    if horizon > 1:
        pred_table[f"actual_t{horizon}"] = np.round(y_test_actual[:, -1], 3)
    pred_table.to_csv(out_root / "predictions_test.csv", index=False)

    # Save experiment metadata
    metadata = {
        "data_source": data_source,
        "total_rows": len(df),
        "train_windows": int(len(prepared.X_train)),
        "val_windows": int(len(prepared.X_val)),
        "test_windows": int(len(prepared.X_test)),
        "lookback": lookback,
        "horizon": horizon,
        "scaler_type": scaler_type,
        "feature_columns": prepared.feature_columns,
        "best_model_by_rmse": str(metrics_df.iloc[0]["Model_Key"]),
        "seed": seed,
    }
    (out_root / "experiment_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    # 4. Generate Comparison Plots
    _plot_training_curves(histories, plots_dir / "training_loss_curves.png")
    _plot_rmse_mae_comparison(metrics_df, plots_dir / "rmse_mae_comparison.png")
    _plot_actual_vs_predicted(
        prepared.ts_test,
        y_test_actual,
        predictions_pct,
        plots_dir / "actual_vs_predicted.png",
    )
    _plot_error_distribution(
        y_test_actual,
        predictions_pct,
        plots_dir / "error_distribution.png",
    )

    return {
        "metrics": metrics_df,
        "metadata": metadata,
        "output_dir": str(out_root),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train & evaluate LSTM, Standard Transformer, SA-BiLSTM, and Temporal Transformer."
    )
    parser.add_argument("--csv", type=str, default=None, help="Optional CSV dataset path")
    parser.add_argument("--hours", type=int, default=4320, help="Synthetic hours if CSV omitted")
    parser.add_argument("--lookback", type=int, default=DEFAULT_LOOKBACK, help="Input sequence length")
    parser.add_argument("--horizon", type=int, default=DEFAULT_HORIZON, help="Forecast steps ahead")
    parser.add_argument("--epochs", type=int, default=35, help="Max training epochs")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size")
    parser.add_argument("--scaler", choices=["minmax", "standard"], default="minmax")
    parser.add_argument("--output-dir", type=str, default=str(OUTPUT_DIR))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    summary = run_training_and_evaluation(
        csv_path=args.csv,
        n_synthetic_hours=args.hours,
        lookback=args.lookback,
        horizon=args.horizon,
        epochs=args.epochs,
        batch_size=args.batch_size,
        scaler_type=args.scaler,
        output_dir=args.output_dir,
        seed=args.seed,
        verbose=0 if args.quiet else 1,
    )
    print("\n=== TEST SET MODEL COMPARISON ===")
    print(summary["metrics"].to_string(index=False))

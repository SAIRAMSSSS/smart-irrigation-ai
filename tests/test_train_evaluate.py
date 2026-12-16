"""Smoke integration test for end-to-end training, evaluation, and plot generation."""

from __future__ import annotations

from pathlib import Path

from src.train_evaluate import run_training_and_evaluation


def test_end_to_end_training_smoke(tmp_path: Path) -> None:
    res = run_training_and_evaluation(
        n_synthetic_hours=260,
        lookback=12,
        horizon=3,
        epochs=2,
        batch_size=16,
        output_dir=tmp_path,
        verbose=0,
    )
    metrics_df = res["metrics"]
    assert len(metrics_df) == 4
    assert (tmp_path / "metrics_comparison.csv").exists()
    assert (tmp_path / "predictions_test.csv").exists()
    assert (tmp_path / "plots" / "actual_vs_predicted.png").exists()
    assert (tmp_path / "plots" / "rmse_mae_comparison.png").exists()
    assert (tmp_path / "plots" / "training_loss_curves.png").exists()
    assert (tmp_path / "models" / "Temporal_Transformer.keras").exists()
    assert (tmp_path / "models" / "SA_BiLSTM.keras").exists()

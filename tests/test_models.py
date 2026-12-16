"""Tests for all 4 Keras architectures and serialization roundtrip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import tensorflow as tf

from src.config import MODEL_NAMES
from src.models import (
    AttentionPoolingLayer,
    FeatureGatingLayer,
    LastStepSlice,
    LearnablePositionalEncoding,
    SinusoidalPositionalEncoding,
    build_model,
)


@pytest.mark.parametrize("model_name", MODEL_NAMES)
def test_model_build_forward_and_save_reload(model_name: str, tmp_path: Path) -> None:
    input_shape = (24, 10)
    horizon = 6
    model = build_model(model_name, input_shape=input_shape, horizon=horizon)

    x = np.random.default_rng(42).normal(size=(4, 24, 10)).astype(np.float32)
    y_pred = model.predict(x, verbose=0)
    assert y_pred.shape == (4, horizon)
    assert np.all(np.isfinite(y_pred))

    save_path = tmp_path / f"{model_name}.keras"
    model.save(save_path)
    reloaded = tf.keras.models.load_model(
        save_path,
        custom_objects={
            "SinusoidalPositionalEncoding": SinusoidalPositionalEncoding,
            "LearnablePositionalEncoding": LearnablePositionalEncoding,
            "LastStepSlice": LastStepSlice,
            "FeatureGatingLayer": FeatureGatingLayer,
            "AttentionPoolingLayer": AttentionPoolingLayer,
        },
    )
    y_reload = reloaded.predict(x, verbose=0)
    np.testing.assert_allclose(y_pred, y_reload, atol=1e-5)

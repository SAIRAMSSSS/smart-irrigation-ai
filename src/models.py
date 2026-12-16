"""Deep learning architectures for soil moisture forecasting (TensorFlow / Keras).

Implements four models trained on identical sliding-window inputs:
    1. Baseline 1: Stacked LSTM
    2. Baseline 2: Standard Transformer (Encoder-only)
    3. Proposed 1: Temporal Transformer (Feature Gating + Causal Conv + Temporal Attention)
    4. Proposed 2: SA-BiLSTM (Bidirectional LSTM + Self-Attention Pooling)
"""

from __future__ import annotations

from typing import Any

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


@keras.utils.register_keras_serializable(package="SmartIrrigation")
class SinusoidalPositionalEncoding(layers.Layer):
    """Fixed sinusoidal positional encoding for sequence-to-horizon time-series models."""

    def __init__(self, max_len: int = 256, d_model: int = 64, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model

        pos = np.arange(max_len)[:, np.newaxis]
        i = np.arange(d_model)[np.newaxis, :]
        angle_rates = 1.0 / np.power(10000.0, (2 * (i // 2)) / np.float32(d_model))
        angle_rads = pos * angle_rates

        pe = np.zeros((max_len, d_model), dtype=np.float32)
        pe[:, 0::2] = np.sin(angle_rads[:, 0::2])
        pe[:, 1::2] = np.cos(angle_rads[:, 1::2])
        self.pos_encoding = tf.constant(pe[np.newaxis, :, :], dtype=tf.float32)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(inputs)[1]
        return inputs + self.pos_encoding[:, :seq_len, :]

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"max_len": self.max_len, "d_model": self.d_model})
        return config


@keras.utils.register_keras_serializable(package="SmartIrrigation")
class LearnablePositionalEncoding(layers.Layer):
    """Learnable positional embedding added to sequence representations."""

    def __init__(self, max_len: int = 256, d_model: int = 64, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.max_len = max_len
        self.d_model = d_model

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        self.pos_emb = layers.Embedding(
            input_dim=self.max_len, output_dim=self.d_model, name="pos_embedding"
        )
        self.pos_emb.build((None,))
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        seq_len = tf.shape(inputs)[1]
        positions = tf.range(start=0, limit=seq_len, delta=1)
        return inputs + self.pos_emb(positions)[tf.newaxis, :, :]

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"max_len": self.max_len, "d_model": self.d_model})
        return config


@keras.utils.register_keras_serializable(package="SmartIrrigation")
class LastStepSlice(layers.Layer):
    """Extracts the final time step `(B, D)` from a sequence tensor `(B, T, D)`."""

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        return inputs[:, -1, :]


@keras.utils.register_keras_serializable(package="SmartIrrigation")
class FeatureGatingLayer(layers.Layer):
    """Variable-selection feature gating + Gated Linear Unit (GLU) projection."""

    def __init__(self, d_model: int = 64, dropout_rate: float = 0.1, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.d_model = d_model
        self.dropout_rate = dropout_rate

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        num_features = int(input_shape[-1])
        self.feature_gate = layers.Dense(num_features, activation="sigmoid", name="var_gate")
        self.proj_linear = layers.Dense(self.d_model, name="glu_val")
        self.proj_gate = layers.Dense(self.d_model, activation="sigmoid", name="glu_sig")
        self.dropout = layers.Dropout(self.dropout_rate)
        self.norm = layers.LayerNormalization(epsilon=1e-6)
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        weights = self.feature_gate(inputs)
        gated_inputs = inputs * weights
        projected = self.proj_linear(gated_inputs) * self.proj_gate(gated_inputs)
        projected = self.dropout(projected, training=training)
        return self.norm(projected)

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"d_model": self.d_model, "dropout_rate": self.dropout_rate})
        return config


@keras.utils.register_keras_serializable(package="SmartIrrigation")
class AttentionPoolingLayer(layers.Layer):
    """Additive (Bahdanau-style) self-attention pooling over temporal hidden states."""

    def __init__(self, attn_units: int = 64, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.attn_units = attn_units

    def build(self, input_shape: tuple[int | None, ...]) -> None:
        self.score_proj = layers.Dense(self.attn_units, activation="tanh", name="attn_tanh")
        self.score_vec = layers.Dense(1, use_bias=False, name="attn_score")
        super().build(input_shape)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        scores = self.score_vec(self.score_proj(inputs))  # (B, T, 1)
        weights = tf.nn.softmax(scores, axis=1)
        context = tf.reduce_sum(inputs * weights, axis=1)  # (B, D)
        return context

    def get_config(self) -> dict[str, Any]:
        config = super().get_config()
        config.update({"attn_units": self.attn_units})
        return config


def build_lstm_model(
    input_shape: tuple[int, int],
    horizon: int = 6,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Baseline 1: Stacked LSTM regression model."""
    inputs = keras.Input(shape=input_shape, name="sensor_sequence")
    x = layers.LSTM(64, return_sequences=True, name="lstm_1")(inputs)
    x = layers.Dropout(0.15, name="drop_1")(x)
    x = layers.LSTM(32, return_sequences=False, name="lstm_2")(x)
    x = layers.Dropout(0.15, name="drop_2")(x)
    x = layers.Dense(32, activation="relu", name="fc_1")(x)
    outputs = layers.Dense(horizon, name="moisture_forecast")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="LSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_standard_transformer_model(
    input_shape: tuple[int, int],
    horizon: int = 6,
    d_model: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_layers: int = 2,
    dropout_rate: float = 0.15,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Baseline 2: Standard Encoder-Only Time-Series Transformer."""
    seq_len = input_shape[0]
    inputs = keras.Input(shape=input_shape, name="sensor_sequence")

    x = layers.Dense(d_model, name="input_proj")(inputs)
    x = SinusoidalPositionalEncoding(max_len=max(256, seq_len), d_model=d_model)(x)

    for idx in range(num_layers):
        attn_out = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=max(8, d_model // num_heads),
            dropout=dropout_rate,
            name=f"std_mha_{idx}",
        )(x, x)
        attn_out = layers.Dropout(dropout_rate)(attn_out)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"std_ln1_{idx}")(x + attn_out)

        ffn = layers.Dense(ff_dim, activation="relu", name=f"std_ffn1_{idx}")(x)
        ffn = layers.Dropout(dropout_rate)(ffn)
        ffn = layers.Dense(d_model, name=f"std_ffn2_{idx}")(ffn)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"std_ln2_{idx}")(x + ffn)

    x = layers.GlobalAveragePooling1D(name="global_avg_pool")(x)
    x = layers.Dropout(dropout_rate)(x)
    x = layers.Dense(32, activation="relu", name="fc_1")(x)
    outputs = layers.Dense(horizon, name="moisture_forecast")(x)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Standard_Transformer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_temporal_transformer_model(
    input_shape: tuple[int, int],
    horizon: int = 6,
    d_model: int = 64,
    num_heads: int = 4,
    ff_dim: int = 128,
    num_layers: int = 2,
    dropout_rate: float = 0.1,
    learning_rate: float = 8e-4,
) -> keras.Model:
    """Proposed 1: Temporal Transformer with Variable Gating, Causal Conv & Temporal Attention.

    Architectural highlights vs Standard Transformer:
        1. FeatureGatingLayer suppresses uninformative covariates dynamically per time step.
        2. Causal Conv1D captures local soil drying/wetting gradient before self-attention.
        3. Causal-masked Multi-Head Temporal Attention preserves strict temporal ordering.
        4. Dual readout (attention-pooled global trajectory + latest step state) anchors
           the forecast to current moisture while integrating multi-hour weather dynamics.
    """
    seq_len = input_shape[0]
    inputs = keras.Input(shape=input_shape, name="sensor_sequence")

    x = FeatureGatingLayer(d_model=d_model, dropout_rate=dropout_rate, name="feature_gating")(inputs)
    local_trend = layers.Conv1D(
        filters=d_model,
        kernel_size=3,
        padding="causal",
        activation="gelu",
        name="causal_local_conv",
    )(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="post_conv_ln")(x + local_trend)

    # Combine sinusoidal positional encoding with learnable step embedding
    x = SinusoidalPositionalEncoding(max_len=max(256, seq_len), d_model=d_model)(x)
    x = LearnablePositionalEncoding(max_len=max(256, seq_len), d_model=d_model, name="learnable_pos")(x)

    for idx in range(num_layers):
        attn_out = layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=max(8, d_model // num_heads),
            dropout=dropout_rate,
            name=f"temp_mha_{idx}",
        )(x, x, use_causal_mask=True)
        # Gated skip connection (GLU-style residual gating)
        gate = layers.Dense(d_model, activation="sigmoid", name=f"temp_attn_gate_{idx}")(attn_out)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"temp_ln1_{idx}")(x + attn_out * gate)

        ffn = layers.Dense(ff_dim, activation="gelu", name=f"temp_ffn1_{idx}")(x)
        ffn = layers.Dropout(dropout_rate)(ffn)
        ffn = layers.Dense(d_model, name=f"temp_ffn2_{idx}")(ffn)
        ffn_gate = layers.Dense(d_model, activation="sigmoid", name=f"temp_ffn_gate_{idx}")(ffn)
        x = layers.LayerNormalization(epsilon=1e-6, name=f"temp_ln2_{idx}")(x + ffn * ffn_gate)

    pooled_ctx = AttentionPoolingLayer(attn_units=d_model, name="temporal_attn_pool")(x)
    latest_state = LastStepSlice(name="latest_step_state")(x)
    combined = layers.Concatenate(name="dual_temporal_readout")([pooled_ctx, latest_state])

    head = layers.Dense(64, activation="gelu", name="head_fc")(combined)
    head = layers.Dropout(dropout_rate)(head)
    outputs = layers.Dense(horizon, name="moisture_forecast")(head)

    model = keras.Model(inputs=inputs, outputs=outputs, name="Temporal_Transformer")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_sa_bilstm_model(
    input_shape: tuple[int, int],
    horizon: int = 6,
    dropout_rate: float = 0.10,
    learning_rate: float = 1e-3,
) -> keras.Model:
    """Proposed 2: Self-Attention + Bidirectional LSTM (SA-BiLSTM) Hybrid."""
    inputs = keras.Input(shape=input_shape, name="sensor_sequence")

    x = layers.Bidirectional(
        layers.LSTM(64, return_sequences=True),
        name="bilstm_1",
    )(inputs)
    x = layers.Dropout(dropout_rate)(x)

    x = layers.Bidirectional(
        layers.LSTM(32, return_sequences=True),
        name="bilstm_2",
    )(x)
    x = layers.LayerNormalization(epsilon=1e-6, name="sa_ln_2")(x)

    # Multi-head Self-Attention over BiLSTM temporal sequence
    attn_out = layers.MultiHeadAttention(
        num_heads=4,
        key_dim=16,
        dropout=dropout_rate,
        name="sa_mha",
    )(x, x)
    x = layers.LayerNormalization(epsilon=1e-6, name="sa_ln_3")(x + attn_out)

    attn_pool = AttentionPoolingLayer(attn_units=64, name="sa_attn_pool")(x)
    last_step = LastStepSlice(name="sa_last_step")(x)
    fused = layers.Concatenate(name="sa_bilstm_fusion")([attn_pool, last_step])

    head = layers.Dense(64, activation="gelu", name="sa_fc")(fused)
    head = layers.Dropout(dropout_rate)(head)
    outputs = layers.Dense(horizon, name="moisture_forecast")(head)

    model = keras.Model(inputs=inputs, outputs=outputs, name="SA_BiLSTM")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


def build_model(
    model_name: str,
    input_shape: tuple[int, int],
    horizon: int = 6,
) -> keras.Model:
    """Factory function returning any of the four benchmark/proposed models."""
    builders = {
        "LSTM": build_lstm_model,
        "Standard_Transformer": build_standard_transformer_model,
        "Temporal_Transformer": build_temporal_transformer_model,
        "SA_BiLSTM": build_sa_bilstm_model,
    }
    if model_name not in builders:
        raise ValueError(f"Unknown model '{model_name}'. Expected one of {list(builders)}")
    return builders[model_name](input_shape=input_shape, horizon=horizon)

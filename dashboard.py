"""Interactive Real-Time & Offline Streamlit Dashboard for Precision Smart Irrigation.

Clearly separates:
    1. Software AI Prediction & Scheduling Platform (TensorFlow/Keras real-time &
       batch forecasts, RMSE/MAE evaluation, and predictive irrigation scheduling).
    2. Standalone Physical Hardware Demonstrator Mirror (ESP32 + Capacitive Soil
       Sensor + DHT22 + 0.96" I2C OLED + 1-Channel Relay + 12V Diaphragm Pump).
"""

from __future__ import annotations

import json
import sys
import time
from datetime import timedelta
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import tensorflow as tf

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.c_bridge import is_c_engine_available  # noqa: E402
from src.config import (  # noqa: E402
    CROP_PROFILES,
    DATA_DIR,
    DEFAULT_HORIZON,
    DEFAULT_LOOKBACK,
    ESP32Calibration,
    MODEL_DISPLAY_NAMES,
    MODEL_NAMES,
    MODELS_DIR,
    OUTPUT_DIR,
    CropSoilProfile,
)
from src.data_preprocessing import (  # noqa: E402
    engineer_features,
    generate_synthetic_irrigation_dataset,
    load_sensor_csv,
)
from src.esp32_adapter import (  # noqa: E402
    load_esp32_log_file,
    parse_esp32_serial_lines,
    simulate_esp32_hardware_mirror,
)
from src.inference_service import LIVE_STATE_PATH  # noqa: E402
from src.irrigation_scheduler import compute_irrigation_decision  # noqa: E402
from src.models import (  # noqa: E402
    AttentionPoolingLayer,
    FeatureGatingLayer,
    LastStepSlice,
    LearnablePositionalEncoding,
    SinusoidalPositionalEncoding,
)
from src.realtime_engine import RealTimeSensorStream, list_serial_ports  # noqa: E402

CUSTOM_OBJECTS = {
    "SinusoidalPositionalEncoding": SinusoidalPositionalEncoding,
    "LearnablePositionalEncoding": LearnablePositionalEncoding,
    "LastStepSlice": LastStepSlice,
    "FeatureGatingLayer": FeatureGatingLayer,
    "AttentionPoolingLayer": AttentionPoolingLayer,
}

st.set_page_config(
    page_title="Precision Smart Irrigation | Real-Time AI & ESP32",
    page_icon="🌱",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 2.6rem; padding-bottom: 2rem; }
    [data-testid="stMetricValue"] { font-size: 1.5rem; }
    [data-testid="stMetricLabel"] { font-size: 0.84rem; }
    .oled-screen {
        background: #0a1014;
        color: #7ee7ff;
        font-family: "JetBrains Mono", "Fira Code", monospace;
        border: 3px solid #2c3e50;
        border-radius: 10px;
        padding: 14px 18px;
        line-height: 1.55;
        font-size: 0.92rem;
        box-shadow: inset 0 0 18px rgba(126, 231, 255, 0.12);
    }
    .status-pill {
        display: inline-block;
        padding: 4px 12px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.85rem;
        letter-spacing: 0.03em;
    }
    .pill-on { background: #dc2626; color: #ffffff; }
    .pill-off { background: #059669; color: #ffffff; }
    .pill-live { background: #0284c7; color: #ffffff; }
    .section-tag {
        font-size: 0.75rem;
        text-transform: uppercase;
        letter-spacing: 0.08em;
        font-weight: 700;
        color: #10b981;
        margin-bottom: 0.2rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_trained_artifacts() -> dict[str, object]:
    """Load saved Keras models, scalers, and experiment metadata if available."""
    artifacts: dict[str, object] = {
        "models": {},
        "feature_scaler": None,
        "target_scaler": None,
        "metadata": None,
        "metrics_df": None,
        "predictions_df": None,
        "histories": None,
    }
    feat_scaler_path = MODELS_DIR / "feature_scaler.joblib"
    tgt_scaler_path = MODELS_DIR / "target_scaler.joblib"
    if feat_scaler_path.exists() and tgt_scaler_path.exists():
        artifacts["feature_scaler"] = joblib.load(feat_scaler_path)
        artifacts["target_scaler"] = joblib.load(tgt_scaler_path)

    models_dict = {}
    for name in MODEL_NAMES:
        m_path = MODELS_DIR / f"{name}.keras"
        if m_path.exists():
            models_dict[name] = tf.keras.models.load_model(m_path, custom_objects=CUSTOM_OBJECTS)
    artifacts["models"] = models_dict

    meta_path = OUTPUT_DIR / "experiment_metadata.json"
    if meta_path.exists():
        artifacts["metadata"] = json.loads(meta_path.read_text(encoding="utf-8"))

    metrics_path = OUTPUT_DIR / "metrics_comparison.csv"
    if metrics_path.exists():
        artifacts["metrics_df"] = pd.read_csv(metrics_path)

    preds_path = OUTPUT_DIR / "predictions_test.csv"
    if preds_path.exists():
        artifacts["predictions_df"] = pd.read_csv(preds_path)

    hist_path = OUTPUT_DIR / "training_histories.json"
    if hist_path.exists():
        artifacts["histories"] = json.loads(hist_path.read_text(encoding="utf-8"))

    return artifacts


@st.cache_data(show_spinner=False)
def load_base_dataset() -> pd.DataFrame:
    """Load default dataset once for replay and stream initialization."""
    sample_csv = DATA_DIR / "sample_sensor_data.csv"
    if sample_csv.exists():
        return load_sensor_csv(sample_csv)
    return generate_synthetic_irrigation_dataset(n_hours=720)


def predict_horizon_from_window(
    df_window: pd.DataFrame,
    model_name: str,
    artifacts: dict[str, object],
    lookback: int = DEFAULT_LOOKBACK,
) -> tuple[np.ndarray, float]:
    """Run Keras inference on latest `lookback` rows; returns (predictions, latency_ms)."""
    models: dict[str, tf.keras.Model] = artifacts.get("models", {})  # type: ignore[assignment]
    feat_scaler = artifacts.get("feature_scaler")
    tgt_scaler = artifacts.get("target_scaler")
    metadata = artifacts.get("metadata") or {}
    feature_cols = metadata.get(
        "feature_columns",
        [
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
        ],
    )

    t0 = time.perf_counter()
    df_feat = engineer_features(df_window)
    if len(df_feat) < lookback:
        pad_count = lookback - len(df_feat)
        pad_df = pd.concat([df_feat.iloc[[0]]] * pad_count, ignore_index=True)
        df_feat = pd.concat([pad_df, df_feat], ignore_index=True)

    recent = df_feat.tail(lookback)
    if model_name in models and feat_scaler is not None and tgt_scaler is not None:
        X_raw = recent[feature_cols].to_numpy(dtype=np.float64)
        X_scaled = feat_scaler.transform(X_raw).reshape(1, lookback, len(feature_cols))
        # Direct tensor call avoids predict() overhead during real-time streaming
        pred_scaled = models[model_name](X_scaled, training=False).numpy()
        pred_pct = tgt_scaler.inverse_transform(pred_scaled.reshape(-1, 1)).ravel()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return np.clip(pred_pct, 0.0, 100.0), latency_ms

    curr = float(recent["soil_moisture"].iloc[-1])
    latency_ms = (time.perf_counter() - t0) * 1000.0
    return np.array([max(5.0, curr - 0.55 * (i + 1)) for i in range(DEFAULT_HORIZON)]), latency_ms


def render_prediction_and_hardware_section(
    window_df: pd.DataFrame,
    selected_model: str,
    active_profile: CropSoilProfile,
    rain_fcst: float,
    artifacts: dict[str, object],
    lookback: int,
    actual_future_df: pd.DataFrame | None = None,
    esp32_log_df: pd.DataFrame | None = None,
    is_realtime: bool = False,
    step_delta_seconds: int = 3600,
    stream: RealTimeSensorStream | None = None,
) -> None:
    """Shared renderer for KPI cards, trajectory plot, scheduler, and ESP32 mirror."""
    latest_row = window_df.iloc[-1]
    curr_moisture = float(latest_row["soil_moisture"])
    curr_temp = float(latest_row["temperature"])
    curr_hum = float(latest_row["humidity"])
    curr_rain = float(latest_row.get("rainfall", 0.0))
    curr_ts = pd.to_datetime(latest_row["timestamp"]).to_pydatetime()

    pred_traj, latency_ms = predict_horizon_from_window(
        window_df, selected_model, artifacts, lookback=lookback
    )
    decision = compute_irrigation_decision(
        current_moisture_pct=curr_moisture,
        predicted_trajectory_pct=pred_traj,
        profile=active_profile,
        current_temp_c=curr_temp,
        current_humidity_pct=curr_hum,
        rainfall_forecast_mm=rain_fcst,
        current_time=curr_ts,
    )

    if stream is not None:
        stream.record_decision(decision.to_dict(), latency_ms=latency_ms)

    raw_adc_override = (
        [int(latest_row["soil_raw_adc"])]
        if "soil_raw_adc" in window_df.columns and pd.notna(latest_row["soil_raw_adc"])
        else None
    )
    hw_mirror = simulate_esp32_hardware_mirror(
        soil_moisture_pct=curr_moisture,
        temperature_c=curr_temp,
        humidity_pct=curr_hum,
        calibration=ESP32Calibration(),
        raw_adc_samples=raw_adc_override,
    )

    if is_realtime and stream is not None:
        mode_tag = (
            "LIVE USB SERIAL" if stream.is_serial_connected else "LIVE REAL-TIME STREAM (SIMULATED ESP32)"
        )
        st.markdown(
            f'<span class="status-pill pill-live">{mode_tag}</span> '
            f'&nbsp; <strong>Tick:</strong> #{stream.tick_count} '
            f'&nbsp;|&nbsp; <strong>Inference:</strong> {latency_ms:.1f} ms '
            f'&nbsp;|&nbsp; <strong>Updated:</strong> {curr_ts.strftime("%H:%M:%S")}',
            unsafe_allow_html=True,
        )

    # --- Top KPI Row ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Soil Moisture", f"{curr_moisture:.1f}%", f"t+1h pred: {pred_traj[0]:.1f}%")
    k2.metric("Temp / Humidity", f"{curr_temp:.1f}°C | {curr_hum:.0f}%", f"Rain: {curr_rain:.1f} mm")
    k3.metric("Software Decision", decision.pump_recommendation, decision.irrigation_status)
    dose_label = "Active Dose Now" if decision.pump_recommendation == "PUMP ON" else "Next Planned Dose"
    k4.metric(dose_label, f"{decision.recommended_water_liters:.2f} L", f"{decision.recommended_duration_sec}s run")

    # --- Main Two-Column Section: Software AI Schedule vs Hardware Demonstrator Mirror ---
    left_col, right_col = st.columns([1.8, 1.2])

    with left_col:
        st.subheader("Soil Moisture Trajectory & Multi-Step ML Forecast")
        hist_slice = window_df.tail(48)
        hist_ts = pd.to_datetime(hist_slice["timestamp"])
        future_ts = [curr_ts + timedelta(seconds=step_delta_seconds * (i + 1)) for i in range(len(pred_traj))]

        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=hist_ts,
                y=hist_slice["soil_moisture"],
                name="Observed Soil Moisture (%)",
                mode="lines+markers",
                line=dict(color="#111827" if not is_realtime else "#38bdf8", width=2.5),
                marker=dict(size=4),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=[curr_ts] + future_ts,
                y=[curr_moisture] + list(pred_traj),
                name=f"{selected_model.replace('_', ' ')} Forecast",
                mode="lines+markers",
                line=dict(color="#2563eb", width=3, dash="dash"),
                marker=dict(size=7, symbol="diamond"),
            )
        )
        if actual_future_df is not None and not actual_future_df.empty:
            fig.add_trace(
                go.Scatter(
                    x=pd.to_datetime(actual_future_df["timestamp"]),
                    y=actual_future_df["soil_moisture"],
                    name="Actual Future Ground Truth",
                    mode="lines+markers",
                    line=dict(color="#10b981", width=2),
                )
            )

        fig.add_hline(
            y=active_profile.dry_threshold_pct,
            line_dash="dot",
            line_color="#dc2626",
            annotation_text=f"Dry Threshold ({active_profile.dry_threshold_pct:.0f}%)",
        )
        fig.add_hrect(
            y0=active_profile.optimal_min_pct,
            y1=active_profile.optimal_max_pct,
            fillcolor="rgba(16, 185, 129, 0.12)",
            line_width=0,
            annotation_text="Optimal Zone",
            annotation_position="top left",
        )
        fig.update_layout(
            height=380,
            margin=dict(l=20, r=20, t=25, b=20),
            yaxis_title="Soil Moisture (%)",
            xaxis_title="Time",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig, use_container_width=True)

        with st.container(border=True):
            st.markdown("#### Software Predictive Irrigation Schedule")
            pill_cls = "pill-on" if decision.pump_recommendation == "PUMP ON" else "pill-off"
            st.markdown(
                f'<span class="status-pill {pill_cls}">{decision.pump_recommendation}</span> '
                f'&nbsp; <strong>Status:</strong> {decision.irrigation_status} '
                f'&nbsp;|&nbsp; <strong>Profile:</strong> {decision.crop_profile}',
                unsafe_allow_html=True,
            )
            st.write(f"**Next Irrigation Time:** {decision.next_irrigation_time}")
            st.write(
                f"**Recommended Amount:** {decision.recommended_water_liters:.2f} L "
                f"(~{decision.recommended_duration_sec} sec @ {active_profile.pump_flow_lpm:.1f} L/min)"
            )
            st.caption(decision.reason)

    with right_col:
        with st.container(border=True):
            st.markdown(
                '<div class="section-tag">Physical Demonstrator (Separate)</div>',
                unsafe_allow_html=True,
            )
            st.markdown("### ESP32 Hardware Rig")
            st.caption(
                "Standalone physical rig: ESP32 + Capacitive Soil (GPIO34) + DHT22 (GPIO4) + "
                "0.96\" OLED (I2C 0x3C) + Relay (GPIO25) + 12V Pump (`sketch_oct11a.ino`)."
            )
            oled_html = "<br>".join(hw_mirror.to_oled_lines())
            st.markdown(f'<div class="oled-screen">{oled_html}</div>', unsafe_allow_html=True)
            st.write("")
            st.write(f"**Mapped 12-bit ADC:** `{hw_mirror.soil_raw_adc}` (DRY > 200, WET < 60)")
            st.write(f"**Local Hardware Relay:** `{'HIGH (ON)' if hw_mirror.hardware_pump_on else 'LOW (OFF)'}`")
            st.info(decision.hardware_demonstrator_note)

            if esp32_log_df is not None:
                st.markdown("**Imported ESP32 Serial Packets (Latest 5):**")
                st.dataframe(esp32_log_df.tail(5), use_container_width=True, hide_index=True)

    if is_realtime and stream is not None:
        log_df = stream.get_decision_log()
        if not log_df.empty:
            with st.expander("Live Real-Time Telemetry & Decision Log", expanded=True):
                st.dataframe(log_df.head(10), use_container_width=True, hide_index=True)


def main() -> None:
    artifacts = load_trained_artifacts()
    metadata = artifacts.get("metadata") or {}
    lookback = int(metadata.get("lookback", DEFAULT_LOOKBACK))
    horizon = int(metadata.get("horizon", DEFAULT_HORIZON))
    base_df = load_base_dataset()

    if "rt_stream" not in st.session_state:
        st.session_state.rt_stream = RealTimeSensorStream(seed_df=base_df)
    if "rt_running" not in st.session_state:
        st.session_state.rt_running = True

    stream: RealTimeSensorStream = st.session_state.rt_stream

    # --- Header ---
    col_title, col_badge = st.columns([4, 1.4])
    with col_title:
        st.markdown(
            '<div class="section-tag">ML Prediction & Precision Scheduling Platform</div>',
            unsafe_allow_html=True,
        )
        st.title("IoT-Based Precision Smart Irrigation")
        st.caption(
            "Real-Time Deep Learning Soil Moisture Forecasting (Temporal Transformer, SA-BiLSTM, "
            "Standard Transformer, Stacked LSTM) • Decoupled from Standalone ESP32 Hardware Rig"
        )
    with col_badge:
        c_status = "GCC C Engine Active" if is_c_engine_available() else "Pure Python Mode"
        models_loaded = len(artifacts.get("models", {}))  # type: ignore[arg-type]
        st.info(f"**Models Loaded:** {models_loaded}/4\n\n**Compute:** {c_status}")

    # --- Sidebar Controls ---
    with st.sidebar:
        st.header("Configuration")

        data_mode = st.radio(
            "Input Data Source",
            [
                "Real-Time Live Stream",
                "Client ESP32 Server Feed (server.py)",
                "Dataset / Simulation Replay",
                "Interactive Live Sensor Override",
                "Upload Sensor CSV",
                "Import ESP32 Hardware Log",
            ],
        )

        selected_model = st.selectbox(
            "Forecasting Model",
            MODEL_NAMES,
            index=MODEL_NAMES.index(metadata.get("best_model_by_rmse", "Temporal_Transformer"))
            if metadata.get("best_model_by_rmse") in MODEL_NAMES
            else 3,
            format_func=lambda k: MODEL_DISPLAY_NAMES.get(k, k),
        )

        refresh_sec = 1.5
        if data_mode == "Real-Time Live Stream":
            st.divider()
            st.subheader("Real-Time Stream Controls")
            c_btn1, c_btn2 = st.columns(2)
            if c_btn1.button(
                "Pause" if st.session_state.rt_running else "Start Live",
                use_container_width=True,
            ):
                st.session_state.rt_running = not st.session_state.rt_running
            if c_btn2.button("Reset", use_container_width=True):
                stream.detach_serial()
                st.session_state.rt_stream = RealTimeSensorStream(seed_df=base_df)
                stream = st.session_state.rt_stream

            refresh_sec = st.select_slider(
                "Sample Interval (sec)",
                options=[1.0, 1.5, 2.0, 3.0, 5.0],
                value=1.5,
            )

            p_btn1, p_btn2 = st.columns(2)
            if p_btn1.button("+ Rain (8mm)", use_container_width=True):
                stream.inject_rainfall(8.0)
            if p_btn2.button("+ Pump (12mm)", use_container_width=True):
                stream.inject_irrigation(12.0)

            ports = list_serial_ports()
            if ports:
                chosen_port = st.selectbox("ESP32 USB Port", ports)
                if not stream.is_serial_connected:
                    if st.button("Connect ESP32 Serial", use_container_width=True):
                        ok, msg = stream.attach_serial(chosen_port)
                        if ok:
                            st.success(msg)
                        else:
                            st.error(msg)
                else:
                    if st.button("Disconnect USB", use_container_width=True):
                        stream.detach_serial()
            else:
                st.caption("No ESP32 USB serial detected; streaming real-time physics simulator.")

        st.divider()
        st.subheader("Crop & Soil Thresholds")
        profile_name = st.selectbox("Crop / Soil Preset", list(CROP_PROFILES.keys()))
        base_profile = CROP_PROFILES[profile_name]

        dry_thr = st.slider("Dry Threshold (%)", 10.0, 55.0, float(base_profile.dry_threshold_pct), 1.0)
        opt_min = st.slider("Optimal Min (%)", 15.0, 65.0, float(base_profile.optimal_min_pct), 1.0)
        opt_max = st.slider("Optimal Max (%)", 25.0, 85.0, float(base_profile.optimal_max_pct), 1.0)
        field_cap = st.slider("Field Capacity (%)", 40.0, 95.0, float(base_profile.field_capacity_pct), 1.0)
        rain_fcst = st.slider("Expected Rainfall (mm / next 6h)", 0.0, 25.0, 0.0, 0.5)

        active_profile = CropSoilProfile(
            name=base_profile.name,
            soil_type=base_profile.soil_type,
            wilting_point_pct=min(base_profile.wilting_point_pct, dry_thr - 2.0),
            dry_threshold_pct=dry_thr,
            optimal_min_pct=opt_min,
            optimal_max_pct=max(opt_max, opt_min + 5.0),
            field_capacity_pct=max(field_cap, opt_max + 2.0),
            root_zone_volume_liters=base_profile.root_zone_volume_liters,
            pump_flow_lpm=base_profile.pump_flow_lpm,
            max_pump_run_sec=base_profile.max_pump_run_sec,
            cooldown_sec=base_profile.cooldown_sec,
        )

    # --- Active Execution Mode ---
    if data_mode == "Real-Time Live Stream":
        run_every_val = refresh_sec if st.session_state.rt_running else None

        @st.fragment(run_every=run_every_val)
        def _realtime_fragment() -> None:
            if st.session_state.rt_running or stream.tick_count == 0:
                stream.step()
            live_df = stream.get_dataframe()
            render_prediction_and_hardware_section(
                window_df=live_df,
                selected_model=selected_model,
                active_profile=active_profile,
                rain_fcst=rain_fcst,
                artifacts=artifacts,
                lookback=lookback,
                is_realtime=True,
                step_delta_seconds=max(1, int(round(refresh_sec * 10))),
                stream=stream,
            )

        _realtime_fragment()

    elif data_mode == "Client ESP32 Server Feed (server.py)":
        @st.fragment(run_every=1.5)
        def _server_feed_fragment() -> None:
            if LIVE_STATE_PATH.exists():
                state_data = json.loads(LIVE_STATE_PATH.read_text(encoding="utf-8"))
                latest = state_data.get("latest") or {}
                hist_rows = state_data.get("history") or []
                if hist_rows:
                    feed_df = pd.DataFrame(hist_rows)
                    feed_df["timestamp"] = pd.to_datetime(feed_df["timestamp"])
                    st.markdown(
                        f'<span class="status-pill pill-live">CLIENT ESP32 LIVE FEED ({latest.get("source", "server.py").upper()})</span> '
                        f'&nbsp; <strong>Packets:</strong> #{latest.get("packets_received", 0)} '
                        f'&nbsp;|&nbsp; <strong>Inference:</strong> {latest.get("inference_ms", 0)} ms '
                        f'&nbsp;|&nbsp; <strong>Last Packet:</strong> {latest.get("timestamp", "")}',
                        unsafe_allow_html=True,
                    )
                    render_prediction_and_hardware_section(
                        window_df=feed_df,
                        selected_model=selected_model,
                        active_profile=active_profile,
                        rain_fcst=rain_fcst,
                        artifacts=artifacts,
                        lookback=lookback,
                        is_realtime=False,
                        step_delta_seconds=3600,
                    )
                    return
            st.info(
                "Waiting for incoming client ESP32 packets on `server.py` (port 5000) or `serial_bridge.py`.\n\n"
                "Start the inference server with:\n```bash\npython server.py\n```\n"
                "Or send a test ESP32 HTTP packet:\n"
                "```bash\ncurl -X POST http://localhost:5000/predict -H 'Content-Type: application/json' "
                "-d '{\"soil\": 215, \"temp\": 29.1, \"hum\": 58.0, \"is_raw_adc\": true}'\n```"
            )

        _server_feed_fragment()

    else:
        active_df = base_df.copy()
        esp32_df: pd.DataFrame | None = None
        actual_future: pd.DataFrame | None = None

        if data_mode == "Upload Sensor CSV":
            uploaded = st.sidebar.file_uploader(
                "Upload CSV (timestamp, soil_moisture, temperature, humidity)", type=["csv"]
            )
            if uploaded is not None:
                active_df = load_sensor_csv(uploaded)
                st.sidebar.success(f"Loaded {len(active_df)} rows from CSV.")
        elif data_mode == "Import ESP32 Hardware Log":
            esp_upload = st.sidebar.file_uploader(
                "Upload ESP32 Serial Log (.txt/.log/.csv)", type=["txt", "log", "csv"]
            )
            if esp_upload is not None:
                raw_text = esp_upload.getvalue().decode("utf-8", errors="ignore")
                esp32_df = parse_esp32_serial_lines(raw_text.splitlines())
            else:
                sample_log = DATA_DIR / "sample_esp32_log.txt"
                if sample_log.exists():
                    esp32_df = load_esp32_log_file(sample_log)
            if esp32_df is not None:
                st.sidebar.success(f"Parsed {len(esp32_df)} ESP32 packets.")
                tail_context = base_df.iloc[-(lookback + 10) :].copy()
                latest_hw = esp32_df.iloc[-1]
                tail_context.iloc[-1, tail_context.columns.get_loc("soil_moisture")] = latest_hw["soil_moisture"]
                tail_context.iloc[-1, tail_context.columns.get_loc("temperature")] = latest_hw["temperature"]
                tail_context.iloc[-1, tail_context.columns.get_loc("humidity")] = latest_hw["humidity"]
                active_df = tail_context.reset_index(drop=True)
        elif data_mode == "Interactive Live Sensor Override":
            with st.sidebar:
                st.subheader("Simulated Live Reading")
                sim_soil = st.slider("Current Soil Moisture (%)", 5.0, 90.0, 34.0, 0.5)
                sim_temp = st.slider("Temperature (°C)", 10.0, 45.0, 31.5, 0.5)
                sim_hum = st.slider("Humidity (%)", 15.0, 98.0, 48.0, 1.0)
            active_df = base_df.tail(lookback + 24).copy().reset_index(drop=True)
            active_df.iloc[-1, active_df.columns.get_loc("soil_moisture")] = sim_soil
            active_df.iloc[-1, active_df.columns.get_loc("temperature")] = sim_temp
            active_df.iloc[-1, active_df.columns.get_loc("humidity")] = sim_hum
            active_df.iloc[-1, active_df.columns.get_loc("rainfall")] = 0.0

        if data_mode == "Dataset / Simulation Replay" and len(active_df) > lookback + 10:
            max_idx = len(active_df) - 1
            default_idx = max(lookback, max_idx - horizon)
            cursor_idx = st.slider(
                "Timeline Cursor (inspect any historical/test timestamp)",
                min_value=lookback,
                max_value=max_idx,
                value=default_idx,
            )
            window_df = active_df.iloc[: cursor_idx + 1].copy()
            actual_future = active_df.iloc[cursor_idx + 1 : cursor_idx + 1 + horizon]
        else:
            window_df = active_df.copy()

        render_prediction_and_hardware_section(
            window_df=window_df,
            selected_model=selected_model,
            active_profile=active_profile,
            rain_fcst=rain_fcst,
            artifacts=artifacts,
            lookback=lookback,
            actual_future_df=actual_future,
            esp32_log_df=esp32_df,
            is_realtime=False,
        )

    st.divider()

    # --- Evaluation & Benchmark Section ---
    st.subheader("Model Benchmark & Evaluation (Held-Out Test Set)")
    metrics_df = artifacts.get("metrics_df")
    preds_df = artifacts.get("predictions_df")
    histories = artifacts.get("histories")

    if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
        tab_table, tab_preds, tab_bars, tab_loss = st.tabs(
            [
                "Metrics Comparison Table",
                "Test Set Actual vs Predicted",
                "RMSE & MAE Comparison",
                "Training vs Validation Loss",
            ]
        )

        with tab_table:
            st.dataframe(metrics_df, use_container_width=True, hide_index=True)
            best_row = metrics_df.iloc[0]
            st.success(
                f"Lowest Test RMSE: **{best_row['Display_Name']}** "
                f"(RMSE = {best_row['RMSE (%)']:.4f}%, MAE = {best_row['MAE (%)']:.4f}%, "
                f"R² = {best_row['R2']:.4f})"
            )

        with tab_preds:
            if isinstance(preds_df, pd.DataFrame) and not preds_df.empty:
                n_pts = st.slider("Test samples to display", 50, min(500, len(preds_df)), min(200, len(preds_df)))
                sub = preds_df.head(n_pts)
                fig_cmp = go.Figure()
                fig_cmp.add_trace(
                    go.Scatter(x=sub["timestamp"], y=sub["actual_t1"], name="Actual (t+1h)", line=dict(color="#111827", width=2.5))
                )
                color_map = {
                    "LSTM": "#9ca3af",
                    "Standard_Transformer": "#f59e0b",
                    "SA_BiLSTM": "#10b981",
                    "Temporal_Transformer": "#2563eb",
                }
                for m_name in MODEL_NAMES:
                    col_name = f"pred_{m_name}_t1"
                    if col_name in sub.columns:
                        fig_cmp.add_trace(
                            go.Scatter(
                                x=sub["timestamp"],
                                y=sub[col_name],
                                name=m_name.replace("_", " "),
                                line=dict(color=color_map.get(m_name, "#6366f1"), width=1.8),
                            )
                        )
                fig_cmp.update_layout(height=360, yaxis_title="Soil Moisture (%)", xaxis_title="Timestamp")
                st.plotly_chart(fig_cmp, use_container_width=True)

        with tab_bars:
            fig_bar = go.Figure(
                data=[
                    go.Bar(name="RMSE (%)", x=metrics_df["Model"], y=metrics_df["RMSE (%)"], marker_color="#2563eb"),
                    go.Bar(name="MAE (%)", x=metrics_df["Model"], y=metrics_df["MAE (%)"], marker_color="#10b981"),
                ]
            )
            fig_bar.update_layout(barmode="group", height=340, yaxis_title="Error (% Soil Moisture)")
            st.plotly_chart(fig_bar, use_container_width=True)

        with tab_loss:
            if isinstance(histories, dict):
                chosen = st.selectbox("Select Model Loss History", MODEL_NAMES, index=3)
                h = histories.get(chosen, {})
                if h:
                    fig_loss = go.Figure()
                    epochs_x = list(range(1, len(h["loss"]) + 1))
                    fig_loss.add_trace(go.Scatter(x=epochs_x, y=h["loss"], name="Train MSE"))
                    fig_loss.add_trace(go.Scatter(x=epochs_x, y=h["val_loss"], name="Val MSE", line=dict(dash="dash")))
                    fig_loss.update_layout(height=320, xaxis_title="Epoch", yaxis_title="MSE Loss (Scaled)")
                    st.plotly_chart(fig_loss, use_container_width=True)
    else:
        st.warning("No trained benchmark metrics found yet. Run `python -m src.train_evaluate` to train all 4 models.")


if __name__ == "__main__":
    main()

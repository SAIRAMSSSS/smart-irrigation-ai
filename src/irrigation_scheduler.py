"""Predictive irrigation decision and scheduling engine.

Combines live/simulated sensor readings with Deep Learning future soil moisture
trajectories and configurable crop/soil hydraulic thresholds to produce:
    - Irrigation Status (CRITICAL_DRY / DRY / OPTIMAL / WET)
    - Pump Control Recommendation (PUMP ON / PUMP OFF)
    - Next Irrigation Time & Recommended Water Volume (L) / Pump Duration (s)
    - Explicit separation note for the standalone ESP32 hardware demonstrator
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from typing import Sequence

import numpy as np

from src.c_bridge import evaluate_pump_hysteresis
from src.config import CropSoilProfile


@dataclass(frozen=True)
class IrrigationDecision:
    """Structured scheduling output from the predictive irrigation engine."""

    timestamp: str
    crop_profile: str
    current_moisture_pct: float
    predicted_next_pct: float
    predicted_min_pct: float
    predicted_max_pct: float
    irrigation_status: str
    pump_recommendation: str
    hours_until_next_irrigation: float
    next_irrigation_time: str
    recommended_water_liters: float
    recommended_duration_sec: int
    rain_delay_active: bool
    reason: str
    hardware_demonstrator_note: str

    def to_dict(self) -> dict[str, str | float | int | bool]:
        """Return decision as a JSON-serializable dictionary."""
        return asdict(self)


def _estimate_hours_to_threshold(
    current_moisture: float,
    trajectory: np.ndarray,
    dry_threshold: float,
    step_hours: float,
) -> float:
    """Estimate hours until soil moisture reaches dry_threshold using forecast trajectory."""
    if current_moisture <= dry_threshold:
        return 0.0

    prev_val = current_moisture
    for idx, val in enumerate(trajectory):
        if val <= dry_threshold:
            denom = prev_val - float(val)
            frac = (prev_val - dry_threshold) / denom if denom > 1e-6 else 0.0
            frac = float(np.clip(frac, 0.0, 1.0))
            return round((idx + frac) * step_hours, 2)
        prev_val = float(val)

    # Extrapolate linearly from forecast horizon slope, with safe floor drying rate
    horizon_hours = max(step_hours, len(trajectory) * step_hours)
    slope_drop_per_hr = (current_moisture - float(trajectory[-1])) / horizon_hours
    effective_drop_per_hr = max(slope_drop_per_hr, 0.35)
    remaining_buffer = current_moisture - dry_threshold
    return round(min(72.0, remaining_buffer / effective_drop_per_hr), 2)


def compute_irrigation_decision(
    current_moisture_pct: float,
    predicted_trajectory_pct: Sequence[float],
    profile: CropSoilProfile,
    current_temp_c: float = 27.0,
    current_humidity_pct: float = 60.0,
    rainfall_forecast_mm: float = 0.0,
    current_time: datetime | None = None,
    step_hours: float = 1.0,
    current_pump_on: bool = False,
    elapsed_since_switch_sec: float = 60.0,
) -> IrrigationDecision:
    """Generate predictive irrigation status, pump recommendation, and water schedule."""
    traj = np.asarray(predicted_trajectory_pct, dtype=np.float64).ravel()
    if traj.size == 0:
        raise ValueError("predicted_trajectory_pct must contain at least one forecast step")

    now = (current_time or datetime.now()).replace(microsecond=0)
    pred_next = float(traj[0])
    pred_min = float(np.min(traj))
    pred_max = float(np.max(traj))

    # 1. Classify current moisture status
    if current_moisture_pct <= profile.wilting_point_pct:
        status = "CRITICAL_DRY"
    elif current_moisture_pct <= profile.dry_threshold_pct:
        status = "DRY"
    elif current_moisture_pct >= profile.field_capacity_pct:
        status = "WET"
    else:
        status = "OPTIMAL"

    # 2. Check rainfall deferral guard
    rain_delay_active = (
        rainfall_forecast_mm >= 3.0 and current_moisture_pct > profile.wilting_point_pct
    )

    # 3. Hysteresis pump control combining current + predicted future trajectory
    if rain_delay_active:
        pump_on = False
    else:
        pump_on = evaluate_pump_hysteresis(
            current_moisture=float(current_moisture_pct),
            predicted_min_moisture=pred_min,
            dry_threshold=profile.dry_threshold_pct,
            wet_threshold=profile.optimal_max_pct,
            current_pump_on=current_pump_on,
            elapsed_since_switch_sec=elapsed_since_switch_sec,
            cooldown_sec=float(profile.cooldown_sec),
        )

    pump_recommendation = "PUMP ON" if pump_on else "PUMP OFF"

    # 4. Estimate time to next irrigation
    if pump_on:
        hours_until = 0.0
        next_time_str = f"Immediate ({now.strftime('%Y-%m-%d %H:%M')})"
    else:
        hours_until = _estimate_hours_to_threshold(
            current_moisture=float(current_moisture_pct),
            trajectory=traj,
            dry_threshold=profile.dry_threshold_pct,
            step_hours=step_hours,
        )
        if rain_delay_active:
            hours_until = max(hours_until, 4.0)
        next_dt = now + timedelta(hours=hours_until)
        next_time_str = f"{next_dt.strftime('%Y-%m-%d %H:%M')} (in {hours_until:.1f}h)"

    # 5. Water volume and pump run duration calculation
    target_pct = 0.5 * (profile.optimal_min_pct + profile.optimal_max_pct)
    reference_pct = min(float(current_moisture_pct), pred_min) if pump_on else profile.dry_threshold_pct
    deficit_fraction = max(0.0, (target_pct - reference_pct) / 100.0)
    water_liters = round(deficit_fraction * profile.root_zone_volume_liters, 2)

    raw_duration_sec = int(round((water_liters / max(profile.pump_flow_lpm, 0.05)) * 60.0))
    duration_sec = min(profile.max_pump_run_sec, max(0, raw_duration_sec))

    if not pump_on and status == "WET":
        water_liters = 0.0
        duration_sec = 0

    # 6. Clear diagnostic explanation
    if rain_delay_active:
        reason = (
            f"Rain-skip active ({rainfall_forecast_mm:.1f} mm expected). "
            f"Current moisture {current_moisture_pct:.1f}% > wilting point {profile.wilting_point_pct:.1f}%."
        )
    elif pump_on and current_moisture_pct > profile.dry_threshold_pct:
        reason = (
            f"Predictive trigger: current moisture is {current_moisture_pct:.1f}%, "
            f"but ML forecast dips to {pred_min:.1f}% (<= dry threshold {profile.dry_threshold_pct:.1f}%). "
            f"Temp={current_temp_c:.1f}C, Hum={current_humidity_pct:.1f}%."
        )
    elif pump_on:
        reason = (
            f"Moisture deficit: current {current_moisture_pct:.1f}% <= dry threshold "
            f"{profile.dry_threshold_pct:.1f}% (forecast min {pred_min:.1f}%)."
        )
    elif status == "WET":
        reason = (
            f"Soil saturated ({current_moisture_pct:.1f}% >= field capacity "
            f"{profile.field_capacity_pct:.1f}%). Drainage protection active."
        )
    else:
        reason = (
            f"Soil within optimal band ({profile.optimal_min_pct:.1f}%–{profile.optimal_max_pct:.1f}%). "
            f"Forecast trajectory stays above {profile.dry_threshold_pct:.1f}% (min {pred_min:.1f}%)."
        )

    hw_note = (
        "Standalone ESP32 Rig (sketch_oct11a.ino) runs local ADC hysteresis independently "
        "(GPIO34 soil, GPIO25 relay, 8s max pump safety). Software ML forecast acts as the "
        "precision supervisory scheduler."
    )

    return IrrigationDecision(
        timestamp=now.strftime("%Y-%m-%d %H:%M:%S"),
        crop_profile=profile.name,
        current_moisture_pct=round(float(current_moisture_pct), 2),
        predicted_next_pct=round(pred_next, 2),
        predicted_min_pct=round(pred_min, 2),
        predicted_max_pct=round(pred_max, 2),
        irrigation_status=status,
        pump_recommendation=pump_recommendation,
        hours_until_next_irrigation=hours_until,
        next_irrigation_time=next_time_str,
        recommended_water_liters=water_liters,
        recommended_duration_sec=duration_sec,
        rain_delay_active=rain_delay_active,
        reason=reason,
        hardware_demonstrator_note=hw_note,
    )

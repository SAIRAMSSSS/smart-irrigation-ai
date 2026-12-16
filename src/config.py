"""Central configuration, reproducibility seeds, paths, and crop/soil threshold profiles."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
MODELS_DIR = OUTPUT_DIR / "models"
PLOTS_DIR = OUTPUT_DIR / "plots"
C_ENGINE_DIR = PROJECT_ROOT / "c_engine"

SEED = 42

DEFAULT_LOOKBACK = 24
DEFAULT_HORIZON = 6
DEFAULT_TRAIN_RATIO = 0.70
DEFAULT_VAL_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15

BASE_SENSOR_COLUMNS = [
    "soil_moisture",
    "temperature",
    "humidity",
    "rainfall",
    "solar_radiation",
]

ENGINEERED_COLUMNS = [
    "vpd",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
]

ALL_FEATURE_COLUMNS = BASE_SENSOR_COLUMNS + ENGINEERED_COLUMNS
TARGET_COLUMN = "soil_moisture"

MODEL_NAMES = [
    "LSTM",
    "Standard_Transformer",
    "SA_BiLSTM",
    "Temporal_Transformer",
]

MODEL_DISPLAY_NAMES = {
    "LSTM": "Baseline 1: Stacked LSTM",
    "Standard_Transformer": "Baseline 2: Standard Transformer",
    "SA_BiLSTM": "Proposed 2: SA-BiLSTM",
    "Temporal_Transformer": "Proposed 1: Temporal Transformer",
}


@dataclass(frozen=True)
class CropSoilProfile:
    """Configurable crop and soil hydraulic thresholds for irrigation scheduling."""

    name: str
    soil_type: str
    wilting_point_pct: float
    dry_threshold_pct: float
    optimal_min_pct: float
    optimal_max_pct: float
    field_capacity_pct: float
    root_zone_volume_liters: float
    pump_flow_lpm: float
    max_pump_run_sec: int = 8
    cooldown_sec: int = 4

    def to_dict(self) -> dict[str, str | float | int]:
        """Serialize profile to dictionary."""
        return {
            "name": self.name,
            "soil_type": self.soil_type,
            "wilting_point_pct": self.wilting_point_pct,
            "dry_threshold_pct": self.dry_threshold_pct,
            "optimal_min_pct": self.optimal_min_pct,
            "optimal_max_pct": self.optimal_max_pct,
            "field_capacity_pct": self.field_capacity_pct,
            "root_zone_volume_liters": self.root_zone_volume_liters,
            "pump_flow_lpm": self.pump_flow_lpm,
            "max_pump_run_sec": self.max_pump_run_sec,
            "cooldown_sec": self.cooldown_sec,
        }


CROP_PROFILES: dict[str, CropSoilProfile] = {
    "Tomato (Loam)": CropSoilProfile(
        name="Tomato (Loam)",
        soil_type="Loam",
        wilting_point_pct=18.0,
        dry_threshold_pct=32.0,
        optimal_min_pct=38.0,
        optimal_max_pct=58.0,
        field_capacity_pct=65.0,
        root_zone_volume_liters=35.0,
        pump_flow_lpm=2.0,
        max_pump_run_sec=300,
        cooldown_sec=30,
    ),
    "Wheat (Clay-Loam)": CropSoilProfile(
        name="Wheat (Clay-Loam)",
        soil_type="Clay-Loam",
        wilting_point_pct=20.0,
        dry_threshold_pct=30.0,
        optimal_min_pct=35.0,
        optimal_max_pct=55.0,
        field_capacity_pct=62.0,
        root_zone_volume_liters=40.0,
        pump_flow_lpm=2.0,
        max_pump_run_sec=300,
        cooldown_sec=30,
    ),
    "Leafy Greens (Sandy Loam)": CropSoilProfile(
        name="Leafy Greens (Sandy Loam)",
        soil_type="Sandy Loam",
        wilting_point_pct=14.0,
        dry_threshold_pct=35.0,
        optimal_min_pct=42.0,
        optimal_max_pct=60.0,
        field_capacity_pct=66.0,
        root_zone_volume_liters=25.0,
        pump_flow_lpm=1.8,
        max_pump_run_sec=240,
        cooldown_sec=20,
    ),
    "ESP32 Bench Demo (Towel Rig)": CropSoilProfile(
        name="ESP32 Bench Demo (Towel Rig)",
        soil_type="Bench Demo Substrate",
        wilting_point_pct=15.0,
        dry_threshold_pct=35.0,
        optimal_min_pct=45.0,
        optimal_max_pct=75.0,
        field_capacity_pct=85.0,
        root_zone_volume_liters=0.5,
        pump_flow_lpm=1.2,
        max_pump_run_sec=8,   # Matches MAX_PUMP_RUN_MS = 8000 in sketch_oct11a.ino
        cooldown_sec=4,       # Matches SWITCH_COOLDOWN = 4000 in sketch_oct11a.ino
    ),
}


@dataclass(frozen=True)
class ESP32Calibration:
    """Calibration mapping for the standalone ESP32 capacitive soil sensor (sketch_oct11a.ino)."""

    wet_adc: int = 50               # Damp towel / water edge (~0-60 in sketch_oct11a.ino)
    dry_adc: int = 900              # Dry air/desk upper range (~200-900 in sketch_oct11a.ino)
    sketch_dry_threshold_adc: int = 200
    sketch_wet_threshold_adc: int = 60
    max_pump_run_ms: int = 8000
    switch_cooldown_ms: int = 4000

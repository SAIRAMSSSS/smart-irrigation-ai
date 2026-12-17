"""Zero-Wi-Fi USB Serial fallback bridge between ESP32 and laptop ML models.

Reads incoming ESP32 sensor lines over USB Serial (JSON or `Soil: ... | Temp: ... | Hum: ...`),
runs the Temporal Transformer / SA-BiLSTM model via InferenceService, and writes `ON` or `OFF`
back to the ESP32 over Serial to switch the relay.

Usage:
    python serial_bridge.py --port /dev/ttyUSB0 --baud 115200
    python serial_bridge.py --simulate   # Test locally without hardware plugged in
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference_service import InferenceService  # noqa: E402
from src.realtime_engine import list_serial_ports  # noqa: E402

_TEXT_LINE_RE = re.compile(
    r"Soil:\s*(?P<soil>-?\d+(?:\.\d+)?)\s*\|\s*"
    r"Temp:\s*(?P<temp>-?\d+(?:\.\d+)?)\s*\|\s*"
    r"Hum:\s*(?P<hum>-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_bridge_line(raw_line: str) -> dict[str, Any] | None:
    """Parse either JSON (`{"soil":..,"temp":..,"hum":..}`) or sketch text format."""
    line = raw_line.strip()
    if not line:
        return None

    if line.startswith("{"):
        try:
            data = json.loads(line)
            if {"soil", "temp", "hum"}.issubset(data.keys()):
                return {
                    "soil": float(data["soil"]),
                    "temp": float(data["temp"]),
                    "hum": float(data["hum"]),
                    "rainfall": float(data.get("rainfall", 0.0)),
                    "is_raw_adc": data.get("is_raw_adc"),
                }
        except (json.JSONDecodeError, TypeError, ValueError):
            return None

    match = _TEXT_LINE_RE.search(line)
    if match:
        return {
            "soil": float(match.group("soil")),
            "temp": float(match.group("temp")),
            "hum": float(match.group("hum")),
            "rainfall": 0.0,
            "is_raw_adc": None,
        }
    return None


def process_serial_line(
    raw_line: str,
    service: InferenceService,
    model_name: str | None = None,
    crop_profile: str | None = None,
) -> tuple[str, dict[str, Any]] | None:
    """Process one incoming serial line and return `(command_str, decision_dict)`."""
    parsed = parse_bridge_line(raw_line)
    if parsed is None:
        return None

    res = service.process_reading(
        soil=parsed["soil"],
        temp=parsed["temp"],
        hum=parsed["hum"],
        rainfall=parsed["rainfall"],
        is_raw_adc=parsed["is_raw_adc"],
        model_name=model_name,
        crop_profile=crop_profile,
        source="esp32_serial",
    )
    cmd = "ON" if res["pump"] else "OFF"
    return cmd, res


def run_serial_loop(
    port: str | None,
    baudrate: int = 115200,
    model_name: str = "Temporal_Transformer",
    crop_profile: str = "Tomato (Loam)",
    json_reply: bool = False,
    simulate: bool = False,
) -> None:
    """Continuously read ESP32 serial telemetry and reply with ON/OFF commands."""
    service = InferenceService(default_model=model_name, default_crop_profile=crop_profile)

    if simulate:
        print("Running serial bridge in local --simulate mode (Ctrl+C to stop)...")
        sample_packets = [
            '{"soil": 180, "temp": 27.5, "hum": 62.0, "is_raw_adc": true}',
            '{"soil": 420, "temp": 29.8, "hum": 54.0, "is_raw_adc": true}',
            '{"soil": 680, "temp": 32.1, "hum": 45.0, "is_raw_adc": true}',
            '{"soil": 95,  "temp": 26.9, "hum": 68.0, "is_raw_adc": true}',
        ]
        for pkt in sample_packets:
            out = process_serial_line(pkt, service, model_name=model_name, crop_profile=crop_profile)
            if out:
                cmd, res = out
                print(f"IN : {pkt}")
                print(f"OUT: {cmd} | pred={res['predicted_soil']}% | status={res['status']} | {res['inference_ms']}ms")
            time.sleep(1.0)
        return

    import serial  # type: ignore[import-not-found]

    target_port = port
    if not target_port:
        ports = list_serial_ports()
        if not ports:
            raise SystemExit("No serial ports found. Plug in ESP32 via USB or pass --simulate.")
        target_port = ports[0]

    print(f"USB Serial Bridge connected to {target_port} @ {baudrate} baud (model={model_name})")
    with serial.Serial(port=target_port, baudrate=baudrate, timeout=2.0) as ser:
        while True:
            raw = ser.readline().decode("utf-8", errors="ignore").strip()
            if not raw:
                continue
            out = process_serial_line(raw, service, model_name=model_name, crop_profile=crop_profile)
            if out is None:
                continue
            cmd, res = out
            reply = (json.dumps({"pump": res["pump"], "status": res["status"]}) if json_reply else cmd) + "\n"
            ser.write(reply.encode("utf-8"))
            ser.flush()
            print(
                f"[{res['timestamp']}] soil={res['current_soil_pct']}% -> "
                f"pred={res['predicted_soil']}% | cmd={cmd} | {res['status']} ({res['inference_ms']}ms)"
            )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="USB Serial fallback bridge for ESP32 <-> ML Model.")
    parser.add_argument("--port", type=str, default=None, help="Serial device (e.g., /dev/ttyUSB0, COM3)")
    parser.add_argument("--baud", type=int, default=115200, help="Baud rate (default: 115200)")
    parser.add_argument("--model", type=str, default="Temporal_Transformer")
    parser.add_argument("--crop", type=str, default="Tomato (Loam)")
    parser.add_argument("--json-reply", action="store_true", help="Write JSON instead of plain ON/OFF")
    parser.add_argument("--simulate", action="store_true", help="Run simulated serial packets without hardware")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    run_serial_loop(
        port=args.port,
        baudrate=args.baud,
        model_name=args.model,
        crop_profile=args.crop,
        json_reply=args.json_reply,
        simulate=args.simulate,
    )

"""Repeated end-to-end verification of ESP32 <-> Server HTTP & USB Serial connections."""

from __future__ import annotations

import json
import os
import pty
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _get_lan_ip() -> str:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("1.1.1.1", 80))
            return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"


def _http_json(url: str, payload: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    method = "POST" if payload is not None else "GET"
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def verify_http_repeated(base_url: str, cycles: int = 20) -> None:
    print(f"\n[1/3] Verifying live HTTP server at {base_url} ({cycles} repeated cycles)...")
    code, health = _http_json(f"{base_url}/health")
    assert code == 200 and health["status"] == "ok", f"Health check failed: {health}"
    assert len(health["models_loaded"]) == 4, f"Missing models: {health['models_loaded']}"

    # Reset state cleanly before verification cycles
    code_rst, _ = _http_json(f"{base_url}/reset", {})
    assert code_rst == 200

    latencies: list[float] = []
    models = ["Temporal_Transformer", "SA_BiLSTM", "Standard_Transformer", "LSTM"]

    scenarios = [
        # (soil, is_raw_adc, temp, hum, expected_pump, expected_statuses)
        (720, True, 33.5, 42.0, True, {"DRY", "CRITICAL_DRY"}),   # Dry soil -> PUMP ON
        (680, True, 32.0, 45.0, True, {"DRY", "CRITICAL_DRY"}),   # Dry soil -> PUMP ON
        (250, True, 28.0, 58.0, False, {"OPTIMAL", "WET"}),       # ~76% moisture -> PUMP OFF
        (80, True, 25.0, 74.0, False, {"WET"}),                   # Saturated -> PUMP OFF
        (36.0, False, 27.5, 60.0, False, {"OPTIMAL"}),            # Percentage mode -> OPTIMAL
    ]

    for idx in range(cycles):
        soil, is_adc, temp, hum, exp_pump, exp_statuses = scenarios[idx % len(scenarios)]
        model_choice = models[idx % len(models)]
        t0 = time.perf_counter()
        status_code, body = _http_json(
            f"{base_url}/predict",
            {
                "soil": soil,
                "temp": temp,
                "hum": hum,
                "is_raw_adc": is_adc,
                "model": model_choice,
            },
        )
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(rtt_ms)

        assert status_code == 200, f"Cycle {idx} HTTP {status_code}: {body}"
        assert body["model"] == model_choice, f"Model mismatch: {body['model']} != {model_choice}"
        assert body["pump"] is exp_pump, f"Cycle {idx} pump={body['pump']} expected={exp_pump}: {body}"
        assert body["status"] in exp_statuses, f"Cycle {idx} status={body['status']} not in {exp_statuses}"
        assert isinstance(body["predicted_soil"], float)
        assert isinstance(body["next_irrigation"], str)

    # Malformed request verification (missing required fields -> HTTP 422)
    err_code, _ = _http_json(f"{base_url}/predict", {"soil": 200})
    assert err_code == 422, f"Expected 422 for incomplete payload, got {err_code}"

    # Verify /latest & live_esp32_state.json updated
    code_latest, latest = _http_json(f"{base_url}/latest")
    assert code_latest == 200 and latest["packets_received"] == cycles
    state_file = PROJECT_ROOT / "outputs" / "live_esp32_state.json"
    assert state_file.exists(), "live_esp32_state.json was not written"

    print(
        f"  PASSED {cycles}/{cycles} HTTP cycles across all 4 models | "
        f"RTT min={min(latencies):.1f}ms avg={statistics.mean(latencies):.1f}ms "
        f"max={max(latencies):.1f}ms"
    )


def verify_pty_serial_bridge() -> None:
    print("\n[2/3] Verifying USB Serial Bridge over real POSIX pseudo-terminal (pty)...")
    master_fd, slave_fd = pty.openpty()
    slave_name = os.ttyname(slave_fd)

    proc = subprocess.Popen(
        [sys.executable, str(PROJECT_ROOT / "serial_bridge.py"), "--port", slave_name, "--baud", "115200"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        # Allow serial_bridge.py to load TensorFlow & open the pty serial port
        time.sleep(6.0)
        assert proc.poll() is None, f"serial_bridge exited early: {proc.stdout.read() if proc.stdout else ''}"

        test_cases = [
            (b'{"soil": 760, "temp": 33.2, "hum": 41.0, "is_raw_adc": true}\n', "ON"),
            (b'{"soil": 90, "temp": 24.5, "hum": 75.0, "is_raw_adc": true}\n', "OFF"),
            (b"Soil: 740 | Temp: 32.00 | Hum: 44.00 | Pump: OFF\n", "ON"),
            (b"Soil: 85 | Temp: 25.00 | Hum: 72.00 | Pump: ON\n", "OFF"),
        ]

        os.set_blocking(master_fd, False)
        for idx, (payload, expected_cmd) in enumerate(test_cases):
            os.write(master_fd, payload)
            deadline = time.time() + 8.0
            buf = b""
            while time.time() < deadline:
                try:
                    chunk = os.read(master_fd, 256)
                    if chunk:
                        buf += chunk
                        if b"\n" in buf:
                            break
                except BlockingIOError:
                    time.sleep(0.05)
            reply = buf.decode("utf-8", errors="ignore").strip().splitlines()[-1].strip()
            assert reply == expected_cmd, f"Serial case {idx}: got '{reply}', expected '{expected_cmd}'"
            print(f"  Serial packet {idx+1}: {payload.decode().strip()} -> replied '{reply}'")

        print("  PASSED 4/4 real PTY serial round-trips (JSON + sketch text format)")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        os.close(master_fd)
        os.close(slave_fd)


def verify_dashboard_http() -> None:
    print("\n[3/3] Verifying live Streamlit dashboard (:8501)...")
    req = urllib.request.Request("http://127.0.0.1:8501", method="GET")
    with urllib.request.urlopen(req, timeout=5) as resp:
        assert resp.status == 200
    print("  PASSED Streamlit dashboard HTTP 200")


def main() -> None:
    lan_ip = _get_lan_ip()
    verify_http_repeated("http://127.0.0.1:5000", cycles=12)
    verify_http_repeated(f"http://{lan_ip}:5000", cycles=12)
    verify_pty_serial_bridge()
    verify_dashboard_http()
    print("\nALL REPEATED ESP32 CONNECTION VERIFICATIONS PASSED.")


if __name__ == "__main__":
    main()

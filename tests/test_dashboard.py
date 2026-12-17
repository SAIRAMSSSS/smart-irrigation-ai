"""Headless Streamlit UI tests verifying real-time & offline dashboard modes."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "dashboard.py"


def test_dashboard_renders_without_errors() -> None:
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=45)
    at.run()
    assert not at.exception
    assert len(at.metric) == 4
    assert len(at.tabs) == 4

    # Switch to Client ESP32 Server Feed mode
    at.sidebar.radio[0].set_value("Client ESP32 Server Feed (server.py)").run()
    assert not at.exception

    # Switch to Dataset / Simulation Replay mode
    at.sidebar.radio[0].set_value("Dataset / Simulation Replay").run()
    assert not at.exception

    # Switch to Interactive Live Sensor Override mode and re-run
    at.sidebar.radio[0].set_value("Interactive Live Sensor Override").run()
    assert not at.exception

    # Switch to Import ESP32 Hardware Log mode (loads sample_esp32_log.txt) and re-run
    at.sidebar.radio[0].set_value("Import ESP32 Hardware Log").run()
    assert not at.exception

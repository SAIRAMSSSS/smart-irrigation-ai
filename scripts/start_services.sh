#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if [[ ! -d ".venv" ]]; then
  echo "Error: .venv not found in $PROJECT_DIR"
  exit 1
fi

source .venv/bin/activate
mkdir -p .run

# Build native C engine if gcc is available
if command -v gcc >/dev/null 2>&1; then
  make -C c_engine all >/dev/null
fi

stop_if_running() {
  local pid_file="$1"
  if [[ -f "$pid_file" ]]; then
    local pid
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" || true
      sleep 1
    fi
    rm -f "$pid_file"
  fi
}

if [[ "${1:-}" == "stop" ]]; then
  stop_if_running .run/server.pid
  stop_if_running .run/dashboard.pid
  echo "Stopped server.py and dashboard.py."
  exit 0
fi

# Start FastAPI server (:5000) if not already healthy
if ! curl -sf http://127.0.0.1:5000/health >/dev/null 2>&1; then
  nohup python server.py --host 0.0.0.0 --port 5000 > .run/server.log 2>&1 &
  echo $! > .run/server.pid
fi

# Start Streamlit dashboard (:8501) if not already healthy
if ! curl -sf http://127.0.0.1:8501 >/dev/null 2>&1; then
  nohup bash -c 'printf "\n" | streamlit run dashboard.py --server.port 8501 --server.headless true --browser.gatherUsageStats false' > .run/dashboard.log 2>&1 &
  echo $! > .run/dashboard.pid
fi

# Wait until both services respond
for _ in $(seq 1 30); do
  if curl -sf http://127.0.0.1:5000/health >/dev/null 2>&1 && curl -sf http://127.0.0.1:8501 >/dev/null 2>&1; then
    LAN_IP="$(ip -4 route get 1.1.1.1 2>/dev/null | awk '{for(i=1;i<=NF;i++) if($i=="src") print $(i+1)}' | head -n1)"
    echo "Server healthy:    http://127.0.0.1:5000/health"
    echo "ESP32 POST URL:    http://${LAN_IP:-YOUR_LAPTOP_IP}:5000/predict"
    echo "Dashboard healthy: http://127.0.0.1:8501"
    exit 0
  fi
  sleep 1
done

echo "Services failed to become healthy within 30s. Check .run/server.log and .run/dashboard.log"
exit 1

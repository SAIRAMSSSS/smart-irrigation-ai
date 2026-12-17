#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_DIR"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared not found. Install cloudflared or deploy via Dockerfile / render.yaml."
  exit 1
fi

# Ensure server.py (:5000) and dashboard.py (:8501) are running
"$PROJECT_DIR/scripts/start_services.sh"

mkdir -p .run
TUNNEL_LOG=".run/cloudflared.log"
rm -f "$TUNNEL_LOG"

if [[ -f ".run/cloudflared.pid" ]] && kill -0 "$(cat .run/cloudflared.pid)" 2>/dev/null; then
  kill "$(cat .run/cloudflared.pid)" || true
  sleep 1
fi

nohup cloudflared tunnel --no-autoupdate --url http://127.0.0.1:5000 > "$TUNNEL_LOG" 2>&1 &
echo $! > .run/cloudflared.pid

PUBLIC_URL=""
for _ in $(seq 1 30); do
  PUBLIC_URL="$(grep -oE 'https://[a-zA-Z0-9.-]+\.trycloudflare\.com' "$TUNNEL_LOG" | head -n1 || true)"
  if [[ -n "$PUBLIC_URL" ]]; then
    break
  fi
  sleep 1
done

if [[ -z "$PUBLIC_URL" ]]; then
  echo "Failed to acquire tunnel URL. See $TUNNEL_LOG"
  exit 1
fi

echo "================================================================="
echo "PUBLIC ML SERVER URL (works from ANY Wi-Fi / mobile hotspot):"
echo "  ${PUBLIC_URL}/predict"
echo ""
echo "Send this to the teammate holding the ESP32:"
echo "  In Arduino Serial Monitor (115200 baud), paste:"
echo "    SET_URL ${PUBLIC_URL}/predict"
echo "================================================================="

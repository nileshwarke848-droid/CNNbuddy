#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# CNNbuddy native — start.
#
#   ./start.sh                 web window on :8787 (+ native window if DISPLAY)
#   ./start.sh --port 9000     web window on another port
#   ./start.sh --web-only      skip the native X11 window
#   ./start.sh --window-only   only the native X11 window (fails without DISPLAY)
#
# The native window is a real OS window (X11) drawn by the C++ core. When no
# display is available (headless ssh, CI) the web window opens instead — same
# engine, same UI, served by Node.
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root

PORT="${CNNBUDDY_PORT:-8787}"
MODE="auto"
while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --web-only) MODE="web"; shift ;;
    --window-only) MODE="window"; shift ;;
    *) echo "unknown flag: $1"; exit 2 ;;
  esac
done

BIN=native/build/cnnbuddy
WIN=native/build/cnnbuddy-window
[ -x "$BIN" ] || { echo "engine missing — run ./install.sh first"; exit 1; }

launch_window() {
  [ -x "$WIN" ] || { echo "window binary missing — run ./install.sh"; return 1; }
  if [ -z "${DISPLAY:-}" ]; then
    echo "no DISPLAY — cannot open the native window here."
    echo "  (on a desktop session run ./start.sh again; headless: use the web window)"
    return 1
  fi
  echo "opening the native window…"
  "$WIN" &
  echo "native window pid $!"
}

launch_web() {
  command -v node >/dev/null || { echo "node not found — cannot serve the web window"; return 1; }
  echo "web window: http://localhost:${PORT}"
  exec node native/web/server.js --port "$PORT"
}

case "$MODE" in
  window) launch_window ;;
  web)    launch_web ;;
  auto)
    # Try the native window first; always keep the web window available.
    if [ -n "${DISPLAY:-}" ] && [ -x "$WIN" ]; then
      launch_window || true
      echo "web (fallback + tools): http://localhost:${PORT}"
      exec node native/web/server.js --port "$PORT"
    else
      launch_web
    fi
    ;;
esac

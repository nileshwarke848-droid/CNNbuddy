#!/usr/bin/env bash
# CNNbuddy — run it. Serves the whole app on http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"

[ -x backend/.venv/bin/python ] || { echo "Run ./install.sh first."; exit 1; }
[ -f frontend/dist/index.html ] || { echo "The web app isn't built yet (frontend/dist/index.html missing) — run ./install.sh first."; exit 1; }

echo ""
echo "🧠  CNNbuddy is starting…"
echo ""
echo "   ➜  http://localhost:8000"
echo "   (close this window / press Ctrl+C to stop)"
echo ""

# Kill nothing, steal nothing: if 8000 is busy we say so instead of silently double-running.
if python3 -c "import socket; s=socket.socket(); s.settimeout(0.4); s.connect(('127.0.0.1',8000))" 2>/dev/null; then
  echo "⚠️  Port 8000 is already in use."
  echo "   Either CNNbuddy is already running (check http://localhost:8000),"
  echo "   or something else has the port — stop it and re-run."
  exit 1
fi

# Open the browser automatically when we can (macOS "open", Linux "xdg-open").
( sleep 2
  if command -v open >/dev/null 2>&1; then open http://localhost:8000
  elif command -v xdg-open >/dev/null 2>&1; then xdg-open http://localhost:8000 >/dev/null 2>&1 || true
  fi ) &

exec backend/.venv/bin/python backend/main.py

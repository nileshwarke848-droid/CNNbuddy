#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# CNNbuddy native — install. Builds everything from source with nothing but a
# C++ compiler, make, and (optionally) Python for dataset fetching.
#
#   ./install.sh              build engine + window + tests, fetch datasets
#   ./install.sh --no-data    skip the dataset download (synthetic still works)
#
# Offline is a first-class mode: if the network is unavailable the fetcher
# exits 0 with an honest skip and the app runs on the built-in shapes.
# ---------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/.."   # repo root — paths below are repo-relative

NO_DATA=0
[ "${1:-}" = "--no-data" ] && NO_DATA=1

step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

step "toolchain"
command -v g++   >/dev/null || { echo "g++ not found — install a C++17 compiler"; exit 1; }
command -v make  >/dev/null || { echo "make not found"; exit 1; }
printf 'g++: %s\n' "$(g++ --version | head -1)"
if command -v node >/dev/null; then printf 'node: %s\n' "$(node --version)"; else
  echo "node not found — the web window needs Node (the native X11 window still works)"
fi

step "core engine (C++)"
make -C native/core all
./native/build/cnnbuddy-test | tail -1

step "native window (C++/X11)"
if ! make -C native/window all; then
  echo "window build failed — continuing (web window still available)"
fi
if [ -x native/build/cnnbuddy-window ]; then
  ./native/build/cnnbuddy-window --selftest --out native/build/selftest.png || true
  echo "selftest screenshot: native/build/selftest.png"
fi

step "datasets"
if [ "$NO_DATA" = 1 ]; then
  echo "skipped (--no-data) — synthetic shapes always work"
elif command -v python3 >/dev/null; then
  python3 native/tools/fetch_datasets.py || echo "fetch skipped (offline?) — synthetic shapes still work"
else
  echo "python3 not found — skipping dataset fetch (synthetic shapes still work)"
fi

step "manifest"
{
  for f in native/build/cnnbuddy native/build/cnnbuddy-test native/build/cnnbuddy-window \
           native/web/server.js native/web/public/index.html native/web/public/app.js \
           native/web/public/style.css; do
    [ -f "$f" ] && sha256sum "$f"
  done
} > native/build/MANIFEST.sha256 2>/dev/null || true
if [ -s native/build/MANIFEST.sha256 ]; then
  echo "wrote native/build/MANIFEST.sha256 ($(wc -l < native/build/MANIFEST.sha256) files)"
fi

step "done"
echo "Next:  ./start.sh"
echo "  - native window opens when a display is available (DISPLAY set)"
echo "  - browser window: http://localhost:\${CNNBUDDY_PORT:-8787}"

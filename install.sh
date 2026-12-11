#!/usr/bin/env bash
# CNNbuddy — one-shot installer (Linux & macOS).
#   git clone https://github.com/nileshwarke848-droid/CNNbuddy.git
#   cd CNNbuddy
#   ./install.sh
# Then: ./start.sh  →  open http://localhost:8000
set -euo pipefail
cd "$(dirname "$0")"

BOLD=$'\033[1m'; CLAY=$'\033[38;5;130m'; GREEN=$'\033[32m'; YEL=$'\033[33m'; RST=$'\033[0m'
say()  { echo "${CLAY}==>${RST} $1"; }
ok()   { echo "${GREEN}  ✔${RST} $1"; }
warn() { echo "${YEL}  !${RST} $1"; }
die()  { echo ""; echo "❌  $1"; exit 1; }

echo ""
echo "${BOLD}🧠  CNNbuddy installer${RST} — visual CNN builder, runs 100% on this PC"
echo ""

# ── 0) prerequisites ─────────────────────────────────────────────
command -v python3 >/dev/null 2>&1 || die "python3 not found. Install Python 3.9+ from https://www.python.org/downloads/ and re-run."
PY_VER=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 9) else 1)' \
  || die "Python $PY_VER is too old — CNNbuddy needs Python 3.9 or newer."
ok "Python $PY_VER"

if [ -f frontend/dist/index.html ]; then
  ok "Web app: prebuilt bundle found (frontend/dist) — Node.js NOT required"
else
  command -v node >/dev/null 2>&1 || die "This checkout has no prebuilt web app and Node.js is not installed. Either grab the release bundle (frontend/dist included — no Node needed) or install Node 18+ LTS from https://nodejs.org/ and re-run."
  NODE_MAJOR=$(node -v | sed 's/^v//;s/\..*//')
  [ "$NODE_MAJOR" -ge 18 ] || die "Node $(node -v) is too old — CNNbuddy needs Node 18+."
  command -v npm >/dev/null 2>&1 || die "npm not found — it ships with Node.js (https://nodejs.org/)."
  ok "Node $(node -v) + npm $(npm -v)"
fi

# ── 1) backend (Python venv, CPU-only PyTorch — the light path) ─
say "Installing the training engine into backend/.venv (one-time)…"
if ! python3 -m venv backend/.venv >/dev/null 2>&1; then
  die "Couldn't create the virtualenv. On Debian/Ubuntu run: sudo apt install python3-venv  (macOS: python3 from python.org already includes it) — then re-run ./install.sh"
fi
BACKEND_PIP="backend/.venv/bin/pip"
"$BACKEND_PIP" install --upgrade pip --quiet

say "Downloading CPU-only PyTorch (~200 MB, one-time; no CUDA bloat)…"
"$BACKEND_PIP" install --quiet --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.1" "torchvision>=0.19.1" \
  || die "PyTorch download failed. Check your internet connection and re-run ./install.sh (it's idempotent)."
ok "PyTorch (CPU)"

say "Installing the rest of the backend (FastAPI, …)…"
if [ -d wheels ] && [ -n "$(ls -A wheels 2>/dev/null)" ]; then
  say "Bundled wheels found — installing offline first (no network needed)…"
  # torch/torchvision ride their own CPU-index step above; the offline
  # pass covers everything else the bundle vendors.
  REQS_OFFLINE="$(mktemp)"
  grep -vE 'torch' backend/requirements.txt > "$REQS_OFFLINE" || true
  if "$BACKEND_PIP" install --quiet --no-index --find-links wheels -r "$REQS_OFFLINE" ; then
    ok "Backend ready (offline, from bundled wheels)"
  else
    warn "Bundled wheels don't fit this machine's Python — fetching online instead…"
    "$BACKEND_PIP" install --quiet -r backend/requirements.txt
    ok "Backend ready (online)"
  fi
  rm -f "$REQS_OFFLINE"
else
  "$BACKEND_PIP" install --quiet -r backend/requirements.txt
  ok "Backend ready"
fi

# ── 2) frontend (prebuilt bundle ships in the repo — build only if missing) ─
if [ -f frontend/dist/index.html ]; then
  ok "Web app ready (prebuilt — skipped the Node build entirely)"
else
  say "Building the web app (no prebuilt bundle in this checkout)…"
  if ! (cd frontend && npm ci --no-audit --no-fund && npm run build) ; then
    warn "npm ci failed, retrying with npm install…"
    (cd frontend && npm install --no-audit --no-fund && npm run build)
  fi
  ok "Web app built"
fi

# ── 3) preset smoke test (optional but recommended) ──────────────
say "Preparing the tiny synthetic demo dataset…"
"backend/.venv/bin/python" scripts/make_toy_dataset.py || warn "Toy dataset generation skipped — no problem."

if [ "${CNNbuddy_SKIP_BENCH:-0}" != "1" ]; then
  if python3 -c "import socket; s=socket.socket(); s.settimeout(0.4); s.connect(('127.0.0.1',8000))" 2>/dev/null; then
    warn "Port 8000 is already in use — skipping the smoke test so we don't touch your other app."
  else
  say "Smoke-testing the pre-made architectures on THIS machine (adds ✓ badges in the Combiner)…"
  "backend/.venv/bin/python" backend/main.py &
  BENCH_PID=$!
  ok_wait() {
    for i in $(seq 1 60); do
      if "backend/.venv/bin/python" -c "import socket,sys; s=socket.socket(); s.settimeout(0.5); s.connect(('127.0.0.1',8000)); sys.exit(0)" 2>/dev/null; then return 0; fi
      sleep 0.5
    done
    return 1
  }
  if ok_wait; then
    "backend/.venv/bin/python" scripts/benchmark_presets.py || warn "Benchmark didn't finish — the Combiner will simply hide the ✓ badges."
  else
    warn "The backend didn't come up — skipping the smoke test."
    warn "Most common cause on minimal Linux: missing libgomp1 (sudo apt install libgomp1)."
    warn "On macOS: install Xcode Command Line Tools (xcode-select --install)."
  fi
  kill "$BENCH_PID" 2>/dev/null || true
  wait "$BENCH_PID" 2>/dev/null || true
  ok "Preset smoke test done (toy data — a sanity signal, not a scoreboard)"
  fi
else
  warn "CNNbuddy_SKIP_BENCH=1 — skipping the preset smoke test."
fi

# ── done ─────────────────────────────────────────────────────────
echo ""
echo "${GREEN}${BOLD}✅  CNNbuddy is installed.${RST}"
echo ""
echo "   Run it:        ${BOLD}./start.sh${RST}"
echo "   Then open:     ${BOLD}http://localhost:8000${RST}"
echo ""
echo "   Everything — your images, training, models — stays on this PC."
echo "   Re-run ./install.sh anytime; it never deletes your data."
echo ""

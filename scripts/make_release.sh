#!/usr/bin/env bash
# Build the one-file CNNbuddy release bundle — no Node, no build tools.
#
#   ./scripts/make_release.sh [--with-native]
#
# Produces release/cnnbuddy-<version>.tar.gz (+ .sha256) containing:
#   * backend/            Python app
#   * frontend/dist/      PREBUILT web app (installed by this repo)
#   * wheels/             offline pip wheels for the light backend deps
#                         (torch/torchvision excluded — install.sh fetches
#                         those from the CPU wheel index automatically)
#   * native/, scripts/, docs/, start.sh, install.sh, README…
#   * MANIFEST.sha256     checksum of every file in the bundle
#
# The recipient needs exactly one thing installed: Python 3.9+.
#   tar xzf cnnbuddy-*.tar.gz && cd cnnbuddy-* && ./install.sh && ./start.sh
set -euo pipefail
cd "$(dirname "$0")/.."

WITH_NATIVE=0
[ "${1:-}" = "--with-native" ] && WITH_NATIVE=1

VERSION=$(git describe --tags --always 2>/dev/null || echo dev)
NAME="cnnbuddy-${VERSION}"
OUT="release/${NAME}"
rm -rf release
mkdir -p "$OUT"

echo "==> copying the tree (no .git, no node_modules, no venvs)"
tar -cf - \
  --exclude=.git \
  --exclude=node_modules \
  --exclude=.venv \
  --exclude=backend/.venv \
  --exclude=release \
  --exclude=__pycache__ \
  --exclude='*.pyc' \
  --exclude=.pytest_cache \
  --exclude=.mypy_cache \
  --exclude=coverage \
  --exclude='*.tsbuildinfo' \
  --exclude='cnnbuddy_model_stage*.pt' \
  . | tar -xf - -C "$OUT"

echo "==> prebuilt web app present?"
if [ ! -f "$OUT/frontend/dist/index.html" ]; then
  echo "ERROR: frontend/dist missing — run: cd frontend && npm run build" >&2
  exit 1
fi

echo "==> downloading offline wheels (light backend deps; torch is fetched by install.sh)"
mkdir -p "$OUT/wheels"
grep -vE '^\s*#|^\s*$|torch' backend/requirements.txt > /tmp/cnnbuddy-release-req.txt || true
if python3 -m pip download -r /tmp/cnnbuddy-release-req.txt -d "$OUT/wheels" -q 2>/tmp/cnnbuddy-wheel.log; then
  echo "    $(ls "$OUT/wheels" | wc -l) wheels"
else
  echo "    WARNING: wheel download failed (offline bundle ships without wheels):" >&2
  tail -3 /tmp/cnnbuddy-wheel.log >&2
fi

if [ "$WITH_NATIVE" = "1" ]; then
  echo "==> native binaries (requested)"
  if [ -d native/build ]; then
    mkdir -p "$OUT/native/build"
    cp -r native/build/* "$OUT/native/build/" 2>/dev/null || true
  else
    echo "    native/build missing — run ./native/install.sh first" >&2
  fi
else
  rm -rf "$OUT/native/build"
fi

echo "==> manifest"
(
  cd "$OUT"
  find . -type f ! -name MANIFEST.sha256 -print0 \
    | sort -z | xargs -0 sha256sum > MANIFEST.sha256
)

echo "==> tarball"
tar -C release -czf "release/${NAME}.tar.gz" "$NAME"
sha256sum "release/${NAME}.tar.gz" > "release/${NAME}.tar.gz.sha256"
du -sh "release/${NAME}.tar.gz"
echo "release/${NAME}.tar.gz"

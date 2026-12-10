# CNNbuddy native architecture — one language per part

CNNbuddy is a visual CNN builder. The original app is React + FastAPI/PyTorch.
This document describes the **native app**: a standalone build where every part
is written in the language that is fastest and safest at that part, so the
system is *tamper-resistant by layering* — no single script can quietly rewrite
what another layer guarantees.

## The languages and why

| Part | Language | Why this language | Where |
|---|---|---|---|
| CNN math, training, shape simulation, PyTorch export, JSON protocol | **C++17** | Tight numeric loops, zero overhead, no interpreter to convince; ships as one static-ish binary with a 62-check self-test suite | `native/core/` |
| OS window (layout, hit-testing, event loop) | **C++17** | Same language as the engine → calls it in-process; no IPC, no marshalling, no seam to attack; drawn through a hand-declared Xlib ABI so no dev headers are needed | `native/window/` |
| HTTP server, child-process supervision, static file serving | **Node.js (stdlib only)** | Node's event loop and `child_process` are the fastest, least-coddled way to run a local server; zero npm dependencies | `native/web/server.js` |
| Browser UI (the window when there is no display) | **Vanilla JS + HTML/CSS** | Zero build step, zero `node_modules`; renders instantly from the same engine protocol | `native/web/public/` |
| Dataset fetching, verification, font baking | **Python 3 (stdlib + Pillow once)** | One-off authoring tools where Python's ecosystem is fastest; outputs are pinned (SHA-256) and committed, so runtime never needs Python | `native/tools/` |
| Cross-implementation parity harness | **Python** | Drives all three simulators (TS, Python, C++) from one place | `scripts/check_simulators.py` |

Rust was considered for the core; it is not installable in this environment
(no crates.io/rustup access), so the core is C++17 with `-Wall -Wextra` and a
tests binary that must pass before anything ships.

## Why one-language-per-part is tamper resistance

1. **The math cannot be swapped out from under the UI.** The window and the
   web UI never compute a shape or a loss; they only render what
   `native/build/cnnbuddy` returns. Replacing a `div` in the browser changes
   nothing about what trains.
2. **The protocol is text, and the text is verified three ways.** Every
   implementation of the shape simulator (TypeScript in the frontend,
   Python in the training server, C++ in the native engine) must produce
   byte-identical records on 13 layer stacks — CI runs
   `python3 scripts/check_simulators.py` and fails on any divergence.
3. **Data is pinned.** Datasets land in `data/native/<name>/` with a
   `meta.json` carrying SHA-256 hashes and the exact source URL. A tampered
   image file changes its hash; the fetcher refuses anything that does not
   match.
4. **Builds are reproducible and manifest-tracked.** `./native/install.sh`
   writes `native/build/MANIFEST.sha256` over the binaries and web assets.
5. **No hidden package supply chain.** The core and window have zero
   third-party code (hand-rolled JSON, hand-rolled PNG writer, hand-rolled
   Xlib declarations, embedded bitmap font). The web server uses only
   `node:http` / `node:child_process` / `node:fs`.

## Processes at runtime

```
┌─────────────────────────┐        stdin/stdout JSON (NDJSON when streaming)
│ cnnbuddy-window (C++/X11)│ ─────────────────────────────┐
└─────────────────────────┘                              ▼
                                              ┌──────────────────────┐
┌─────────────────────────┐   POST /api/engine│  cnnbuddy (C++ core) │
│ server.js (Node, stdlib)│ ────────────────► │  shapes · train ·    │
│  └─ browser UI (vanilla)│                   │  export · datasets   │
└─────────────────────────┘                   └──────────────────────┘
```

- The **native window** links the engine objects directly (in-process calls,
  worker thread for training, log lines pushed through a callback).
- The **web window** spawns the engine per request; `stream:true` returns
  NDJSON so epoch lines appear live in the log.
- Both windows are the same UI in different languages: layout constants,
  palette and action names are kept deliberately identical.

## Protocol (stdin → stdout)

Request: a single JSON object on stdin.

```json
{"op":"check|train|export|presets|datasets|simulate-cases", ...}
```

- `check` → `{ok, builds, params, records[], trainability{trains, unsupported[], why}, exports, exportWhy?}`
- `train` (+ `stream:true`) → NDJSON: `{"progress":"epoch 1/3 ..."}` … then `{"ok":true, history[], ...}`
- `presets` → `{ok, presets[{id, name, tagline, trains, layers[]}]}` (10 presets)
- `datasets` → `{ok, datasets[{id, name, available, channels, imageSize, ...}]}` (synthetic always available)
- `simulate-cases` (+ `cases[]`) → bare array of per-case `records[]` (parity harness)

Failures are `{ok:false, reason|problem}` — never silence.

## Datasets

`python3 native/tools/fetch_datasets.py [--only mnist,fashion,cifar10]`

- Multi-source with fallbacks; GitHub is the reliable mirror
  (`fgnt/mnist`, `zalandoresearch/fashion-mnist`); CIFAR-10 uses the official
  binary tarball (no pickle/numpy needed to parse).
- Verified by SHA-256 against `meta.json` written at fetch time.
- Offline is first-class: a failed fetch exits 0 with an honest skip and the
  app runs on the built-in synthetic shapes.

## Build & run

```bash
./native/install.sh     # C++ core + window + tests + datasets (internet once)
./native/start.sh       # native window when DISPLAY exists, web window always
```

- Engine binary: `native/build/cnnbuddy`
- Tests: `native/build/cnnbuddy-test` (62 checks — run by `make -C native/core test`)
- Window: `native/build/cnnbuddy-window` (`--selftest --out x.png` renders the
  real UI headlessly to a PNG for CI and for machines without a display)
- Web: `node native/web/server.js --port 8787`

## Honest limitations (v1)

- CIFAR-10 training works only when fetched; the sandboxed build environment
  cannot reach the CIFAR host, so the fetcher reports a skip, not a fake.
- The native window supports the 12 core block types with fixed defaults;
  parameter retuning stays in the full web/React app.
- Export writes `export.py` (PyTorch architecture) next to the binary in the
  native window; the web window prints the code to the log for copying.
- Rust port of the core is a planned future step (toolchain permitting).

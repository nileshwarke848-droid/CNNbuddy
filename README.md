# CNNbuddy 🧠

> **Build CNNs visually — no code needed.** Drag layers onto a canvas, train on your own PC, then take what you made anywhere: a CNN, a classifier, or **your own AI chatbot/agent you designed yourself**. Your data never leaves your machine.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **New here? Reading order:** [docs/START_HERE.md](docs/START_HERE.md) (zero-to-first-CNN, no coding words) → [docs/WHAT_IT_CAN_DO.md](docs/WHAT_IT_CAN_DO.md) (everything it does) → [docs/WHATS_MISSING.md](docs/WHATS_MISSING.md) (the honest gaps). Full index: [docs/README.md](docs/README.md).

## Install it (2 commands)

```bash
git clone https://github.com/nileshwarke848-droid/CNNbuddy.git
cd CNNbuddy
./install.sh        # macOS / Linux
```

```bat
install.bat         :: Windows (double-click, or run in Command Prompt)
```

```bash
./start.sh          # macOS / Linux
start.bat           :: Windows
```

### macOS — one click 🖱️
Double-click **`CNNbuddy.app`** in the cloned folder. First click offers to install everything (a Terminal window shows the progress), then opens your browser automatically; later clicks just start CNNbuddy. The Terminal window doubles as the server log — Ctrl+C there stops it.
> Downloaded the repo as a ZIP via a browser (instead of `git clone`)? macOS may say it "cannot check" the app: right-click it → **Open** → **Open**, once. That's Gatekeeper, not a problem with the app. `git clone` avoids the warning entirely.
> The app is a launcher for the repo — keep it inside the CNNbuddy folder. Everything it does is visible in `CNNbuddy.app/Contents/MacOS/cnnbuddy` (plain bash, no secrets).

Then open **http://localhost:8000** — that's the whole app. One install, one port, no accounts.

### Windows — separate window (optional) 🖥️
If you want CNNbuddy in its own application window instead of a browser tab (the n8n/Langflow-style feel), run this once after `install.bat`:

```bat
install-desktop.bat
```

Then launch it with:

```bat
start-desktop.bat
```

This is an Electron shell around the same local install — it starts the backend and opens CNNbuddy without browser chrome. It does **not** bundle PyTorch or TensorFlow; `install.bat` remains the source of truth for the engine. Browser mode (`start.bat`) keeps working either way.

The shell adds a **system tray** entry: closing the window hides CNNbuddy to the tray (the local server keeps running); right-click the tray icon → **Quit** to stop everything, or tick **Start with Windows** to launch it at sign-in.

**Build the Windows installer yourself** (NSIS): `cd desktop && npm ci && npm run dist` → `desktop/dist/CNNbuddy-Setup-*.exe`. It's **unsigned** unless you set `CSC_LINK` / `CSC_KEY_PASSWORD` (repo secrets for CI) — SmartScreen will warn on unsigned builds, exactly like any open-source app without a cert. The `Desktop (Windows installer)` GitHub workflow builds it on demand and on `v*` tags.

**Requirements:** Python 3.9+ and Node 18+ (the installer checks and tells you what's missing). The heavy lifting is PyTorch's **CPU build (~200 MB, one-time)** — this repo deliberately does **not** pull CUDA libraries, TensorFlow, Docker images, or cloud anything.

> First install takes a few minutes (downloading PyTorch + building the web app). It's a one-time cost and it's honest: everything afterwards runs on your PC, offline, for free.

### What install.sh does
1. Creates a Python virtualenv in `backend/.venv` and installs **CPU-only PyTorch** + the FastAPI backend.
2. Installs npm dependencies and **builds the frontend** to static files.
3. Smoke-tests the pre-made architectures on *your* machine (1 epoch on a tiny synthetic dataset — adds the ✓ badges in the Combiner; skip with `CNNbuddy_SKIP_BENCH=1`).
4. `./start.sh` then serves app **and** API from one process on port 8000.

## What you can do

- 🎨 **CNN Maker** — a live diagram of your network. Real tensor shapes flow through each block (`28×28×32 → 14×14×32`), learned filters appear as thumbnails after training. Undo/redo (`Ctrl/Cmd+Z`), `Ctrl/Cmd+K` command palette, 100+ tools & pre-made blocks (Conv, BatchNorm, ResNet skip blocks, MobileNet-style depthwise, VGG…).
- 🧬 **Combiner** — snap pre-made architectures together into one new model. ✓ marks architectures that passed a measured smoke test on this machine.
- 🧱 **Layers Editor** — reorder, duplicate, retune every layer precisely; save to **My Models** with automatic versioning (v1, v2, v3…) and a **what-changed diff** between versions.
- 📊 **Local training** — MNIST / Fashion-MNIST / CIFAR-10 in one click, or **your own files**: image ZIP/folder (one subfolder per class) or CSV (label in the last column). Built-in extras: **🩺 dataset health check** (corrupt files, class imbalance, size gaps), **🔄 augmentation**, **⏯ resume from saved weights**, and a **🧪 Check model** pre-flight (builds + one dummy forward pass — catches broken layer orders before you burn GPU/CPU minutes), a **plain-English verdict** after every run ("memorizing vs learning", plateau, overfitting — in human words).
- 🔥 **Grad-CAM** — see *which pixels* drove the CNN's decision, right in the app. Needs trained weights + a conv layer.
- 🤖 **My Agent** — the no-coder's path to their own AI: design a chatbot's personality in plain English, pick a brain (your OpenAI key — stays in your browser — or a **free local model via Ollama**), give it skills (knows CNNs, sees your canvas, can trigger training), chat with it **inside CNNbuddy**… then **download it as a single `my_agent.py`** — zero dependencies, Python 3 only, runs anywhere. *CNNbuddy + ChatGPT (or Ollama) → your own AI agent.*
- 🎮 **Game Lab** — watch a CNN learn to play Star Catcher from raw pixels (deep Q-learning, no rules). Checkpoints resume across sessions.
- 💾 **Exports** — runnable **PyTorch** / **Keras** code (real tensor dims), a one-click **runnable training script** (your layers + Train-panel settings baked in), `.pt` weights download, `.cnnbuddy.json` project files. Every export asks which path you want — 🔧 backend (the reference; handles Residual Blocks) or ⚡ quick offline (plain Sequential subset, refuses loudly rather than emitting wrong code).
- 🌐 **Multi-PC training export** — two `train_ddp.py` / `train_pipe.py` exports. **DDP**: 2–5 PCs on one LAN train the *same* CNN for speed (full model copy per node, each with its own local data shard; gradients sync over LAN; ~1.3–1.8×, not 5×). **Pipe**: the model itself is sliced across nodes — each PC builds only its layers; nodes **auto-benchmark** (2s matmul) and layer slices are allocated proportionally to measured hardware (weak PCs fewer layers; override with `CNNbuddy_STAGE_LAYERS="2,2,4"`); weights + gradients + optimizer state are genuinely divided (the honest form of “combined RAM”). Verified end-to-end against a distributed test harness.
- 📖 **Guide** & ❓ **FAQ** — every layer explained in plain words, plus a **“What your hardware can build”** section with honest answers about chatbots, image/video generation, and friend-groups compute — for people who've never trained anything.

## Honest limitations
- Built-in datasets need internet **once** (first download); afterwards everything is local. Demo mode (no backend) simulates training so you can explore the UI offline.
- The Game Lab desktop bridge is **experimental and unverified on real desktops** — it needs `CNNbuddy_ALLOW_DESKTOP=1`, `mss`, `pyautogui` and your explicit opt-in. The built-in game is the supported path.
- Pre-trained Star Catcher weights aren't bundled; give it ~150 episodes (≈2 min CPU) for decent play.
- Grad-CAM ships attention maps, not causation — a hint, not a proof.
- The Windows installer is **unsigned** — expect SmartScreen friction until a code-signing certificate exists.
- Exported code assumes standard input sizes (MNIST/Fashion 28², CIFAR 32², custom images 64²). Keras export covers the sequential subset — residual/branching blocks are refused with a clear message rather than emitted broken.
- The ✓ preset badges are 1-epoch **smoke tests on a synthetic toy dataset** — they prove "builds & trains", not leaderboard accuracy.
- "Scale to billions" is out of scope by design (see 'How big can it scale?') — one PC, one training at a time, local data only.

## How big can it scale? (honest answer)
- **Built for:** one person, one PC, small-to-medium CNNs — think millions to low tens of millions of parameters, datasets from KBs to a few GB (512 MB ZIP per upload, streaming to disk so a big upload never spikes RAM).
- **Comfortable examples:** MNIST/Fashion in minutes, CIFAR-10 in tens of minutes, custom image folders with thousands of images — all locally, all private.
- **Not built for:** billion-parameter models, billions of images/samples, or billions of users/requests. That requires a different stack: CUDA torch + DDP/FSDP across nodes, streaming/sharded data (WebDataset-style), a task queue and model registry, and a replicated API behind a load balancer. This repo deliberately ships the opposite: private, local, single-user.
- **What *is* engineered to hold up:** one-training-at-a-time lock (no `model.pt` races, no self-DOS of your CPU), streaming uploads with atomic swap (a failed upload never destroys your existing dataset), optional background data-loading workers (`CNNbuddy_NUM_WORKERS=2 ./start.sh` — safe on Windows because the default stays 0), 512 MB caps on image ZIPs / 64 MB on CSVs, CPU-only wheels.
- **Scaling path if you ever outgrow it:** install a CUDA build of torch on an NVIDIA machine and the backend picks the GPU automatically (installer ships CPU wheels on purpose); then DDP/FSDP and streaming datasets are the real milestones — that's Phase 2+ territory, not a flag to flip.

## Architecture
- `frontend/` — React + TypeScript + React Flow, custom cream theme; built to `frontend/dist` and served by the backend (vendor chunks split: react / flow / recharts)
- `backend/` — FastAPI + PyTorch; training streams NDJSON; the whole app runs from one process on `:8000`
- `scripts/` — `make_toy_dataset.py` (deterministic synthetic set), `benchmark_presets.py` (1-epoch smoke test of every preset)
- `shared/dataset_meta.json` — single source of truth for built-in dataset shapes (imported by both the TS canvas and the Python simulator). `scripts/check_simulators.py` proves the two shape simulators agree, case by case.
- No database, no telemetry, no accounts, no cloud. State lives in your browser + `backend/data/` (gitignored).

## Development
```bash
# tests (no torch needed — exporter/shape contracts only)
pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -q

# quick-export generator checks (offline, no backend)
cd frontend && npm run check:quick-export

# shape-simulator parity (TS ↔ Python), 7 layer-stack cases
python scripts/check_simulators.py
```
CI (`.github/workflows/ci.yml`) runs all of the above plus `vite build` and `compileall` on every push. `.github/workflows/desktop.yml` builds the Windows NSIS installer on `v*` tags or via *Run workflow*.

**Reproducible installs.** `.nvmrc` pins Node 20; `backend/requirements.txt` lists the tested versions next to permissive minimums; the CPU-only PyTorch wheels come from the pytorch.org CPU index (see the header comment). Exact pins differ per platform/CPU, so instead of a fake-universal lockfile: on your machine run `pip freeze > backend/requirements-lock.txt` after a green install and keep it for your records.

## Manual setup (if you prefer not to use the scripts)
```bash
# backend
python3 -m venv backend/.venv && source backend/.venv/bin/activate   # Windows: backend\.venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.4.1" "torchvision>=0.19.1"   # CPU-only
pip install -r backend/requirements.txt
python backend/main.py          # serves API (and the built app, if present) on :8000

# frontend
cd frontend
npm ci
npm run build                   # production build; ./start.sh serves this on :8000
npm run dev                     # OR: dev mode with hot reload on :5173 (proxies /api → :8000)
```

## Roadmap
- [x] Phase 1: Visual builder + local training + custom datasets + Guide/FAQ
- [x] Phase 1.1: CNN Inspector (weights on canvas) + Game Lab (RL) + export fixes
- [x] Phase 1.2: One-command install (`./install.sh` / `install.bat`), single-port run, My Agent (no-code custom AI), ResNet blocks, Grad-CAM, dataset health, undo/redo, command palette, run verdicts, model versioning & diffs
- [x] Phase 1.3: Optional Windows desktop window (Electron) with tray + Start-with-Windows, NSIS installer workflow; CI (tests, builds, simulator parity)
- [x] Phase 1.4: DDP multi-PC training export (torchrun/DistributedDataParallel) + honest “What your hardware can build” guide
- [x] Phase 1.5: Pipeline-parallel export (`train_pipe.py`) — model slices reassemble into one full state_dict; verified against a socket-based distributed test harness
- [x] Phase 1.6: Pipe split is automatic — nodes self-benchmark and layers are allocated proportionally (largest-remainder); manual override retained
- [x] Phase 1.7: Reference algorithms for internet-scale groups + honest capacity math (`backend/app/group_scale.py`, `docs/GROUPS_AT_SCALE.md`) — tested reference code, not a live service
- [x] Phase 1.8: P2P gossip reference core — stability-gated peer discovery, Ed25519 signed append-only feeds (per-author 'blockchains'), anti-entropy sync (`backend/app/p2p.py`, `docs/P2P_GOSSIP_MESSAGES.md`) — tested reference code; LAN-only gossip is the realistic Phase 2
- [ ] Phase 2: True peer-to-peer sharded compute (FSDP/Petals-class — model parts distributed by hardware, data stays local); RAG Knowledge Pack for My Agent; native desktop packaging (Tauri) if Electron's weight becomes a problem; verified desktop-game bridge
- [ ] Phase 3: More layers, templates, model hub

See [PLAN.md](./PLAN.md) for the full plan.

## License
MIT

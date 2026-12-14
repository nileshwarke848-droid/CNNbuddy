# CNNbuddy 🧠

> **Build CNNs visually — no code needed.** Drag layers onto a canvas, train on your own PC, then take what you made anywhere: a CNN, a classifier, or **your own AI chatbot/agent you designed yourself**. Training files stay on your PC; optional AI-provider chat and LAN message sharing send only what you choose.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

> **New here? Reading order:** [docs/START_HERE.md](docs/START_HERE.md) (zero-to-first-CNN, no coding words) → [docs/WHAT_IT_CAN_DO.md](docs/WHAT_IT_CAN_DO.md) (everything it does) → [docs/WHATS_MISSING.md](docs/WHATS_MISSING.md) (the honest gaps) → [docs/MANUAL_TEST_CHECKLIST.md](docs/MANUAL_TEST_CHECKLIST.md) (what a sandbox cannot prove, and how to check it on a real machine) → [docs/PRODUCT_VISION.md](docs/PRODUCT_VISION.md) (the proposed next direction) → [docs/ROADMAP_2_AUDIT.md](docs/ROADMAP_2_AUDIT.md) (the CNNbuddy 2.0 wishlist checked against the code: what is built, what is not written yet, and what should not be built). Full index: [docs/README.md](docs/README.md). The big-picture build order and product vision (waves 0–5, tamper-proof rules, decisions): [docs/MASTER_PLAN.md](docs/MASTER_PLAN.md).

## Native standalone app — one language per part 🧩

The newest route builds CNNbuddy itself as a standalone native app: the CNN
engine is C++17, the desktop window is C++ over X11, the local web window is
Node + vanilla JS, and Python only appears at authoring time (dataset fetch +
font baking, outputs pinned by SHA-256). Each part uses the language that is
fastest at that part, and the layers verify each other — see
[docs/NATIVE_ARCHITECTURE.md](docs/NATIVE_ARCHITECTURE.md).

```bash
./native/install.sh     # builds the C++ engine + window (62 self-checks), fetches MNIST/Fashion
./native/start.sh       # real OS window when a display exists; browser window always on :8787
```

- `native/build/cnnbuddy` — engine CLI (JSON on stdin, NDJSON stream for training)
- `native/build/cnnbuddy-window` — X11 window; `--selftest` renders the UI headlessly to a PNG
- `native/web/server.js` — zero-dependency local server for the browser window
- `python3 scripts/check_simulators.py` — 13-layer-stack parity across **TypeScript, Python and C++**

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

### No Node.js or build tools needed — release bundle 📦

Every release ships **`cnnbuddy-<version>.tar.gz`** (build your own any
time with `./scripts/make_release.sh`) containing the **prebuilt web
app** and **offline Python wheels**, so nothing has to be installed by
hand except Python itself:

```bash
tar xzf cnnbuddy-<version>.tar.gz
cd cnnbuddy-<version>
./install.sh     # uses the bundled wheels (offline first); Node.js is skipped entirely
./start.sh
```

Honest detail: the bundle's wheels cover the light backend packages;
PyTorch (CPU-only, ~200 MB) is the one piece `install.sh` still
downloads automatically on first run — no manual steps, just a network
connection once. Every file in the bundle is checksummed in
`MANIFEST.sha256`, and the tarball itself has a `.sha256` next to it on
the Releases page. A git clone works the same way: the prebuilt
`frontend/dist/` is committed, so `./install.sh` never needs Node
unless you change `frontend/src` yourself.

### macOS — one click 🖱️
Double-click **`CNNbuddy.app`** in the cloned folder. First click offers to install everything (a Terminal window shows the progress), then opens your browser automatically; later clicks just start CNNbuddy. The Terminal window doubles as the server log — Ctrl+C there stops it.
> Downloaded the repo as a ZIP via a browser (instead of `git clone`)? macOS may say it "cannot check" the app: right-click it → **Open** → **Open**, once. That's Gatekeeper, not a problem with the app. `git clone` avoids the warning entirely.
> The app is a launcher for the repo — keep it inside the CNNbuddy folder. Everything it does is visible in `CNNbuddy.app/Contents/MacOS/cnnbuddy` (plain bash, no secrets).

Then open **http://localhost:8000** — that's the whole app. One install, one local backend, no online accounts or hosted CNNbuddy servers. The optional Local encrypted vault is unlocked by a passphrase on this PC only.

### Optional: connect CNNbuddy computers on your home network

The **Home computer groups** screen lets you choose a signed username (3–24 characters, no phone number or email — first claim on a name keeps it), create a small group, share an invite code, write messages shown under those usernames, Block an author on your own computer only or send moderators a signed Report, find CNNbuddy computers on the local network when you press **Find**, and sync messages. Each group shows an unread count, an optional desktop alert (browser permission, fires only while CNNbuddy is in the background), and a search box for messages stored on this computer; files whose names can run programs or are containers are labelled and ask for confirmation before sharing. Automatic sync keeps a saved list of up to 10 trusted addresses and reports each one's last success or problem separately; new posts and newly received messages are forwarded to those saved peers immediately (up to 8 at a time) instead of waiting for the interval, and only missing entries travel after the first sync. You can also share a file up to 128 MiB: its signed SHA-256 receipt syncs with messages, then **Sync shared files** transfers verified 1 MiB chunks between joined computers. Files can also be **contributed with a signed license consent** (MIT, Apache-2.0, CC0/CC BY/CC BY-SA, or group-internal) so they enter the group's dataset: the **Group dataset** panel shows the pin re-hashed from every byte with a **Verify now** button, per-member contribution scores, and a signed dispute queue that only moderators can dismiss or uphold; **Write local copies** saves hash-verified files, with CSVs also landing in the app's csv folder so the existing dataset tooling reads them. The **Group compute** panel posts independent jobs over shared files (task *i* hashes its byte-range, so anyone holding the file can recompute any result), runs them only on computers that switch on worker consent while idle (20%+ free), records signed first-claim-wins results in the feed, and shows an effort table that is a plain record of who helped — not payment. **Training runs** add a tamper-proof history: checkpoint rounds linked by hash, a mandatory spot-check verdict from another member before the next round can build (refusals exclude the checkpoint and keep the round open for an honest re-submission), signed round closes that name stragglers so one slow computer never stalls the chain, and exact resume from the signed feed after a restart. Large-group fine-tuning uses the same feed to gossip small signed adapter artifacts and pin low-frequency merges (GROUPS_AT_SCALE section 7 holds the capacity arithmetic, labelled simulation; the live small-cohort run is checklist 42). Shared-training sessions can bind to a group id (signed into the invite): every finished session posts its weights hash and held-out accuracy as a signed checkpoint, another computer re-measures the weights before the next round may build, and the starting points — with their honest limits — are in docs/LAB_RECIPES.md. It supports direct peer-to-peer Internet sync when the other computer has a publicly reachable HTTPS address with a valid TLS certificate; UDP hole-punching with a relay-assisted introduction is included but verified only on local sockets so far (the across-two-networks run is an open manual check), and there is no operated relay by default — optional ciphertext-only relay software ships in the repo for groups that choose to run one, so ordinary home routers may still block direct incoming connections. It is not a public blockchain. It is off by default. On each computer, restart with `CNNBUDDY_LAN_GROUPS=1 ./start.sh` (macOS/Linux) or run `set CNNBUDDY_LAN_GROUPS=1 && start.bat` in Windows Command Prompt. Create a group on one computer and join with its invite code on the other. Messages and group settings are encrypted in local app storage. On Windows, the encryption key is protected with DPAPI; on other systems, it is kept in an owner-only file. File chunks are encrypted on disk and while syncing; public Internet peers must use HTTPS with a valid certificate. Choose permanent encrypted history or local 24-hour message expiry. Temporary mode removes expired message bodies and associated local file chunks while preserving signed hash checkpoints; other members keep copies they already received. SSD snapshots or backups may retain older encrypted blocks, so this is not a forensic secure-erase guarantee. The group creator can remove a known message author or replace the invite; every computer you keep must enter the new invite before syncing with the updated group. Rotation cannot erase messages or files already copied. Keep invite codes private and use trusted computers. If asked, allow UDP 39572 (discovery) and TCP 8000 (sync) on your private network only.

### Optional: coordinated LAN training (beta)

The **Train across computers** screen is a separate opt-in feature; it coordinates a CPU-only DDP run instead of asking people to manually launch exported scripts. Turn it on for each participating CNNbuddy backend with `CNNBUDDY_LAN_TRAINING=1 ./start.sh` (macOS/Linux) or `set CNNBUDDY_LAN_TRAINING=1 && start.bat` (Windows Command Prompt). One person creates an invite, each joining computer reviews the shared architecture/settings and approves locally, the owner approves each computer, then the owner starts or cancels the run. The first version supports 2–5 computers, MNIST/Fashion-MNIST/CIFAR-10, and compatible PyTorch major/minor versions. Each computer uses CPU and its own local copy of the built-in dataset; there is no guaranteed speed-up. The coordinator downloads a versioned model bundle; import it on another CNNbuddy computer either by adopting its architecture/settings or only when your current project matches. CNNbuddy validates the metadata and tensor shapes before changing local weights, and keeps a backup of previous weights. Allow TCP 8000 for CNNbuddy coordination and TCP 29500 for training on a trusted private network only. The invite carries a temporary secret, but DDP training traffic/model updates are **not encrypted**. Do not use public Wi-Fi or expose these ports to the internet. This beta has automated protocol tests but has not yet been verified across separate real computers, routers, or firewalls. Existing DDP/Pipeline exports remain available as separate manual workflows.

### Windows — standalone desktop app 🖥️

The standalone Windows installer build is now wired up, but still needs its first successful build and test on a real Windows machine. It is designed to include CNNbuddy's desktop window, web screens, Python runtime, and CPU-only AI engine. People installing the finished `.exe` will not need Python, Node, or the source-code folder. It will be a large installer because the AI engine is included; built-in datasets still download the first time you use them.

To build the installer yourself on Windows, install Python 3.11 and Node 20, then run this in PowerShell from the repo folder:

```powershell
.\scripts\build-standalone-windows.ps1
```

The output is `desktop\dist\CNNbuddy-Setup-*.exe`. The **Standalone Windows app** GitHub workflow also builds it on demand and on `v*` tags. It is **unsigned by default**, so Windows may show a warning; a publisher certificate is needed to sign it. Only install a copy from a source you trust.

CNNbuddy keeps its project and training files in your Windows user folder, separate from the installed app, so an app update does not intentionally erase them. There is no automatic update service yet.

**Developer note:** `install-desktop.bat` and `start-desktop.bat` still launch the older developer setup from a cloned repo; they require `install.bat` first. They are not the standalone route. The standard browser setup remains available too.

### What install.sh does
1. Creates a Python virtualenv in `backend/.venv` and installs **CPU-only PyTorch** + the FastAPI backend.
2. Installs npm dependencies and **builds the frontend** to static files.
3. Smoke-tests the pre-made architectures on *your* machine (1 epoch on a tiny synthetic dataset — adds the ✓ badges in the Combiner; skip with `CNNbuddy_SKIP_BENCH=1`).
4. `./start.sh` then serves app **and** API from one process on port 8000.

## What you can do

- 🎨 **CNN Maker** — a live diagram of your network. Real tensor shapes flow through each block (`28×28×32 → 14×14×32`), learned filters appear as thumbnails after training. Undo/redo (`Ctrl/Cmd+Z`), `Ctrl/Cmd+K` command palette, **139** tools in **8 colour-coded families** the way Scratch groups its blocks — Looking 🔍, Gates ⚡, Shape & size 📐, Attention 🎯, Steady training 🧹, Hold-back 🎲, Deciding 🧠 and Canvas 🟢 — and the colour follows a block from the toolbox onto the canvas and into its settings. Blocks include Conv, Pad, BatchNorm, GroupNorm, ResNet skip blocks, **Bottleneck**, MobileNet-style depthwise and **Inverted Residual**, VGG stacks, Global Average **and Max** Pooling, Pool-to-size, Resize, **Upsample Conv**, **Pixel Shuffle**, **SE channel attention** and **Spatial Attention**, Alpha Dropout and training-only **Noise**.
- 🧬 **Combiner** — snap pre-made architectures together into one new model. ✓ marks architectures that passed a measured smoke test on this machine.
- 🧱 **Layers Editor** — reorder, duplicate, retune every layer precisely; save to **My Models** with automatic versioning (v1, v2, v3…) and a **what-changed diff** between versions.
- 🔐 **Local encrypted vault** — create a passphrase-locked local profile and keep encrypted project snapshots in a hidden per-user file on this PC. No online account, sync server, datasets, weights, or API keys; the passphrase cannot be reset by CNNbuddy. The encrypted file can be copied manually as an offline backup.
- 📊 **Local training** — MNIST / Fashion-MNIST / CIFAR-10 in one click, or **your own files**: image ZIP/folder (one subfolder per class — JPG, PNG, BMP, WEBP, TIFF, GIF, and HEIC when the optional `pillow-heif` plugin is installed) or a CSV where **you** pick the answer column. Built-in extras: **🩺 dataset health check** (corrupt files, class imbalance, size gaps), **🔄 augmentation**, **📉 cosine/step learning-rate schedules**, **⏯ resume from saved weights**, and a **🧪 Check model** pre-flight (builds + one dummy forward pass — catches broken layer orders before you burn GPU/CPU minutes), a **plain-English verdict** after every run ("memorizing vs learning", plateau, overfitting — in human words).
- 📈 **Spreadsheet models (categories *and* numbers)** — upload a CSV, choose the answer column, say whether the answer is a **category** (`churned: yes/no`) or a **number** (`days to deliver`), and train. Word columns become one flag per word (up to 40, rarer ones reported and skipped), numbers are scaled, empty cells are counted, and every scaling factor and word list is learned from the **training rows only** so the held-back check stays honest. Your canvas is used: Dense / Activation / Dropout / BatchNorm blocks are built in your order and picture-only blocks are listed as skipped *with the reason*. The weights are saved next to a recipe of their exact shape (`data/tables/<name>.pt` + `.json`), so 🔎 Use my model can label a new CSV afterwards. Limits: no code export for spreadsheet models, `.xlsx` is not read, 64 MB / 100,000 rows per file, and correlation is not causation.
- 🔥 **Grad-CAM** — see *which pixels* drove the CNN's decision, right in the app. Needs trained weights + a conv layer.
- 🔎 **Use my model** — put the trained model to work. **Pictures:** add a folder or ZIP of your **own** files (no labels needed), press **Run prediction**, and get a CSV spreadsheet back — file, best guess, confidence, next two guesses, and a yes/no *needs review* column; optionally **copy** the pictures into one folder per label (originals untouched), with anything below your review level (default 70%) in a `_needs review` folder for a human. **Spreadsheets:** pick a saved spreadsheet model, add a CSV of new rows, and get your own rows back with the answer filled in — a category with its confidence, second guess and review flag, a number with an *outside the range it learned from* flag. Columns are matched **by name**, so a reordered file with extra columns still works, and a missing learned column stops the run and names itself. Limits: 5,000 pictures / 1 GB per job (25 MB per picture) or 50,000 rows / 64 MB per spreadsheet job, 1–4 CPU threads, last 5 jobs kept. No OCR, no video, folder-sorting is for pictures only, and it all runs on this PC.
- 🤖 **My Agent** — design a chatbot's personality in plain English, then choose OpenAI or a local Ollama model on this PC. OpenAI receives your prompt and may charge; the local option is restricted to loopback URLs. You can import a supported GGUF v2/v3 (up to 8 GiB) into local Ollama after a rough RAM/disk preflight and explicit confirmation; Ollama parses/runs it, and CNNbuddy labels its hash-based import provenance. This is not direct GGUF execution by CNNbuddy or arbitrary PyTorch checkpoint loading. Optional skills can share canvas context, request local CNN training, or predict one selected image using a provenance-checked CNNbuddy model; training and prediction require approval, and a cloud provider may receive the prediction summary (the image stays local). The AES-GCM encrypted Knowledge Pack supports up to 20 TXT/Markdown/CSV/JSON/searchable-PDF files; if enabled, matching passages are sent to the selected provider. In CNNbuddy Desktop, the optional sandbox browser uses a temporary profile, public HTTPS-only destinations, per-action native approvals, and separate approval before sharing untrusted page text with the chat provider. A separate local coding workspace offers bounded file review/editing and encrypted undo, plus an exact-command runner after native approval. That runner uses `shell: false` to start the selected executable directly (a user can still explicitly select a shell program) and is **not a sandbox**: approved commands run as your current user and may access files outside the project or use the network; My Agent cannot invoke the runner or read project files. Scanned PDFs need OCR, which is not built in. The downloadable `my_agent.py` remains standalone and does not include the document pack.
- 🎮 **Game Lab** — watch a CNN learn to play Star Catcher from raw pixels (deep Q-learning, no rules). Checkpoints resume across sessions.
- 💾 **Exports** — runnable **PyTorch** / **Keras** code (real tensor dims), a checked **ONNX inference graph** from matching trained weights, a one-click **runnable training script** (your layers + Train-panel settings baked in), `.pt` weights download, `.cnnbuddy.json` project files. Every export asks which path you want — 🔧 backend (the reference; emits a small class for each branching block you used: `ResidualBlock`, `SEBlock`, `Bottleneck`, `InvertedResidual`, `SpatialAttention`, `GaussianNoise`) or ⚡ quick offline (the plain subset, refuses loudly rather than emitting wrong code). Keras covers the Sequential-safe blocks and refuses the branching ones by name, with the PyTorch export suggested instead, because `Sequential` cannot branch. Exports cover picture models; spreadsheet models train and label inside CNNbuddy but have no code export yet.
- 👥 **Home computer groups (opt-in)** — join by invite; sync messages and files directly on a trusted LAN or over the Internet through a publicly reachable HTTPS peer. History is authenticated-encrypted at rest and Windows uses DPAPI to protect its key; other systems use an owner-only key file. Choose permanent or 24-hour local message retention; temporary mode redacts message bodies and associated local file chunks but peers retain copies already received. Direct Internet peer sync has no operated relay or offline delivery by default and needs public endpoint/firewall setup; the optional in-repo relay (ciphertext only) and UDP hole-punching (unit-tested on local sockets; across real networks still an open manual check) are the fallbacks, not a hosted service. Up to 2,000 feed entries, 100 files, and 512 MiB total per group. Enable with `CNNBUDDY_LAN_GROUPS=1` when starting CNNbuddy.
- 🖧 **Coordinated LAN training (beta, opt-in)** — one coordinator invites 1–4 other PCs, each person reviews and approves, then the coordinator starts or cancels CPU-only DDP training. Built-in datasets only; same PyTorch major/minor required; traffic is not encrypted; real multi-PC LAN testing remains outstanding. Enable with `CNNBUDDY_LAN_TRAINING=1`.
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
- "Scale to billions" is out of scope by design (see 'How big can it scale?'). The beta LAN coordinator is a small trusted-network experiment, not a hosted or internet-routed training service.

## How big can it scale? (honest answer)
- **Built for:** one person, one PC, small-to-medium CNNs — thousands to a few million parameters in practice, datasets from KBs to a few GB (512 MB ZIP per upload, streaming to disk so a big upload never spikes RAM). The parameter ceiling is 10 billion (`CNNBUDDY_MAX_PARAMETERS` can only lower it), and the real limit is memory: the app estimates parameter state before building the model (about 15 MB per million parameters while training), checks estimated training-batch activations against a 512 MiB guard, warns when parameter state would use most of reported RAM, and refuses when either hard guard is exceeded. These estimates do not guarantee that a model will fit or run quickly. Shared training between computers keeps its own much lower 5-million limit.
- **Comfortable examples:** MNIST/Fashion in minutes, CIFAR-10 in tens of minutes, custom image folders with thousands of images — all locally, all private.
- **Not built for:** billion-parameter models, billions of images/samples, or billions of users/requests. That requires a different stack: CUDA torch + DDP/FSDP across nodes, streaming/sharded data (WebDataset-style), a task queue and model registry, and a replicated API behind a load balancer. This repo deliberately ships a local-first single-user app with an optional small trusted-LAN message feature—not a hosted multi-user service.
- **What *is* engineered to hold up:** one-training-at-a-time lock (no `model.pt` races, no self-DOS of your CPU), streaming uploads with atomic swap (a failed upload never destroys your existing dataset), optional background data-loading workers (`CNNbuddy_NUM_WORKERS=2 ./start.sh` — safe on Windows because the default stays 0), 512 MB caps on image ZIPs / 64 MB on CSVs, CPU-only wheels.
- **Scaling path if you ever outgrow it:** install a CUDA build of torch on an NVIDIA machine and the backend picks the GPU automatically (installer ships CPU wheels on purpose); then DDP/FSDP and streaming datasets are the real milestones — that's Phase 2+ territory, not a flag to flip.

## Architecture
- `frontend/` — React + TypeScript + React Flow, custom cream theme; built to `frontend/dist` and served by the backend (vendor chunks split: react / flow / recharts)
- `backend/` — FastAPI + PyTorch; training streams NDJSON; the whole app runs from one process on `:8000`
- `scripts/` — `make_toy_dataset.py` (deterministic synthetic set), `benchmark_presets.py` (1-epoch smoke test of every preset)
- `shared/dataset_meta.json` — single source of truth for built-in dataset shapes (imported by both the TS canvas and the Python simulator). `scripts/check_simulators.py` proves the two shape simulators agree, case by case.
- No remote database, telemetry, online accounts, or cloud. Project state stays in browser storage unless you choose Save in the Local encrypted vault, which writes only an encrypted project file to per-user app-data on this PC.

## Development
```bash
# tests (no torch needed — exporter/shape contracts only)
pip install -r backend/requirements-dev.txt
python -m pytest backend/tests -q

# frontend contract checks (offline, no backend)
cd frontend && npm run check:quick-export && npm run check:file-safety && npm run check:agent-tools

# shape-simulator parity (TS ↔ Python ↔ C++), 13 layer-stack cases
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
- [x] Phase 2 first step: opt-in groups with encrypted local history, temporary local retention, resumable encrypted file chunks, invite-code join, on-demand LAN discovery, and direct HTTPS peer connections. Wave 1 added signed usernames, moderator bans, an optional in-repo ciphertext-only relay, UDP hole-punching and the username/block/report UI — all unit-tested; the optional relay and real cross-network deployment remain manually unverified (checklist 32/34).
- [x] Phase 2: encrypted-at-rest storage for local messages (authenticated-encrypted group state; DPAPI protects the key on Windows) and My Agent knowledge-pack text (AES-GCM encrypted; DPAPI key protection on Windows and an owner-only sidecar file on other systems).
- [ ] Phase 2 next: group model/training sharing; native desktop packaging (Tauri) if Electron's weight becomes a problem; verified desktop-game bridge
- [ ] Phase 3: More layers, templates, model hub

The original plan is [PLAN.md](./PLAN.md) at the top of this folder — the v1 planning document from 2026-11-28, which says at its own top that parts of it are now outdated; read it for history, not for what is true today. For today's truth: [docs/PRODUCT_VISION.md](docs/PRODUCT_VISION.md) (what to build next and why anyone would pay for it, with the agreed stage table — stage 2c, the printable one-page report and spreadsheet code export, is next), [docs/ROADMAP_2_AUDIT.md](docs/ROADMAP_2_AUDIT.md) (the CNNbuddy 2.0 wishlist checked item by item against this code), and [docs/WHATS_MISSING.md](docs/WHATS_MISSING.md) (what has never been claimed).

## License
MIT

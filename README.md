# CNNbuddy 🧠

> Build AI / CNNs visually — drag & drop layers, no coding needed. Trains locally with PyTorch. Exports to Keras/TensorFlow. Your data never leaves your PC.

**Status:** v1.1 — full-stack MVP + CNN Inspector + Game Lab (reinforcement learning)

## Quick Start

### 1) Frontend (the app you see)
```bash
cd frontend
npm install
npm run dev        # http://localhost:5173
```

### 2) Backend (the PyTorch engine)
```bash
cd backend
pip install -r requirements.txt
python main.py     # http://localhost:8000
```

> The UI also runs in **demo mode** without the backend (simulated training). Built-in datasets download on first use (needs internet).

## What you can do
- 🎨 **CNN Canvas** — not a layer list: a live diagram of your network. Each block shows what the layer does, the real tensor shape flowing through (e.g. `28×28×32 → 14×14×32`), and — once you train — the network's **actual learned filters as thumbnails** directly on the canvas, plus parameter count and a "trained weights" badge. Drag blocks anywhere; they stay where you put them.
- 📊 **Local training** — CPU/GPU auto-detect. Live loss & accuracy + **validation accuracy**. One click: MNIST / Fashion-MNIST / CIFAR-10, or **your own files**:
  - 📦 Images ZIP or 🗂️ image folder (one subfolder per class)
  - 📄 CSV with the label in the last column
- 🎮 **Game Lab** — a practice arena where a CNN learns to play **Star Catcher** from raw pixels alone (deep Q-learning, no rules, no labels). Start it and watch the reward curve climb; checkpoints save to `backend/data/rl/` so training resumes overnight. When it plays expertly, export the policy as **Keras/TensorFlow .py**, **PyTorch .py**, or raw **.pt weights**.
  - Want it on a real desktop app/game instead? That hook exists (`app/rl/desktop_bridge.py`) but is **off by default and unverified on real machines** — it requires `CNNbuddy_ALLOW_DESKTOP=1`, `pip install mss pyautogui`, a display, and your explicit opt-in. Built-in game works everywhere.
- 💾 **Projects** — autosave in the browser, Save/Load `.cnnbuddy.json`, Export runnable **PyTorch / Keras** code (real tensor dims computed — the exported code runs as-is).
- 📖 **Guide** & ❓ **FAQ** — built in, served by the backend (works offline too). Every layer explained in plain words, troubleshooting included.

## Honest limitations
- Built-in datasets need internet on first download; demo mode covers offline use.
- The desktop/desktop-game bridge is experimental and untested on real displays — the built-in game is the supported path.
- Pre-trained Star Catcher weights are not bundled; press ▶ Start and give it ~150 episodes (≈2 min on CPU) to reach expert play.
- Export assumes the standard input sizes (MNIST/Fashion 28², CIFAR 32², custom images 64²).

## Architecture
- `frontend/` — React + TypeScript + React Flow (custom CNN nodes), cream ChatGPT-style theme
- `backend/` — FastAPI + PyTorch; training streams NDJSON; RL runner streams frames/metrics

## Roadmap
- [x] Phase 1: Visual builder + local training + custom datasets + Guide/FAQ
- [x] Phase 1.1: CNN Inspector (weights on canvas) + Game Lab (RL) + export fixes
- [ ] Phase 2: Groups + peer-to-peer compute sharing; desktop packaging (Tauri); verified desktop-game bridge
- [ ] Phase 3: More layers, templates, model hub

See [PLAN.md](./PLAN.md) for the full plan.

## License
MIT

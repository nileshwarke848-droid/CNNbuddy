# CNNbuddy 🧠

> Build AI / CNNs visually — drag & drop layers, no coding needed. Trains locally with PyTorch. Exports to Keras/TensorFlow. Your data never leaves your PC.

**Status:** v1.0 — full-stack MVP (visual builder + local training + your own datasets + in-app Guide & FAQ)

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

> The UI also runs in **demo mode** without the backend (simulated training) — but start the backend for real PyTorch training. Built-in datasets download automatically on first use (needs internet).

## What you can do
- 🧱 **Visual builder** — Conv2D, Activation, MaxPool, BatchNorm, Dropout, Flatten, Dense. Click a layer to edit it, ▲▼ to reorder, canvas shows your model live.
- 📊 **Local training** — CPU or GPU auto-detected. Sliders for epochs / batch size / learning rate / optimizer. Live loss & accuracy graphs.
- 📁 **Datasets** — built-in MNIST, Fashion-MNIST, CIFAR-10 (one click) + **your own files**:
  - 📦 Images ZIP or 🗂️ image folder — one subfolder per class (`cats/`, `dogs/` …). Classes auto-detected, 80/20 train/test split.
  - 📄 CSV — header row, label in the last column. Trains a compact MLP on the numeric features.
  - Everything is stored locally in `backend/data/` and never leaves your machine.
- 💾 **Projects** — autosaves in the browser, or Save/Load as `.cnnbuddy.json`.
- 📤 **Export** — PyTorch `.py` and Keras/TensorFlow `.py`, ready to run anywhere.
- 📖 **Guide & ❓ FAQ** — built into the app (served by the backend, with offline fallback). Plain-language explanations of every layer, step-by-step tutorial, and troubleshooting for when training goes wrong.

## Architecture
- `frontend/` — React + TypeScript + React Flow canvas (Vite)
- `backend/` — FastAPI + PyTorch; streams training progress as NDJSON

## Roadmap
- [x] Phase 1: Visual builder + local training + custom datasets + Guide/FAQ
- [ ] Phase 2: Groups + peer-to-peer compute sharing
- [ ] Phase 3: More layers, templates, desktop packaging (Tauri)

See [PLAN.md](./PLAN.md) for the full plan.

## License
MIT

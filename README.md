# CNNbuddy 🧠

> Build AI / CNNs visually — drag & drop layers, no coding needed. Runs locally. Later: form groups & share compute power.

**Status:** Phase 1 MVP — Visual Builder + Local Training ✅ (working prototype)

## Quick Start

### Frontend (UI)
```bash
cd frontend
npm install
npm run dev        # opens http://localhost:5173
```

### Backend (PyTorch training)
```bash
cd backend
pip install -r requirements.txt
python main.py     # runs on http://localhost:8000
```

> The UI works in **demo mode** even without the backend (simulated training). Start the backend for real PyTorch training on MNIST / Fashion-MNIST / CIFAR-10.

## What you can do (v1)
- 🧱 Drag & drop layers: Conv2D, Activation, MaxPool, BatchNorm, Dropout, Flatten, Dense
- 🎨 Visual canvas — click any layer to edit its settings
- 📊 Train locally with live loss/accuracy graphs
- 💾 Save / Load projects (.json)
- 📤 Export code: PyTorch `.py` + Keras/TensorFlow `.py`
- 📁 Datasets: MNIST, Fashion-MNIST, CIFAR-10 (built-in)

## Roadmap
- [x] Phase 1: Visual builder + local training
- [ ] Phase 2: Groups + peer-to-peer compute sharing
- [ ] Phase 3: More layers, templates, desktop packaging (Tauri)

See [PLAN.md](./PLAN.md) for the full plan.

## License
MIT

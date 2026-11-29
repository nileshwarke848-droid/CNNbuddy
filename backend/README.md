# backend/ — the engine room

Plain words: the Python side that does the math. If the frontend is the **face**, this folder is the **body**. Everything here runs on your machine; nothing here talks to the internet except downloading built-in datasets the first time (and only if you press the button).

## Files, one line each

| File | What it does (plain words) |
|---|---|
| `main.py` | The front door. Defines every web address the app answers (`/api/train/stream`, `/api/upload-dataset`, `/api/guide`, `/api/about`, …). Serves the built frontend on the same port. |
| `app/train.py` | The training gym. Builds a PyTorch model from your canvas layers, runs the loop, streams progress lines back, saves weights. One-at-a-time lock included. |
| `app/model.py` | The model factory: turns layer settings into actual neural-network blocks (Conv2D etc.). |
| `app/shapes.py` | The shape simulator in Python (a sibling of the TypeScript one) — predicts `28×28×32`-style shapes, validates layer order before training. |
| `app/datasets.py` | Dataset loaders: MNIST/Fashion/CIFAR ✓, your image folders/ZIPs ✓, your CSVs ✓, augmentation, train/val split. |
| `app/gradcam.py` | Grad-CAM: computes which pixels drove the decision, returns an overlay image. |
| `app/weights.py` | Saves/loads `.pt` weight files; resume-training support. |
| `app/export.py` | Server-side export helpers (backend reference exporter). |
| `app/content.py` | The Guide + FAQ + About text the backend serves. Edit **together** with `frontend/src/lib/content.ts`. |
| `app/group_scale.py` | Reference algorithms for groups at scale: fanout tree, consistent hashing, CRDT membership, join-storm limits, capacity planner. Tested; not a live service. |
| `app/p2p.py` | Reference P2P gossip core: stability-gated peer discovery, signed append-only feeds, anti-entropy sync. Tested; not a live network. |
| `app/rl/` | The Game Lab brain: DQN (deep Q-network [an AI that learns by trial and reward]) for training the canvas agent to play Star Catcher, checkpointing, optional desktop bridge (off by default). |
| `data/` | Where datasets and saved weights live at runtime. **Gitignored** — your private data never gets committed by accident. |
| `tests/` | The receipts: shape contracts, export smoke tests, group algorithms, P2P feeds — all pure functions, no torch required (`python -m pytest tests -q`). |

## Running it alone

```bash
pip install -r requirements.txt   # plus the CPU torch wheels noted at the top of requirements.txt
python main.py                    # serves on :8000
```

## Contract the frontend depends on

- Training progress = newline-delimited JSON (NDJSON) on `/api/train/stream` — one object per line, `type: progress | verdict | error | …`.
- Uploads stream to temp files first, validate, then atomic-swap into place — a failed upload never destroys your existing dataset.
- `CNNbuddy_NUM_WORKERS=2` enables background data loading if your machine tolerates it (default 0 = Windows-safe).
- `CNNbuddy_SKIP_BENCH=1` skips the preset smoke test during install.

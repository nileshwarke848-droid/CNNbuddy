# CNNbuddy — Full Plan (v1)

> A desktop app where anyone can build a CNN (Convolutional Neural Network) by dragging and dropping layers — no coding needed. It trains locally on your own PC. Later, friends can form groups and share their PCs' power to train bigger models together.

**Owner:** nileshwarke848-droid
**Status:** This is the original v1 planning document; some planned items are now outdated. The v1 visual builder/local-training app has since been implemented; use `README.md`, `docs/WHAT_IT_CAN_DO.md`, and `docs/WHATS_MISSING.md` for current shipped features and remaining work. The opt-in LAN message-group feature is the first delivered Phase 2 step. The proposed next product direction is recorded in [docs/PRODUCT_VISION.md](docs/PRODUCT_VISION.md); it is a roadmap, not a claim that those features are already built. Current product direction remains local-first: no hosted CNNbuddy servers or online accounts; the optional local encrypted vault is a per-PC profile and project file.
**Date:** 2026-11-28 (original planning date)

---

## 1. Your Choices (locked in)

| # | Decision | Your pick | What it means in plain English |
|---|----------|-----------|-------------------------------|
| 1 | Platform | **B) Desktop app** | Users install an app on Windows/Mac/Linux (like VS Code). Not a website. |
| 2 | ML engine | **PyTorch for training + export to Keras/TensorFlow** | We train in PyTorch (best for CNNs), but users can export the finished model to TensorFlow/Keras format too. Best of both worlds. |
| 3 | Group compute | **A) Peer-to-peer** (Phase 2) | Each friend's PC trains a small part of the job, then they share results. No expensive cloud server needed. |
| 4 | First version | **A) Visual builder + local training only** | Groups come in v2. We ship something useful fast, then add sharing. |

---

## 2. What is a CNN? (30-second explanation)

A CNN is a type of AI that learns from images — like teaching a computer to recognize cats, dogs, handwritten numbers, or medical scans.

Think of it like a **factory assembly line**:

- Raw image goes in at one end
- Each layer does one small job (find edges → find shapes → find faces → make a guess)
- Final answer comes out: "This is a cat! 95% sure."

**CNNbuddy lets you build that assembly line by dragging blocks, instead of writing code.**

---

## 3. The Layers — Explained Simply

These are the building blocks you drag and drop. You don't need to memorize them — the app will show a plain-English description for each one.

| Layer | Simple analogy | What it does | When to use it |
|-------|---------------|--------------|----------------|
| **Input** | The front door | Where the image enters. You set image size (e.g. 32×32 pixels, 3 colors RGB). | Always first. App adds this automatically. |
| **Conv2D** (Convolution) | A magnifying glass scanning for patterns | Slides small filters over the image to detect edges, corners, textures. This is the "brain" of a CNN. | Start of almost every CNN. Stack 2-4 of these. |
| **Activation (ReLU)** | A gatekeeper | Decides "is this pattern important?" Turns negative numbers to 0, keeps positives. Makes learning possible. | Right after every Conv2D. App can auto-add it. |
| **MaxPool** (Pooling) | Shrinking the photo | Makes the image smaller by keeping only the strongest signal in each small area. Faster + less memory. | After Conv blocks to shrink size. |
| **BatchNorm** | Tidying up | Normalizes numbers so training is stable and faster. Like keeping all workers on the same schedule. | After Conv, before Activation. Optional but helpful. |
| **Dropout** | Randomly turning off some workers | During training, randomly disables some neurons so the model doesn't memorize. Prevents overfitting. | Before the final decision layers. |
| **Flatten** | Unrolling a rolled mat | Converts the 2D image grid into a single long list of numbers so the next layer can read it. | Once, right before Dense layers. |
| **Dense** (Fully Connected) | The decision maker | Every number talks to every next number. This is where the model makes its final guess. | At the end, to classify (cat/dog/bird...). |
| **Output (Softmax)** | The final answer | Converts guesses into percentages that add up to 100%. E.g. Cat 90%, Dog 7%, Bird 3%. | Always last. App adds this automatically. |

**v1 layer list (locked):** Input, Conv2D, Activation (ReLU/Softmax/Sigmoid), MaxPool, BatchNorm, Dropout, Flatten, Dense, Output.

**Later (v2+):** GlobalAveragePooling, AveragePooling, ConvTranspose, Residual blocks, etc.

> "No limits" = users can add as many layers as they want, in any order (with smart warnings if the order doesn't make sense, e.g. Dense before Conv).

---

## 4. Datasets & Files — Explained Simply

**Dataset = the examples the AI learns from.** Like showing a child 1,000 photos of cats and saying "this is a cat" each time.

Users need to train on **their own files**, downloaded to their PC. So v1 must handle:

### Built-in datasets (one click, no download needed)
- **MNIST** — 70,000 handwritten digits (0-9). Perfect for testing.
- **Fashion-MNIST** — clothes (shirts, shoes, bags).
- **CIFAR-10** — 60,000 small color photos (animals, vehicles). The classic CNN test.

### User's own files (drag & drop into the app)
| File type | Example | How it works |
|-----------|---------|--------------|
| **Folder of images** | `my_cats_dogs/cat1.jpg, dog1.jpg...` | User picks a folder. App reads subfolders as classes (folder name = label). |
| **CSV file** | `data.csv` with image paths or pixel values | For tabular / pre-processed data. |
| **ZIP file** | `my_dataset.zip` | App unzips and reads it automatically. |
| **Single image folder + labels.csv** | images + a CSV saying which is which | For custom labeling. |

**How it works in the app:**
1. User clicks "Load Dataset" → drags their folder/ZIP/CSV in
2. App shows a preview: "I found 2,450 images in 5 classes: cat, dog, bird..."
3. App splits it automatically: 80% for training, 20% for testing
4. User clicks Train. Done.

> No coding. No file-format headaches. If it looks like images or a CSV, CNNbuddy handles it.

---

## 5. Training — How It Runs Locally

- **Engine:** PyTorch (runs on CPU, uses GPU automatically if available — NVIDIA/CUDA)
- **User controls (simple sliders, no code):**
  - Epochs (how many times to go through the data) — default 10
  - Batch size (how many images at once) — default 32
  - Learning rate — default 0.001
  - Optimizer — Adam (default) / SGD
- **Live feedback:** Loss & accuracy graphs update in real-time, progress bar, ETA
- **Results:** Final accuracy, per-class report, confusion matrix, sample predictions
- **Save/Load:** Save model to `.pt` (PyTorch), `.onnx` (universal), `.keras` / TensorFlow SavedModel (export), or export as **Python code** (`.py`) that the user can run themselves

**Export options (your request):**
- ✅ PyTorch `.pt` / `.pth`
- ✅ ONNX `.onnx` (works everywhere)
- ✅ Keras / TensorFlow `.keras`
- ✅ Plain Python code (PyTorch + Keras versions)

---

## 6. Group Compute Sharing (Phase 2 — Peer-to-Peer)

**Idea in plain English:** Training a big model takes a long time on one PC. So friends form a **Group**, and each PC does a small piece of the work, then they combine results.

**How it will work (v2):**
1. One user creates a Group and shares a Group Code (e.g. `CAT-4821`)
2. Friends join with the code
3. Group leader builds a model and clicks "Train with Group"
4. The dataset is split into shards — each PC trains on its shard for a few steps
5. PCs send their updated weights to each other (encrypted, over the internet)
6. Weights are averaged → everyone gets a better model → repeat until done
7. Final model is saved on everyone's PC

**Tech (planned):** WebRTC / libp2p for peer connections, PyTorch Distributed for weight sync. No central server = free to run, private by default.

> This is Phase 2. We will NOT build it until v1 works. It's the hardest part.

---

## 7. Tech Stack

| Part | Choice | Why |
|------|--------|-----|
| Desktop shell | **Tauri** (Rust) — preferred, tiny & fast. Fallback: Electron if needed. | Small install size, secure, modern. |
| Frontend UI | **React + TypeScript** | Best for drag-and-drop canvas (React Flow). |
| Visual canvas | **React Flow** | Industry standard for node-based editors (like n8n, ComfyUI). |
| Backend / Training | **Python 3.11 + PyTorch + FastAPI** | Bundled inside the desktop app. Tauri talks to Python via local API. |
| Data viz | **Recharts / Plotly** | Live loss/accuracy graphs. |
| Packaging | **PyInstaller** (Python) + **Tauri bundler** | One installer for Win/Mac/Linux. |

**Architecture (simple):**
```
┌─────────────────────────────────────────┐
│  Desktop App (Tauri)                    │
│  ┌──────────────┐    ┌────────────────┐ │
│  │ React UI     │◄──►│ Python Backend │ │
│  │ (drag-drop)  │    │ (PyTorch train)│ │
│  └──────────────┘    └────────────────┘ │
└─────────────────────────────────────────┘
         │ (Phase 2)
         ▼
   Peer connections between friends' PCs
```

---

## 8. Roadmap

### Phase 1 — MVP (build first) ✅
- [ ] Desktop app shell (Tauri + React) that opens and runs
- [ ] Drag-and-drop canvas: add/remove/reorder layers, edit params in side panel
- [ ] v1 layers: Conv2D, Activation, MaxPool, BatchNorm, Dropout, Flatten, Dense
- [ ] Dataset loader: built-in MNIST/Fashion/CIFAR-10 + drag-drop folder/ZIP/CSV
- [ ] Train locally with PyTorch (CPU + GPU auto-detect), live graphs
- [ ] Save/Load project (JSON) + Export model (.pt, .onnx, .keras, .py code)
- [ ] Results view: accuracy, loss curves, confusion matrix

### Phase 2 — Groups & Sharing
- [ ] Accounts (local + optional cloud sync)
- [ ] Create/join Groups with a code
- [ ] Peer-to-peer distributed training
- [ ] Group chat / shared model library

### Phase 3 — Polish
- [ ] More layers (Residual, Attention, etc.)
- [ ] Model zoo (templates: LeNet, VGG-mini, ResNet-mini)
- [ ] Auto-suggest layers / hyperparameter tuning
- [ ] Plugins / custom layers

---

## 9. What "No Limits" Means

- No limit on number of layers
- No limit on dataset size (limited only by your PC's disk/RAM)
- No limit on training time
- No paywall, no cloud required — everything runs on your machine
- Open source (MIT license)

---

## 10. Next Step

Confirm this plan, then we build **Phase 1, Step 1**: the desktop app shell + drag-drop canvas with the 7 v1 layers.

No coding needed from you — I'll write it all. You just test it and tell me what feels wrong.

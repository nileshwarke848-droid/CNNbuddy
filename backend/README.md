# backend/ — the engine room

Plain words: the Python side that does the math. If the frontend is the **face**, this folder is the **body**. Training and file processing run on your machine. If you choose OpenAI, My Agent forwards your chat (and opted-in knowledge passages) to OpenAI; optional LAN features contact peers you configure; built-in datasets download only when you choose them. CNNbuddy has no hosted account, telemetry, or general-purpose cloud service.

## Files, one line each

| File | What it does (plain words) |
|---|---|
| `main.py` | The front door. Defines the app's API (`/api/train`, `/api/datasets/upload-*`, `/api/agent/local-models`, `/api/agent/knowledge/*`, `/api/local-vault/*`, `/api/guide`, `/api/about`, …). Serves the built frontend on the same port. |
| `app/train.py` | The training gym. Builds a PyTorch model from your canvas layers, runs the loop, streams progress lines back, saves weights. One-at-a-time lock included. |
| `app/model.py` | The model factory: turns layer settings into actual neural-network blocks (Conv2D etc.). |
| `app/shapes.py` | The shape simulator in Python (a sibling of the TypeScript one) — predicts `28×28×32`-style shapes, validates layer order before training. |
| `app/paths.py` | Chooses where shared read-only files and writable user data live. Source installs keep their existing folders; the standalone Windows app writes projects, datasets, and weights under the Windows user profile so updates do not overwrite them. |
| `app/datasets.py` | Dataset loaders: MNIST/Fashion/CIFAR ✓, your image folders/ZIPs ✓ (JPG/PNG/BMP/WEBP/TIFF/GIF, plus HEIC via the optional `pillow-heif`), your CSVs ✓ (spec-driven row reader), augmentation, train/val split. |
| `app/tables.py` | **Spreadsheet models, PyTorch-free**: reads a CSV, decides category vs number, turns word columns into flags and scales numbers (all learned from the training rows only), saves/loads the recipe next to the weights, checks a new file against it, and writes labelled results row-by-row. |
| `app/image_formats.py` | Which picture extensions are accepted, the HEIC plugin check, the Grad-CAM decoded-pixel ceiling, and the plain-English refusal for anything else. |
| `app/gradcam.py` | Grad-CAM: computes which pixels drove the decision, returns an overlay image. |
| `app/predict.py` | **Use my model** (batch prediction): stages the user's own pictures *or* a CSV in a job folder, runs the trained model over them, writes a results spreadsheet, and can copy — never move — pictures into one folder per label. Spreadsheet runs rebuild the trained network from its saved recipe and stream the labelled rows out. The PyTorch part is imported lazily, so the limits, CSV, ZIP-safety and sorting logic are unit-tested without the AI engine. |
| `app/weights.py` | Saves/loads `.pt` weight files; resume-training support. |
| `app/export.py` | Server-side export helpers (backend reference exporter). |
| `app/content.py` | The Guide + FAQ + About text the backend serves. Edit **together** with `frontend/src/lib/content.ts`. |
| `app/group_scale.py` | Reference algorithms for groups at scale: fanout tree, consistent hashing, CRDT membership, join-storm limits, capacity planner. Tested; not a live service. |
| `app/p2p.py` | Reference P2P gossip core: stability-gated peer discovery, signed append-only feeds, anti-entropy sync. Tested; not a live discovery network. |
| `app/lan_groups.py` | Opt-in home-network groups: create/join with an invite code, request nearby-computer discovery over UDP, write signed messages, and manually sync over HTTP with authenticated encryption. Local group history is also authenticated-encrypted; Windows protects its key with DPAPI, and other systems use an owner-only key file. |
| `app/knowledge_pack.py` | Keeps extracted text from selected documents in an authenticated-encrypted local JSON file, splits it into passages, and finds word-matching passages for My Agent. It does not train a model or send data to an AI provider itself. |
| `app/local_models.py` | Read-only Ollama model discovery restricted to loopback, with redirects refused and response limits, so My Agent can select an installed local model without exposing a generic URL fetcher. |
| `app/gguf_import.py` | Bounded GGUF v2/v3 header check, SHA-256 staging, rough local RAM/disk estimates, loopback-only Ollama blob/create calls, and a small provenance receipt that excludes the original filename/path. Ollama remains the parser/runtime for the model. |
| `app/model_metadata.py` | Schema-2 CNNbuddy model provenance sidecars bind the weights digest to the canvas, dataset, and ordered class-label digest; stale or legacy sidecars fail closed. |
| `app/provider_urls.py` | Validates My Agent destinations: OpenAI over HTTPS or Ollama on loopback only; arbitrary provider URLs are refused before a network request. |
| `app/local_vault.py` | Optional local profile and encrypted project snapshots. Scrypt derives an AES-GCM key from the user passphrase; the encrypted file lives in per-user app-data. No remote identity, sync, or recovery service. |
| `app/rl/` | The Game Lab brain: DQN (deep Q-network [an AI that learns by trial and reward]) for training the canvas agent to play Star Catcher, checkpointing, optional desktop bridge (off by default). |
| `data/` | Where datasets, saved weights, group data, and the authenticated-encrypted `knowledge_pack.json` live at runtime. Its separate key is protected by Windows DPAPI on Windows and stored in an owner-only sidecar file elsewhere. **Gitignored** — your private data never gets committed by accident. The encrypted local vault instead lives in the OS per-user app-data directory. |
| `tests/` | The receipts: shape contracts, export smoke tests, group algorithms, P2P feeds — all pure functions, no torch required (`python -m pytest tests -q`). |

## Running it alone

```bash
pip install -r requirements.txt   # plus the CPU torch wheels noted at the top of requirements.txt
python main.py                    # serves at http://127.0.0.1:8000
```

The backend listens on loopback by default. Enabling `CNNBUDDY_LAN_GROUPS=1` or `CNNBUDDY_LAN_TRAINING=1` opens the listener for those opt-in peer features; other API routes still accept only a local CNNbuddy browser request. CORS allows only the known loopback UI origins and the headers the app uses—never a wildcard origin. My Agent forwards chat to exactly `https://api.openai.com` for the cloud option or to a validated loopback Ollama address for the local option; arbitrary HTTP(S) provider URLs, redirects, LAN hosts, and metadata addresses are refused. Set `CNNBUDDY_HOST` explicitly only when you understand the network exposure.

## Contract the frontend depends on

- Training progress = newline-delimited JSON (NDJSON) from `POST /api/train` — one object per line, with `type: log | epoch | done | error`.
- Image ZIP/folder imports stream to staging files, validate, then atomic-swap into place. CSV/XLSX imports read at most 64 MiB plus one byte, stage the converted output, and replace the active CSV only after validation succeeds.
- The ASGI body guard also caps CSV upload requests at 65 MiB and Grad-CAM requests at 26 MiB even when `Content-Length` is absent. Grad-CAM reads at most 25 MiB of image data and checks the 40-megapixel ceiling before decoding.
- `CNNbuddy_NUM_WORKERS=2` enables background data loading if your machine tolerates it (default 0 = Windows-safe).
- `CNNbuddy_SKIP_BENCH=1` skips the preset smoke test during install.
- `CNNBUDDY_LAN_GROUPS=1` opts into local LAN message groups. Default is off. Group-view routes accept only loopback requests from the local CNNbuddy screen; the one remote exchange route requires an authenticated encrypted group envelope. Peer addresses must be private or loopback IPs. Messages are authenticated-encrypted in transit and group state is authenticated-encrypted at rest; Windows protects its key with DPAPI, and other platforms use an owner-only key file.
- `CNNBUDDY_LAN_TRAINING=1` opts into the CPU-only, consent-based LAN DDP coordinator. It supports 2–5 computers, built-in MNIST/Fashion-MNIST/CIFAR-10 datasets, matching PyTorch major/minor versions, TCP 8000 for coordination, and TCP 29500 for Gloo training. Training traffic is not encrypted; restrict it to a trusted private LAN. Protocol and bundle-metadata tests pass, but real tensor installation and a multi-computer PyTorch run are not yet verified in this environment.
- `CNNBUDDY_LOCAL_VAULT_PATH` optionally overrides the hidden local vault file path. The default is `%APPDATA%/CNNbuddy/` on Windows, `~/Library/Application Support/CNNbuddy/` on macOS, and `$XDG_DATA_HOME/CNNbuddy/` (or `~/.local/share/CNNbuddy/`) on Linux. Keep the passphrase private; there is no password reset or server-side recovery.
- My Agent's `/api/agent/knowledge/*` routes accept only requests from CNNbuddy on this computer. They extract text locally and search it; matching passages are included in chat only when the user opts in. The extracted text is stored authenticated-encrypted in `data/knowledge_pack.json`; Windows protects the separate key with DPAPI, and other platforms use an owner-only sidecar key file.
- `GET /api/agent/gguf-preflight` reports a rough local RAM estimate and a conservative disk allowance for the multipart spool, CNNbuddy staging copy, Ollama model blob, and margin. `POST /api/agent/gguf-import` repeats the v2/v3 header/resource checks, stages and hashes one `.gguf`, sends it only to a loopback Ollama blob/create API, then removes CNNbuddy's staged copy. It never runs a shell importer; Ollama parses/runs the model and may retain its own copy. The real Ollama path has not yet been manually tested.

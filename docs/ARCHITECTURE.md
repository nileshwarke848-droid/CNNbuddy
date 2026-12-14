# How CNNbuddy works inside (the map)

For beginners with curiosity. Every term in brackets = plain meaning.

## The three residents

```
Your browser  ←→  your backend  ↔  your disk
(the face)        (the engine)
```

1. **Frontend** [the face: the web page] — a single-page app [one page that rewrites itself instead of loading new pages] built with React [the library that draws it] + TypeScript [JavaScript with type labels that catch mistakes early]. It holds: the canvas (React Flow [a diagramming library that gives you blocks you can wire together]), the graphs (Recharts [the charting library]), the Guide/FAQ, the command palette (`⌘K` / `Ctrl+K`), My Agent's chat, and a separate desktop-only coding workspace. Browser and local-file tools are not exposed to an ordinary web session.
2. **Backend** [the engine room] — a FastAPI app [FastAPI = a Python web framework for APIs; API = the contract of what the frontend may ask the backend to do]. It runs PyTorch [the library that actually does the math of neural networks] on your CPU (or GPU if you install a CUDA [NVIDIA's GPU math platform] build).
3. **Disk** — datasets and weights in `backend/data/`; current canvas state in browser storage; optional project snapshots in a hidden per-user file encrypted with a passphrase-derived key. The local vault is not a cloud account or a remote database.

## The life of a training run (the heartbeat)

1. You press ▶ Train. The browser POSTs to `/api/train` [sends the request to the backend saying "train this"].
2. The backend runs the loop: for each **batch** [a group of, say, 32 pictures] → forward pass [the network guesses] → loss [scores how wrong] → backward pass [computes which knobs to adjust] → update. Each epoch [one full pass over the dataset] prints one line.
3. Those lines stream back as **NDJSON** (newline-delimited JSON [one JSON object per line]) and the browser appends them to the graphs live.
4. Afterwards the backend writes verdicts (learning vs memorizing), optionally saves weights [the learned numbers] to `backend/data/`.

## One process, one port

`./start.sh` runs everything on **:8000** — the backend serves the built frontend **and** the API from one Python process. No nginx [a web server], no Docker [a container manager — deliberately not used], nothing else. That's why install can be 2 commands.

## The two worlds must never disagree

Some things exist twice: the backend serves the Guide/FAQ text, and the frontend embeds a **fallback copy** (`frontend/src/lib/content.ts`) so the UI still works with no backend (demo mode). Both copies are edited together — see `CONTRIBUTING.md`. The same applies to **simulator parity**: TypeScript and Python each compute tensor shapes for the canvas — `scripts/check_simulators.py` proves TS, Python, and the native C++ simulator agree on 13 tricky stacks in CI; the sandbox can run only the TS/Python legs until the C++ target is built.

## What the files are (5-line tour)

- `backend/main.py` — the API server: routes for training, uploads, datasets, guide, health check.
- `backend/app/train.py` — the training loop + graphs; guarded by a one-at-a-time lock.
- `backend/app/datasets.py` — built-in datasets + your custom folders/CSVs.
- `backend/app/group_scale.py` — tested reference algorithms for groups at scale (see [GROUPS_AT_SCALE.md](./GROUPS_AT_SCALE.md)).
- `backend/app/p2p.py` — tested reference P2P gossip core (see [P2P_GOSSIP_MESSAGES.md](./P2P_GOSSIP_MESSAGES.md)).
- `backend/app/lan_groups.py` — opt-in groups with invite-code membership, on-demand UDP discovery, signed feeds, encrypted local state, permanent/24-hour local retention, and direct peer sync over LAN HTTP or public HTTPS. `backend/app/lan_files.py` adds resumable encrypted chunks with signed SHA-256 receipts. Windows DPAPI protects the local state key; other systems use an owner-only key file. HTTPS requirements, DNS private-address checks, request limits, and local-UI-only management routes reduce misuse.
- `backend/app/local_vault.py` — local-only profile/passphrase and project snapshots encrypted with Scrypt + AES-GCM in a per-user app-data file. The derived key is kept in the local backend process only while unlocked; there is no remote service or recovery path.
- `backend/app/gguf_import.py` — bounded, hash-checked GGUF staging and loopback-only Ollama import; Ollama remains the parser/runtime, and model provenance is stored locally.
- `desktop/workspace.js` and `desktop/command-runner.js` — native-confirmed file edits/undo and exact-command execution. The runner starts the selected executable with `shell: false` and does not request elevation (an approved shell program can still run shell commands), but is not a sandbox and can access what the current user can access.
- `desktop/sandbox-browser.js` — temporary Electron browser session with a narrow action API, public-HTTPS URL policy, untrusted page snapshots, and native approvals.
- `frontend/src/lib/types.ts` — layer definitions + the code generators (PyTorch/Keras/training scripts/DDP/pipeline exports).
- `frontend/src/components/GuideView.tsx` — the Guide the app renders.
- `shared/dataset_meta.json` — the single truth for dataset shapes.

## Deliberate non-architecture (things we refuse to add)

No remote database, online login, or cloud sync. The optional local vault adds a local passphrase gate and encrypted project file—not a SQL service or an account on a CNNbuddy server. No message queue [one training at a time by design], no microservices [one local process is the feature], no telemetry [trust > analytics]. My Agent's cloud proxy is allowlisted to OpenAI over HTTPS; its local model requests are loopback-only. The API also restricts CORS to known local CNNbuddy UI origins and required headers.

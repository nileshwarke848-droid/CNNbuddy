# What CNNbuddy can do (everything, plain language)

Grouped by what you actually want to accomplish. Brackets = plain-language meaning.

## Build a brain
- **CNN Maker** — drag blocks onto a canvas [a drawing board for your network] and watch live shapes flow through: `28×28×32` means "28 pixels × 28 pixels × 32 channels" [channels = parallel "lenses" looking at the same picture].
- **Pre-made architectures (Combiner)** — snap together proven designs (small ResNets [a design that lets deep networks skip-connect: information jumps a few layers forward, which stops deep nets from stalling], VGG-style stacks, MobileNet-style blocks [lightweight blocks built for weak hardware]).
- **Layers Editor** — reorder/duplicate/fine-tune every layer numerically. Saved into **My Models** with automatic versioning (v1, v2, v3) and a **diff** [a side-by-side list of what changed between versions].
- **ResBlocks, depthwise convolutions, dilated convolutions, residual skip-connections** and friends — the full modern menu, validated before training.

## Train it, privately
- **Datasets (built-in)**: MNIST, Fashion-MNIST, CIFAR-10 [60,000 small color photos — the classic "final exam" of toy AI]. Downloaded once, then offline forever.
- **Your own data**: a ZIP/folder of images (one subfolder per class, e.g. `dogs/`, `cats/`) or a CSV [a spreadsheet file] with the answer in the last column. Limits: 512 MB per image ZIP, 64 MB per CSV — enforced by the app, not by hope.
- **Dataset health check** — finds corrupt pictures, class imbalance (90% cats, 10% dogs → it warns you), and size gaps.
- **🧪 Check model** — a pre-flight: it builds the network and does one dummy pass before the real run, so a broken layer order costs you one second, not thirty minutes.
- **Resume training** from saved weights [the learned knob settings] — pause overnight, continue tomorrow.
- **Augmentation** [showing the model the same pictures flipped/shifted/tinted so it doesn't memorize them] — one click for custom image folders.
- **Learning-rate schedules** — optional cosine decay or step decay changes the optimizer learning rate after each epoch; current rate is included in training progress.
- **One training at a time** — enforced. The second click gets a polite "currently busy" message instead of corrupting your weights.
- **Verdict afterwards** — a plain-English read: learning, memorizing, plateauing, or overfitting.

## See inside it
- **Filters on the canvas** — after training, the learned conv filters appear as thumbnails on each block.
- **Grad-CAM** — a color heatmap over your picture showing where the CNN *looked* when it decided. Not proof, but often eye-opening.
- **Live graphs** — loss down, accuracy up, refreshed as it trains (Server-Sent-Events style streaming [the backend pushes a line of progress every moment, the page listens]).

## Take it elsewhere
- **PyTorch / Keras export** — your canvas becomes a `.py` file. PyTorch [the research-standard AI library] or Keras [the friendly wrapper Google made TensorFlow speak]. Either way, no lock-in.
- **ONNX export** — download a checked inference graph from matching trained weights. Supports MNIST, Fashion-MNIST, CIFAR-10, and custom image folders; inputs must be normalized by CNNbuddy's dataset transform and outputs are raw logits. Requires the Python backend and `onnx` dependency; it does not export CSV/MLP projects.
- **Runnable training script** — one click: your layers + your Train-panel settings baked into `train_model.py`.
- **🌐 DDP export** — a manual `train_ddp.py` workflow: two or more PCs on one LAN [your home/office router network] train the *same* network (each holds a full copy; gradients [the corrections] are averaged). It still needs manual launch on each computer.
- **🧩 Pipe export** — the model itself is *sliced* across PCs. Each PC builds only its slice; the slice sizes are allocated **automatically by benchmark** (each node runs a 2-second benchmark at startup; weak PCs get small slices, a GPU node gets a big one). Override anytime with `CNNbuddy_STAGE_LAYERS="2,2,4"`.
- **Weights download** (`.pt` file), **project files** (`.cnnbuddy.json` — your whole canvas to share or revert).

## Use it on your own files (batch prediction)
- **🔎 Use my model** — the missing last step after training. Add a folder or ZIP of your own pictures (**no labels needed**), press **Run prediction**, and CNNbuddy writes one line per picture: file name, best guess, confidence percentage, second and third guesses, and a `needs_review` yes/no column. Download it as a **CSV spreadsheet** (written with a byte-order mark so Excel and LibreOffice show labels correctly).
- **Copy into one folder per label** — optional, and it **copies** only: your originals are never moved, renamed or deleted. Anything below your chosen confidence level goes into a `_needs review` folder so a person can check it. Re-running the sort replaces CNNbuddy's own sorted folder; it does not touch your files.
- **What it uses** — the weights from your last training run on this PC (`model.pt`) plus the model currently on your canvas. If they do not match, it stops with a plain message instead of guessing. Picture datasets only (MNIST, Fashion-MNIST, CIFAR-10, or your own image folders); CSV/table models are refused with an explanation.
- **Honest limits** — up to 5,000 pictures and 1 GB per job, 25 MB per picture, batch size 1–64, CPU threads capped at 4, and only the 5 most recent jobs are kept (older ones are deleted automatically). It classifies whole pictures: no OCR (it cannot read text inside an image), no object detection or counting, no video. Confidence is the model's own opinion, not a guarantee. One prediction or training run happens at a time, since both use the same saved weights.
- **Privacy** — pictures are copied into CNNbuddy's local data folder, results are written there, and nothing is uploaded. There is no account and no telemetry. If the local engine is not running, the screen reports an error rather than showing invented results.

## Agents & chatbots
- **My Agent** — the no-code path to your own AI assistant: give it a name, personality and skills. It can connect to an existing provider with your own key or to a local Ollama model you have installed and started. An online provider may charge and receives your prompts; locally hosted Ollama can keep prompts on this computer, but the model may be slower or may not fit your available RAM/VRAM. You can add up to 20 text, Markdown, CSV, JSON, or searchable PDF files to its local Knowledge Pack. It finds passages using simple word matching, not perfect meaning. The pack is saved unencrypted; if its opt-in switch is on, matching text is sent to the selected provider/server. Downloaded Python agents do not include the pack.
- **Download it** — produces a single self-contained `my_agent.py` (Python 3, no dependencies) you can run anywhere.
- It does **not** train a new frontier model — see [WHATS_MISSING.md](./WHATS_MISSING.md). It *wraps* an existing brain with your own tools, personality and files.

## Home computer groups (new, opt-in)
- Create a group on one CNNbuddy install, share the private invite code, and join from other installs.
- Find nearby CNNbuddy installs when you press **Find**, or type a private-network IP address yourself. The discovery request is local-network only and returns the computer address and public peer ID; it does not send group messages.
- Write short messages that are saved locally and sync them when you press **Sync messages**, or explicitly configure automatic sync to a saved list of trusted peers (up to 10) every 1 minute to 24 hours. Automatic sync is off by default, runs only while the backend is running, does not discover new peers, works through due addresses one at a time (so one slow or offline computer cannot block the rest), and reports last success or last problem for each saved address separately. Turning it off keeps the saved addresses. In the desktop shell, first enable **Keep running in tray after closing the window** in the tray menu; then choose Quit to stop it. Message contents are encrypted between peers and in local app storage; signed authorship and hash-linked per-author chains make changes detectable. Local retention can be **permanent** or **24 hours**. Temporary mode periodically removes expired message bodies and related local attachment copies while the backend runs and again at startup, while retaining signed hash checkpoints so later messages still verify. It affects this PC only; others keep copies already received. Filesystem snapshots/backups can retain old encrypted blocks; do not treat it as forensic secure erasure.
- Search the messages stored on this computer from the group screen, see an **unread count** per group, and optionally enable **desktop alerts**. Unread counts and the alert preference are kept in this browser profile on this computer; alerts use the browser/OS notification permission and only fire while CNNbuddy is in the background. They are conveniences, not delivery receipts, and they add no network traffic.
- Share a file up to 128 MiB: its signed SHA-256 receipt appears in the group feed, then **Sync shared files** transfers 1 MiB encrypted chunks directly between peers. Chunk inventories allow interrupted transfers to resume; completed files are only accepted after the full SHA-256 matches the signed receipt. Filenames that can run programs (`.exe`, `.bat`, `.ps1`, `.jar`, and similar) or that are containers (`.zip`, `.iso`, `.dmg`, and similar) are labelled in the list, and you are asked to confirm before sharing one. This is a naming hint only: CNNbuddy does not scan file contents for viruses or malware.
- Turn on with `CNNBUDDY_LAN_GROUPS=1` when starting CNNbuddy. The optional feature is off by default.
- **Safety limits:** up to 2,000 feed entries per group, 2,000 characters per message/receipt, 128 MiB per file / 512 MiB total / 100 files per group, 1 MiB per transfer chunk, 600 file-chunk exchanges per minute per source, and 60 locally-written messages per minute. Sync requests expire after two minutes and recent repeats are rejected. Messages and file payloads are authenticated/encrypted. Local history uses AES-GCM; on Windows its random key is protected with DPAPI, and on other systems the key file is restricted to the current OS account.
- **Internet access:** peers can sync directly using a public HTTPS address with a valid TLS certificate; private LAN IPs may use HTTP with the group-key-encrypted payload. DNS names resolving to private addresses and public plain-HTTP peers are blocked. There is no built-in Internet relay, account directory, hosted service, or offline delivery. For an Internet peer to be reachable, it needs a public endpoint and suitable router/reverse-proxy/firewall setup. Network addresses and traffic sizes remain visible.
- **Limitations:** this is a small peer group feature, not a global large-group service or public blockchain. Both peers must be online for a direct sync. The group creator can rotate invites or remove a known message author, but cannot recall copies already received. Older groups must be recreated to use owner controls. This does not share model weights or training jobs.

## Coordinated LAN training (beta, opt-in)
- CNNbuddy can create and join a two-to-five-computer CPU DDP session using a signed, temporary invite. Each computer reviews the architecture and settings; its user approves locally, and the coordinator also approves each participant before starting.
- The first version supports MNIST, Fashion-MNIST, and CIFAR-10 with matching PyTorch major/minor versions. Completed runs download a versioned model bundle; CNNbuddy can validate and import it by replacing the project or requiring an exact dataset/architecture match. It is distinct from manual DDP/Pipeline exports and does not guarantee faster training.
- Enable on each backend with `CNNBUDDY_LAN_TRAINING=1` at startup. TCP 8000 is used for coordination and TCP 29500 for DDP. Training updates are not encrypted; only use a trusted private network and never expose the ports to the internet.
- This beta has protocol/configuration tests only. It has not yet been run across separate real PCs, routers, or firewalls. See [WHATS_MISSING.md](./WHATS_MISSING.md).

## Groups of machines & reference algorithms
- `backend/app/group_scale.py` — tested reference code for groups of any size: a fanout tree [a relay chain so one message reaches billions without the sender doing billions of sends], consistent hashing [a stable map from group → server shard], a CRDT OR-Set [membership math that needs no central lock], join-storm rate limits, and a capacity planner.
- `backend/app/p2p.py` — tested reference core for peer-to-peer gossip (Secure Scuttlebutt style): peer discovery gated by measured connection stability, signed append-only feeds, anti-entropy sync [peers swap only what the other is missing].
- Both are **proven building blocks**, not a running billion-user service. See [WHATS_MISSING.md](./WHATS_MISSING.md).

## Everything stays yours
- No telemetry [no hidden usage reports], no online accounts, no cloud service. Your pictures never leave your PC. State lives in your browser and in `backend/data/` (gitignored [excluded from version control]).
- **Local encrypted vault** — an optional passphrase-unlocked local profile stores project snapshots only in a hidden per-user app-data file encrypted with Scrypt-derived AES-GCM. The key stays in the running local backend memory while unlocked; lock or backend shutdown clears the session. It does not sync to another device and has no password reset. Datasets, model weights, API keys, and browser state are excluded. See [WHATS_MISSING.md](./WHATS_MISSING.md) for recovery limitations.
- The repo you cloned is the whole product. Read every line if you want to.

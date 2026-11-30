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

## Agents & chatbots
- **My Agent** — the no-code path to your own AI assistant: give it a name, a personality, skills (it knows CNNs, sees your canvas, can trigger training runs). Brain options: your ChatGPT key [your own OpenAI token, stored only in your browser] or a free local model through Ollama [free software that runs models like Llama on your machine, offline]. You can add up to 20 text, Markdown, CSV, JSON, or searchable PDF files to its local Knowledge Pack. It finds passages using simple word matching, not perfect meaning. The pack is saved unencrypted; if its opt-in switch is on, matching text is sent to the selected provider/server. Downloaded Python agents do not include the pack.
- **Download it** — produces a single self-contained `my_agent.py` (Python 3, no dependencies) you can run anywhere.
- It does **not** train a new frontier model — see [WHATS_MISSING.md](./WHATS_MISSING.md). It *wraps* an existing brain with your own tools, personality and files.

## Home computer groups (new, opt-in)
- Create a group on one CNNbuddy install, share the private invite code, and join from other installs.
- Find nearby CNNbuddy installs when you press **Find**, or type a private-network IP address yourself. The discovery request is local-network only and returns the computer address and public peer ID; it does not send group messages.
- Write short messages that are saved locally and sync them when you press **Sync**. Message content is encrypted between joined computers; signed authorship and message-chain checks reject changes.
- Turn on with `CNNBUDDY_LAN_GROUPS=1` when starting CNNbuddy. The optional feature is off by default.
- **Safety limits:** up to 20 message authors, 2,000 messages per group, 2,000 characters per message, 30 sync requests per minute per source address, and 60 locally-written messages per minute. Sync requests expire after two minutes and recent repeats are rejected. The group screen’s private API routes only accept requests from CNNbuddy on that computer; remote computers only get the encrypted sync route.
- **Limitations:** discovery is on-demand; all computers must be running; there is no internet relay. Network addresses and traffic size are visible. Message history, group keys, and the owner signing key in `backend/data/lan_groups.json` are **not encrypted on disk**. The group creator can rotate invites or remove a known message author, but every retained computer must import the new code before syncing with the updated group. Until updated, old-key computers may still sync with one another. Only computers whose message has synced to the creator are listed, and copied messages cannot be erased. Older groups must be recreated to use owner controls. This does not share model weights or training jobs.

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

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
- **Augmentation** [showing the model the same pictures flipped/shifted/tinted so it doesn't memorize them] — one click.
- **One training at a time** — enforced. The second click gets a polite "currently busy" message instead of corrupting your weights.
- **Verdict afterwards** — a plain-English read: learning, memorizing, plateauing, or overfitting.

## See inside it
- **Filters on the canvas** — after training, the learned conv filters appear as thumbnails on each block.
- **Grad-CAM** — a color heatmap over your picture showing where the CNN *looked* when it decided. Not proof, but often eye-opening.
- **Live graphs** — loss down, accuracy up, refreshed as it trains (Server-Sent-Events style streaming [the backend pushes a line of progress every moment, the page listens]).

## Take it elsewhere
- **PyTorch / Keras export** — your canvas becomes a `.py` file. PyTorch [the research-standard AI library] or Keras [the friendly wrapper Google made TensorFlow speak]. Either way, no lock-in.
- **Runnable training script** — one click: your layers + your Train-panel settings baked into `train_model.py`.
- **🌐 DDP export** — two or more PCs on one LAN [your home/office router network] train the *same* network for speed (each holds a full copy; gradients [the corrections] are averaged). Expect a modest speedup, not magic.
- **🧩 Pipe export** — the model itself is *sliced* across PCs. Each PC builds only its slice; the slice sizes are allocated **automatically by benchmark** (each node runs a 2-second benchmark at startup; weak PCs get small slices, a GPU node gets a big one). Override anytime with `CNNbuddy_STAGE_LAYERS="2,2,4"`.
- **Weights download** (`.pt` file), **project files** (`.cnnbuddy.json` — your whole canvas to share or revert).

## Agents & chatbots
- **My Agent** — the no-code path to your own AI assistant: give it a name, a personality, skills (it knows CNNs, sees your canvas, can trigger training runs). Brain options: your ChatGPT key [your own OpenAI token, stored only in your browser] or a free local model through Ollama [free software that runs models like Llama on your machine, offline].
- **Download it** — produces a single self-contained `my_agent.py` (Python 3, no dependencies) you can run anywhere.
- It does **not** train a new frontier model — see [WHATS_MISSING.md](./WHATS_MISSING.md). It *wraps* an existing brain with your own tools, personality and files.

## Groups of machines & reference algorithms
- `backend/app/group_scale.py` — tested reference code for groups of any size: a fanout tree [a relay chain so one message reaches billions without the sender doing billions of sends], consistent hashing [a stable map from group → server shard], a CRDT OR-Set [membership math that needs no central lock], join-storm rate limits, and a capacity planner.
- `backend/app/p2p.py` — tested reference core for peer-to-peer gossip (Secure Scuttlebutt style): peer discovery gated by measured connection stability, signed append-only feeds, anti-entropy sync [peers swap only what the other is missing].
- Both are **proven building blocks**, not a running billion-user service. See [WHATS_MISSING.md](./WHATS_MISSING.md).

## Everything stays yours
- No telemetry [no hidden usage reports], no accounts, no cloud. Your pictures never leave your PC. State lives in your browser and in `backend/data/` (gitignored [excluded from version control]).
- The repo you cloned is the whole product. Read every line if you want to.

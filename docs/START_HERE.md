# START HERE — your first CNN in about 20 minutes, no coding required

Welcome. This page assumes **zero** knowledge of AI or programming. Any technical word appears with a plain-language meaning in brackets the first time it shows up.

## 1. What is this?

CNNbuddy is a free app for your PC that lets you **build a small artificial brain for "looking at pictures"** (a **CNN**, short for [Convolutional Neural Network — a program that learns visual patterns by sliding tiny magnifying glasses over an image]) by clicking blocks on a screen instead of writing code. You train it on your own machine, keep it private, and can export it elsewhere when you're done.

## 2. Install (10 minutes, one time)

1. Make sure you have **Python 3.9+** (Python is the programming language the app's engine is built in) and **Node 18+** (the tool that builds the web page you see). The installer checks and tells you what's missing.
2. Download the repo, then:
   - **macOS/Linux:** `./install.sh`
   - **Windows:** double-click `install.bat`
3. Start it:
   - **macOS/Linux:** `./start.sh`
   - **Windows:** double-click `start.bat`
4. Your browser opens **http://localhost:8000** (a web address that means "this same computer"). The app itself runs locally; if you choose OpenAI chat or turn on optional peer features, those features send the information you choose. There is no sign-up. Ever.

If the install fails, read the message — it usually says exactly what's missing (a version, a port, a missing folder). 90% of first-run problems are "port 8000 already in use" (close the other window) or "Python not found" (install it and re-run).

## 3. Your first model (5 minutes)

1. Open the app. You land on the **CNN Maker** — the canvas (the big empty board in the middle where your network lives).
2. The starter network is already a working CNN. You can train it right now without changing anything. The toolbox on the left is grouped by **colour**: each colour is a family of blocks that does one job (🔍 looking at the picture, ⚡ gating numbers, 📐 changing shape, 🎯 attention, 🧹 steadying training, 🎲 holding back, 🧠 deciding). A block keeps its colour on the canvas, so you can read a network at a glance.
3. Choose a dataset (the pictures the CNN learns from): **MNIST** (70,000 tiny photos of handwritten digits 0–9) or **Fashion-MNIST** (the same, but clothes). One click.
4. Press **▶ Train Model**. You'll see two live lines: **loss** (how wrong the guesses are — should go DOWN) and **accuracy** (how often it guesses right — should go UP).
5. When it finishes, you get a plain-English verdict: is it *learning* or *memorizing*?

That's it. You built, trained and understood an AI. Everything else in this app is a variation on that loop.

**Numbers instead of pictures?** Upload a `.csv` spreadsheet, pick the column that holds the answer, and choose whether that answer is a **category** (churned: yes/no, which city) or a **number** (days, price). The same Train button then learns from your rows — the Dense/Activation/Dropout blocks on your canvas are used, picture-only blocks are listed as skipped with the reason, and the trained model is saved so you can label a new spreadsheet afterwards.

## 4. The 20-minute tour (in order)

| Step | Where | What you'll learn |
|---|---|---|
| 1 | Maker | What blocks (the building blocks) are, and how they are grouped: the toolbox is cut by **colour-coded family**, the way Scratch cuts its blocks — 🔍 Looking (finds patterns), ⚡ Gates (squash a number), 📐 Shape & size (shrink, grow, rearrange), 🎯 Attention (where to look), 🧹 Steady training, 🎲 Hold-back, 🧠 Deciding, 🟢 Canvas notes. Each block keeps its family colour on the canvas too. Start with Conv2D [a magnifying glass that finds edges/textures], MaxPool [shrinks the image, keeps the important bits], Global Avg Pool [squeezes each feature map to one number so photo models stay small] and Dense [the final decision maker] |
| 2 | Train panel | Training (the practice phase), epochs [one full pass through the pictures], batch size [how many pictures it looks at before updating itself], learning rate [how big a correction it makes each time — tiny = safe, big = chaos] |
| 3 | Canvas | After training, your layers show the *actual* filters the CNN learned, drawn as thumbnails |
| 4 | Guide | Plain-word explanations of every layer and setting (read at your own pace — it's a small encyclopedia, not a textbook) |
| 5 | Grad-CAM | "Which pixels convinced it?" — a heatmap of what the CNN looked at when deciding |
| 6 | Use my model | Put the trained model to work on **your own** files: a folder or ZIP of pictures in, a spreadsheet out — or a CSV of new rows in, your rows back with the answer column filled in |
| 7 | Game Lab | Watch a CNN learn to play a tiny arcade game by itself (reinforcement learning [learning by trial, reward and punishment — no examples given]) |
| 8 | Export | Turn your canvas into real Python code you can run anywhere |

### Using your model on your own files (the part people actually want)

Training on MNIST proves the idea; your own files are the point. Open **🔎 Use my model**:

1. **Add your pictures** — choose a folder's worth of images or a ZIP. Labels are *not* needed.
2. **Check the model** — the screen shows the trainable blocks on your canvas and the dataset they were trained on. These must match the saved weights; if they don't, it stops and tells you.
3. **Set the review level** — 70% confidence is a sensible start. Below that, a file is treated as "a human should check this".
4. **Run prediction** — you get progress as it works through the pictures, then a summary: how many were labelled, the average confidence, how many need a check.
5. **Take the results** — download the CSV spreadsheet (opens in Excel, LibreOffice or Google Sheets), and optionally **copy** the pictures into one folder per label. Copying never moves, renames or deletes your originals.

Two honest notes: confidence is the model's opinion, not a guarantee — always look at the review pile; and it classifies *whole pictures*, so it cannot read text inside an image (no OCR) or count objects in one. Limits are 5,000 pictures and 1 GB per job, and CNNbuddy keeps the last 5 jobs.

### Labelling a new spreadsheet

Trained on a CSV? The same screen takes the other half of the job:

1. **Pick the spreadsheet model** — the dropdown lists the CSV models you trained on this PC, with what each one learned to predict and how it scored.
2. **Add a CSV of new rows** — labels are not needed. Columns are matched **by name**, so the file may be in a different order and may carry extra columns; if a column the model learned from is missing, the run stops and names it.
3. **Run** — you get your own rows back with the answer filled in. A category answer comes with a confidence, a second guess and a `check by hand?` flag; a number answer comes with a flag when the row falls outside the range the model trained on.
4. **Download** — a new CSV file (your original is never modified). Limits: 50,000 rows and 64 MB per run.

Honest notes: if your new file happens to contain the real answers, CNNbuddy tells you how often it agreed — a rough check, not a score to trust blindly. A pattern in your data is **not** proof of a cause, and spreadsheet models cannot be exported as code yet.

## 5. Words you'll meet (cheat sheet)

- **Model / network** — the thing you're building. "The brain."
- **Layer** — one stage of the brain. Steps in, decisions out.
- **Training** — learning from examples. **Inference** [the act of using the finished model to classify a new picture — no learning happens].
- **Parameter** — one of the tiny "volume knobs" inside the model. Small CNNs have millions; giant models have billions. This app is aimed at small-to-medium models. The parameter ceiling can be set as high as 10 billion, but your computer's memory is the real limit — every 1 million parameters needs about 15 MB for parameter state while it learns. CNNbuddy also applies a 512 MiB estimate guard to training-batch activations. These are safeguards, not a promise that every model will fit, run quickly, or avoid hardware limits.
- **Overfitting** — when the CNN memorizes the practice pictures and fails the surprise exam. The verdict panel detects this; dropout [briefly unplugging random neurons during practice so it can't lean on any single one] fights it.
- **Export** — translating your canvas into a `.py` file (a Python code file) you can run on any computer.
- **Backend / frontend** — the backend [the engine room: does the math; the Python part] and the frontend [the face: the buttons and graphs; the web-page part]. Your browser is the frontend's home.

## 6. Rules of thumb that always hold

1. Start with MNIST. If it doesn't work there, it won't work on your own photos.
2. Lower learning rate if training is weird. It's the #1 fix.
3. More data beats a fancier model. Always.
4. If it says "Dataset looks unhealthy", believe it.
5. Save your `.cnnbuddy.json` (project file) often — it holds your whole canvas.

## 7. Optional: share messages with another CNNbuddy computer

Home computer groups are off until you turn them on. On **each** computer, restart CNNbuddy with:

- **macOS/Linux:** `CNNBUDDY_LAN_GROUPS=1 ./start.sh`
- **Windows Command Prompt:** `set CNNBUDDY_LAN_GROUPS=1 && start.bat`

In the app, create a group on one computer, share its invite code privately, and join from the other computer. Press **Find nearby CNNbuddy computers**, choose one, and press **Sync**. Both computers must be running and reachable. Or enter a trusted peer's private LAN address. Public Internet peers require a valid HTTPS setup; routers and firewalls may still block them.

For repeat sharing, open **Automatic background sync** in the group screen, add one or more trusted peer addresses (up to 10), turn on automatic sync, choose an interval (1 minute to 24 hours), and press **Save automatic sync**. This syncs messages and files only with the addresses in that list; it does not discover or add peers. Each address shows its own last success or last problem, so one offline computer does not hide the others. Syncing works only while the local CNNbuddy backend and the peer are both running and reachable. In the desktop app, use the tray menu's **Keep running in tray after closing the window** option to explicitly allow closed-window background operation, then close the window. Choose **Quit CNNbuddy** in the tray menu to stop the backend and syncing. A standalone web app/browser does not keep syncing after its backend is stopped. Automatic sync has not yet been validated on separate real computers.

Three conveniences live on that screen: each group shows an **unread count** when messages arrived while you were not looking at it (counts are stored in this browser profile only, not sent anywhere), **Turn on desktop alerts** asks your browser for permission and then notifies you only while CNNbuddy is in the background, and a **search box** looks through the messages stored on this computer. Search cannot find message text that 24-hour mode already removed, and it is not a delivery receipt. Files that can run programs (such as `.exe`, `.bat`, `.ps1`) or that are containers (such as `.zip`, `.iso`) are labelled, and you are asked to confirm before sharing one — CNNbuddy does **not** scan files for viruses.

**Safety and limits:** group state uses authenticated encryption at rest with a Windows user-protected key or an owner-only key file on other systems; messages/files are also encrypted in transit. Computer addresses and approximate traffic size remain visible. The group creator can remove a known message author or replace the invite. Either action rotates the shared key; every computer you keep must enter the new invite before syncing with the updated group. Copied messages cannot be recalled. Never post invite codes publicly. If your firewall asks, allow UDP port 39572 (finding computers) and TCP port 8000 (syncing) on your private network only. This is a small direct-peer feature—not a hosted chat service, relay, offline delivery, or shared training-power network. See [LAN_GROUP_SECURITY.md](./LAN_GROUP_SECURITY.md) for the full limits.

## 8. Beginner-friendly AI choices

You do not need to train a model to use AI. CNNbuddy's **My Agent** can connect to an existing provider such as OpenAI/ChatGPT (you supply your own provider key; their service may charge) or to a local Ollama model if you install and run Ollama. An online provider sends your prompt, and any enabled knowledge-pack excerpts, to that provider. A local model can keep prompts on this computer when Ollama is actually running locally, but may be slower or give weaker answers.

A simple way to choose:
- **Older/lower-memory computer:** start with a small quantized local model or a hosted model; do not download a model until you check its size and provider privacy/cost.
- **More memory and a capable GPU:** larger local models may fit and respond faster. Exact fit depends on model size, quantization, context length, operating system, and free memory; CNNbuddy does not automatically benchmark or guarantee fit.
- **Classification / “which option should I choose?” tasks:** a small decision-tree or other focused model can be cheaper and easier to explain than a chat LLM. CNNbuddy does not yet provide a no-code decision-model builder or a model router that automatically chooses between AI systems.
- **Learning how an AI learns:** CNNbuddy can train bounded small image models and small spreadsheet models (predicting a category or a number from CSV columns). Text and audio model building, local-LLM management, a decision router, and training a language model from scratch are planned—not current capabilities. Existing-model use is different from training from scratch.

Use only data you are allowed to share. The knowledge-pack switch is optional, and My Agent's current document matching is basic word matching, not a guarantee of correct answers.

## 9. Where to go next

- What the app can't do → [WHATS_MISSING.md](./WHATS_MISSING.md)
- Everything it *can* do → [WHAT_IT_CAN_DO.md](./WHAT_IT_CAN_DO.md)
- How it works inside → [ARCHITECTURE.md](./ARCHITECTURE.md)

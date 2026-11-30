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
4. Your browser opens **http://localhost:8000** (a web address that means "this same computer" — nothing leaves your machine). That's the whole app. There is no sign-up. Ever.

If the install fails, read the message — it usually says exactly what's missing (a version, a port, a missing folder). 90% of first-run problems are "port 8000 already in use" (close the other window) or "Python not found" (install it and re-run).

## 3. Your first model (5 minutes)

1. Open the app. You land on the **CNN Maker** — the canvas (the big empty board in the middle where your network lives).
2. The starter network is already a working CNN. You can train it right now without changing anything.
3. Choose a dataset (the pictures the CNN learns from): **MNIST** (70,000 tiny photos of handwritten digits 0–9) or **Fashion-MNIST** (the same, but clothes). One click.
4. Press **▶ Train Model**. You'll see two live lines: **loss** (how wrong the guesses are — should go DOWN) and **accuracy** (how often it guesses right — should go UP).
5. When it finishes, you get a plain-English verdict: is it *learning* or *memorizing*?

That's it. You built, trained and understood an AI. Everything else in this app is a variation on that loop.

## 4. The 20-minute tour (in order)

| Step | Where | What you'll learn |
|---|---|---|
| 1 | Maker | What layers (the building blocks) are: Conv2D [a magnifying glass that finds edges/textures], Dense [the final decision maker], MaxPool [shrinks the image, keeps the important bits] |
| 2 | Train panel | Training (the practice phase), epochs [one full pass through the pictures], batch size [how many pictures it looks at before updating itself], learning rate [how big a correction it makes each time — tiny = safe, big = chaos] |
| 3 | Canvas | After training, your layers show the *actual* filters the CNN learned, drawn as thumbnails |
| 4 | Guide | Plain-word explanations of every layer and setting (read at your own pace — it's a small encyclopedia, not a textbook) |
| 5 | Grad-CAM | "Which pixels convinced it?" — a heatmap of what the CNN looked at when deciding |
| 6 | Game Lab | Watch a CNN learn to play a tiny arcade game by itself (reinforcement learning [learning by trial, reward and punishment — no examples given]) |
| 7 | Export | Turn your canvas into real Python code you can run anywhere |

## 5. Words you'll meet (cheat sheet)

- **Model / network** — the thing you're building. "The brain."
- **Layer** — one stage of the brain. Steps in, decisions out.
- **Training** — learning from examples. **Inference** [the act of using the finished model to classify a new picture — no learning happens].
- **Parameter** — one of the tiny "volume knobs" inside the model. Small CNNs have millions; giant models have billions. This app builds the millions kind.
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

In the app, create a group on one computer, share its invite code privately, and join from the other computer. Press **Find nearby CNNbuddy computers**, choose one, and press **Sync**. Both computers must be running. If Find does not work, you can enter the other computer’s private network address yourself.

**Safety:** messages are encrypted while moving between joined computers, but message history, group keys, and the creator’s signing key are not encrypted in the saved file (`backend/data/lan_groups.json`). The group creator can remove a known message author or replace the invite. Either action rotates the shared key, so older invite codes can no longer sync with the current group; every computer you want to keep must enter the new invite before syncing with the updated group. Until all computers are updated, old-key computers may still sync with one another. Only computers whose message has synced to the creator can be listed. Rotation cannot erase messages or secrets already copied to another computer. Older groups created before owner keys were added must be recreated to use these controls. Never post invite codes publicly. If your firewall asks, allow UDP port 39572 (finding computers) and TCP port 8000 (syncing) on your private network only. This feature does not use the public internet, store messages in CNNbuddy’s cloud, or share training power.

## 8. Where to go next

- What the app can't do → [WHATS_MISSING.md](./WHATS_MISSING.md)
- Everything it *can* do → [WHAT_IT_CAN_DO.md](./WHAT_IT_CAN_DO.md)
- How it works inside → [ARCHITECTURE.md](./ARCHITECTURE.md)

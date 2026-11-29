"""Guide & FAQ content served by CNNbuddy backend."""

GUIDE = {
    "steps": [
        {"n": 1, "title": "Pick a dataset", "body": "Choose a built-in dataset (MNIST digits, Fashion-MNIST clothes, CIFAR-10 photos) with one click — or upload your own images / CSV below. Training happens 100% on your machine."},
        {"n": 2, "title": "Build your model", "body": "Click layers on the left to add them to your canvas. The starter CNN already works — you can train it immediately, or add / remove layers to experiment."},
        {"n": 3, "title": "Edit layer settings", "body": "Click any layer on the canvas (or in \"Your model\" list) to edit its settings on the right — for example how many filters a Conv2D has, or how strong a Dropout is."},
        {"n": 4, "title": "Train it", "body": "Press ▶ Train Model. Watch the two live graphs: loss should go down, accuracy should go up. That's the model learning."},
        {"n": 5, "title": "Save & export", "body": "Save your project as a .cnnbuddy.json file, or export ready-to-run code: PyTorch (.py) for research, Keras/TensorFlow (.py) for deployment."},
    ],
    "layers": [
        {"icon": "🔍", "name": "Conv2D", "plain": "A magnifying glass that slides over the image looking for patterns — edges, corners, textures, then shapes like eyes or wheels in deeper layers.", "tip": "More filters = more patterns it can look for. 3×3 kernel is the sweet spot to start."},
        {"icon": "⚡", "name": "Activation (ReLU)", "plain": "A gatekeeper. Negative signals become 0, positive signals pass through. This tiny non-linearity is what lets a network learn complex patterns at all.", "tip": "Keep ReLU. Only change it if you have a specific reason."},
        {"icon": "🔎", "name": "MaxPool", "plain": "Shrinks the image by keeping only the strongest signal in each small window. Less data to process, and the important features survive.", "tip": "2×2 pooling halves width and height. Two pools is typical for small images."},
        {"icon": "📏", "name": "BatchNorm", "plain": "A tidying layer that rescales the numbers flowing through the network, keeping them in a healthy range so training is faster and more stable.", "tip": "Place it right after Conv2D (before the activation) when training feels unstable."},
        {"icon": "🎲", "name": "Dropout", "plain": "During training it randomly disables some neurons, forcing the network not to rely on any single one. This prevents memorizing instead of learning.", "tip": "0.2–0.5 is normal. Higher = more regularization, too high hurts accuracy."},
        {"icon": "🧻", "name": "Flatten", "plain": "Unrolls the 2D grid of features into one long list, so the Dense layers can consume it.", "tip": "You need exactly one Flatten between the conv stack and the dense stack."},
        {"icon": "🧠", "name": "Dense", "plain": "The decision maker. Looks at everything the previous layers found and makes the final classification (digit? shirt? car?).", "tip": "Last layer should have as many units as you have classes (e.g. 10 for MNIST)."},
    ],
    "gamelab": [
        {"icon": "🎮", "title": "What the Game Lab is", "body": "A practice arena where a small CNN learns to play Star Catcher from pixels alone. No labeled data — it earns points for catching stars and is punished for missing. This is reinforcement learning."},
        {"icon": "▶️", "title": "How to run it", "body": "Open Game Lab in the sidebar, pick the number of episodes (start with 250) and press Start Training. It runs in the background — you can keep editing your CNN or train a classifier while it plays."},
        {"icon": "📈", "title": "What to watch", "body": "Average reward over the last 20 episodes (it climbs as the CNN learns), epsilon (how exploratory it is — falls over time), and the star-catch frames. Checkpoints save automatically to your PC."},
        {"icon": "📦", "title": "When it plays well", "body": "Export the trained policy as PyTorch or Keras/TensorFlow code and use it anywhere. The experimental desktop bridge (off by default, needs CNNbuddy_ALLOW_DESKTOP=1) can let it see and control a real desktop window."},
    ],
    "troubleshooting": [
        {"problem": "Loss is not going down", "fix": "Lower the learning rate (try 0.0001), or check your dataset actually has labels. Huge learning rates make training diverge."},
        {"problem": "Accuracy jumps around wildly", "fix": "Add a BatchNorm layer after Conv2D, and reduce the learning rate."},
        {"problem": "Great training accuracy, poor on new images", "fix": "That's overfitting. Add Dropout (0.3–0.5), or use a smaller model."},
        {"problem": "Training is very slow", "fix": "Reduce image size / model size, lower epochs, or increase batch size. A GPU makes this dramatically faster."},
        {"problem": "Backend shows Demo mode", "fix": "The Python backend isn't running. Start it: cd backend && python main.py — then refresh the page."},
    ],
}

FAQ = [
    {"q": "Do I need to know how to code?", "a": "No. CNNbuddy is built for visual thinking: pick layers, click to edit them, press Train. The code export is optional — for when you want to go deeper."},
    {"q": "Does my data leave my computer?", "a": "Never. Everything — your images, your CSV files, training itself — stays on your machine. CNNbuddy has no servers, no accounts, no telemetry."},
    {"q": "Is it really free?", "a": "Yes, and it always will be. CNNbuddy is local-first software released under the MIT license."},
    {"q": "What files and datasets can I use?", "a": "Built-in: MNIST, Fashion-MNIST, CIFAR-10 (one click, auto-downloaded). Your own data: a ZIP or folder of images organized as one subfolder per class (e.g. cats/, dogs/), or a CSV file with the label in the last column."},
    {"q": "How should I organize my image dataset?", "a": "One folder per class. For example dogs-vs-cats/train/dog/... and .../cat/... . Zipped or uploaded as a folder, CNNbuddy reads straight from that layout. The number of classes is detected automatically."},
    {"q": "What does \"loss\" and \"accuracy\" mean?", "a": "Accuracy = how often the model guesses right (higher is better). Loss = how wrong it is on average, penalizing confident mistakes heavily (lower is better). Watch accuracy rise and loss fall — that's learning."},
    {"q": "How many epochs should I train?", "a": "Start with 5. If accuracy is still climbing and loss still falling, try 10–20. If accuracy stops improving but loss keeps dropping, you're overfitting — stop earlier."},
    {"q": "CPU or GPU?", "a": "The installer pulls the CPU-only build of PyTorch (about 200 MB — deliberately small). If you replace it with a CUDA build yourself (pip install torch with the cu121 index), the backend automatically trains on your NVIDIA GPU. MNIST on CPU takes a couple of minutes for a few epochs."},
    {"q": "How big can my model or dataset get?", "a": "Honestly: this is a single-PC app. Comfortable range is small-to-medium CNNs (millions to tens of millions of parameters) and datasets that fit on your disk. It is not built for billion-parameter models, billions of samples, or billions of users — that needs GPUs, distributed training and streaming/sharded data, a deliberately different stack. One training runs at a time, large ZIPs stream to disk, and everything stays local."},
    {"q": "What can I export?", "a": "PyTorch: a ready-to-run .py you can train and fine-tune anywhere. Keras/TensorFlow: the same architecture for the Keras ecosystem. Your model definition always travels with you — no lock-in."},
    {"q": "Can I train on my own CSV spreadsheet?", "a": "Yes. Upload a CSV where the last column is the label you want to predict. CNNbuddy trains a simple multilayer network on the numeric features (CNNs are designed for images)."},
    {"q": "What's the difference between the built-in datasets?", "a": "MNIST: 70,000 grayscale handwritten digits, easiest start. Fashion-MNIST: same size, clothes photos. CIFAR-10: 60,000 color photos (animals & vehicles) — the real test."},
    {"q": "What is the Game Lab?", "a": "A practice arena where a CNN learns to play Star Catcher from pixels alone — no hand-written rules, no labeled data, just points for catching and punishment for missing. It trains in the background and keeps improving while you sleep; checkpoints save to your PC."},
    {"q": "How do I see the actual CNN — not just a list?", "a": "Switch to the Canvas. Each block is a live view of the network: what it does, the tensor shape flowing through (e.g. 28×28×32 → 14×14×32), and once you train, its real learned filters shown as thumbnails right on the canvas, plus the live parameter count up top."},
    {"q": "What is Groups / shared compute?", "a": "Coming in Phase 2: teammates form a group, combine their GPUs, and train one model together — peer to peer, without uploading data to anyone."},
    {"q": "Something broke / it crashed. What now?", "a": "Check the terminal where the backend runs — Python prints the exact error there. Most issues on first run are a missing dependency (pip install -r requirements.txt) or port 8000 already in use."},
]

ABOUT = {
    "name": "CNNbuddy",
    "version": "1.3.0",
    "tagline": "Build AI / CNNs visually — no coding needed.",
    "stack": ["React + TypeScript", "React Flow canvas", "FastAPI + PyTorch", "Local-only, privacy-first"],
    "license": "MIT",
}

// Embedded fallback — backend serves the live copies at /api/guide and /api/faq.
export const FALLBACK_GUIDE = {
  steps: [
    { n: 1, title: 'Pick a dataset', body: 'Choose a built-in dataset (MNIST digits, Fashion-MNIST clothes, CIFAR-10 photos) with one click — or upload your own images / CSV. Training happens 100% on your machine.' },
    { n: 2, title: 'Build your model', body: 'Click layers on the left to add them to your canvas. The starter CNN already works — you can train it immediately, or add / remove layers to experiment.' },
    { n: 3, title: 'Edit layer settings', body: 'Click any layer on the canvas (or in "Your model" list) to edit its settings on the right.' },
    { n: 4, title: 'Train it', body: 'Press ▶ Train Model. Watch the two live graphs: loss should go down, accuracy should go up.' },
    { n: 5, title: 'Save & export', body: 'Save your project as a .cnnbuddy.json file, or export ready-to-run PyTorch / Keras code.' },
  ],
  layers: [
    { icon: '🔍', name: 'Conv2D', plain: 'A magnifying glass that slides over the image looking for patterns — edges, corners, textures, then shapes.', tip: 'More filters = more patterns. 3×3 kernel is the sweet spot to start.' },
    { icon: '⚡', name: 'Activation (ReLU)', plain: 'A gatekeeper: negatives become 0, positives pass. The tiny non-linearity that makes learning possible.', tip: 'Keep ReLU unless you have a specific reason.' },
    { icon: '🔎', name: 'MaxPool', plain: 'Shrinks the image, keeping only the strongest signal in each window. Faster processing, same key features.', tip: '2×2 halves width and height; two pools is typical.' },
    { icon: '📏', name: 'BatchNorm', plain: 'Rescales the numbers flowing through the network so training is faster and more stable.', tip: 'Place after Conv2D when training feels unstable.' },
    { icon: '🎲', name: 'Dropout', plain: 'Randomly disables neurons during training so the network cannot memorize — it learns general patterns instead.', tip: '0.2–0.5 is normal.' },
    { icon: '🧻', name: 'Flatten', plain: 'Unrolls the 2D feature grid into one long list for the dense layers.', tip: 'Exactly one Flatten between conv and dense stacks.' },
    { icon: '🧠', name: 'Dense', plain: 'The decision maker — combines everything found earlier into the final classification.', tip: 'Last Dense should have one unit per class.' },
  ],
  gamelab: [
    { icon: '🎮', title: 'What the Game Lab is', body: 'A practice arena where a small CNN learns to play Star Catcher from pixels alone. No labeled data — it earns points for catching stars and is punished for missing. This is reinforcement learning.' },
    { icon: '▶️', title: 'How to run it', body: 'Open Game Lab in the sidebar, pick the number of episodes (start with 250) and press Start Training. It runs in the background — you can keep editing your CNN or train a classifier while it plays.' },
    { icon: '📈', title: 'What to watch', body: 'Average reward over the last 20 episodes (it climbs as the CNN learns), epsilon (how exploratory it is — falls over time), and the star-catch frames. Checkpoints save automatically to your PC.' },
    { icon: '📦', title: 'When it plays well', body: 'Export the trained policy as PyTorch or Keras/TensorFlow code and use it anywhere. The experimental desktop bridge (off by default, needs CNNbuddy_ALLOW_DESKTOP=1) can let it see and control a real desktop window.' },
  ],
  troubleshooting: [
    { problem: 'Loss is not going down', fix: 'Lower the learning rate (try 0.0001), or check your dataset labels.' },
    { problem: 'Accuracy jumps around wildly', fix: 'Add BatchNorm after Conv2D and reduce the learning rate.' },
    { problem: 'Great training accuracy, poor on new images', fix: 'Overfitting — add Dropout 0.3–0.5 or a smaller model.' },
    { problem: 'Training is very slow', fix: 'Reduce model size, epochs, or raise batch size. A GPU helps a lot.' },
    { problem: 'Backend shows Demo mode', fix: 'Start it: cd backend && python main.py — then refresh.' },
  ],
}

export const FALLBACK_FAQ = [
  { q: 'Do I need to know how to code?', a: 'No. CNNbuddy is built for visual thinking: pick layers, click to edit them, press Train. Code export is optional.' },
  { q: 'Does my data leave my computer?', a: 'Never. Everything — images, CSVs, training — stays on your machine. No servers, no accounts, no telemetry.' },
  { q: 'Is it really free?', a: 'Yes, and it always will be. CNNbuddy is local-first software released under the MIT license.' },
  { q: 'What files and datasets can I use?', a: 'Built-in: MNIST, Fashion-MNIST, CIFAR-10. Your own: a ZIP or folder of images with one subfolder per class, or a CSV with the label in the last column.' },
  { q: 'How should I organize my image dataset?', a: 'One folder per class, e.g. dogs/cats, dog/, cat/. Zipped or uploaded as a folder, CNNbuddy reads straight from that layout. Classes are detected automatically.' },
  { q: 'What does "loss" and "accuracy" mean?', a: 'Accuracy = how often the model guesses right. Loss = how wrong it is on average. Accuracy should rise, loss should fall.' },
  { q: 'How many epochs should I train?', a: 'Start with 5. If still improving, try 10–20. If loss keeps dropping but accuracy stalls, stop earlier — you are overfitting.' },
  { q: 'CPU or GPU?', a: 'CNNbuddy auto-uses your NVIDIA GPU if PyTorch detects one, otherwise CPU. MNIST on CPU is a few minutes.' },
  { q: 'What can I export?', a: 'PyTorch .py (research) and Keras/TensorFlow .py (deployment) — the same architecture, no lock-in.' },
  { q: 'Can I train on my own CSV spreadsheet?', a: 'Yes. Upload a CSV whose last column is the label. CNNbuddy trains a compact MLP on the numeric features (CNNs are designed for images).' },
  { q: 'What is the Game Lab?', a: 'A practice arena where a CNN learns to play Star Catcher from pixels alone — no hand-written rules, no labeled data, just points for catching and punishment for missing. It trains in the background and keeps improving while you sleep; checkpoints save to your PC.' },
  { q: 'How do I see the actual CNN — not just a list?', a: 'Switch to the Canvas. Each block is a live view of the network: what it does, the tensor shapes flowing through (e.g. 28×28×32 → 14×14×32), and once you train, its real learned filters shown as thumbnails right on the canvas, plus the live parameter count up top.' },
  { q: 'What is Groups / shared compute?', a: 'Coming in Phase 2: form a group, combine GPUs peer-to-peer, train one model together — without uploading your data anywhere.' },
  { q: 'Something broke / it crashed. What now?', a: 'Check the backend terminal — Python prints the exact error there. Most first-run issues are missing dependencies or port 8000 in use.' },
]

export const FALLBACK_ABOUT = { name: 'CNNbuddy', version: '1.1.0', tagline: 'Build AI / CNNs visually — no coding needed.', stack: ['React + TypeScript', 'React Flow canvas', 'FastAPI + PyTorch', 'Local-only, privacy-first'], license: 'MIT' }

export type GuideData = typeof FALLBACK_GUIDE
export type FaqItem = { q: string; a: string }

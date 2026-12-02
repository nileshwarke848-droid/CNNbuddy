"""Training loop — streams epoch results as JSON lines."""
import json
import os
import threading
import torch
import torch.nn as nn
from .model import build_model, estimate_model_parameters
from .datasets import get_builtin, get_custom, get_csv

from .paths import DATA_DIR, data_path

MODEL_DIR = DATA_DIR
MODEL_PATH = data_path("model.pt")


def build_mlp(in_features: int, num_classes: int):
    return nn.Sequential(
        nn.Linear(in_features, 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, num_classes),
    )


_TRAIN_LOCK = threading.Lock()

def train_stream(layers: list, settings: dict):
    if not _TRAIN_LOCK.acquire(blocking=False):
        yield json.dumps({"type": "error", "message": "A training run is already in progress on this PC — wait for it to finish before starting another. Two runs at once would fight over the saved weights (model.pt) and your CPU."}) + "\n"
        return
    try:
        yield from _train_stream(layers, settings)
    finally:
        _TRAIN_LOCK.release()


def _train_stream(layers: list, settings: dict):
    dataset = str(settings.get("dataset", "")).strip()
    if not dataset:
        yield json.dumps({"type": "error", "message": "Choose a dataset first. CNNbuddy does not select or bundle training data by default."}) + "\n"
        return
    if not any(layer.get("type") not in {"start", "end", "note"} for layer in layers):
        yield json.dumps({"type": "error", "message": "Add at least one trainable block to the empty canvas before training."}) + "\n"
        return
    try:
        epochs = int(settings.get("epochs", 5))
        batch_size = int(settings.get("batchSize", 32))
        lr = float(settings.get("learningRate", 0.001))
        cpu_threads = int(settings.get("cpuThreads", 2))
    except (TypeError, ValueError):
        yield json.dumps({"type": "error", "message": "Training settings aren't numbers — epochs, batch size and learning rate must be numeric. Check the values in the Train panel."}) + "\n"
        return
    opt_name = settings.get("optimizer", "adam")
    lr_schedule = str(settings.get("lrSchedule", "none")).casefold()
    if lr_schedule not in {"none", "cosine", "step"}:
        yield json.dumps({"type": "error", "message": "Choose no learning-rate schedule, cosine decay, or step decay."}) + "\n"
        return
    resume = bool(settings.get("resume", False))
    augment = bool(settings.get("augment", False))
    if epochs < 1:
        yield json.dumps({"type": "error", "message": "Epochs must be at least 1 — set it to something like 5 and press Train again."}) + "\n"
        return
    if epochs > 100:
        yield json.dumps({"type": "log", "message": f"Epochs {epochs} is above the 100-epoch limit; clamped to 100 to bound this run."}) + "\n"
        epochs = 100
    if batch_size > 128:
        yield json.dumps({"type": "log", "message": f"Batch size {batch_size} is above the 128-example limit; clamped to 128 to reduce memory use."}) + "\n"
    batch_size = min(max(batch_size, 1), 128)
    cpu_threads = min(max(cpu_threads, 1), 4)
    lr = min(max(lr, 1e-7), 1.0)

    # Bound CPU parallelism; DataLoader workers remain zero by default so examples
    # are fetched incrementally without spawning extra worker processes.
    torch.set_num_threads(cpu_threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yield json.dumps({"type": "log", "message": f"Using device: {device}; CPU threads limited to {cpu_threads}; batch size {batch_size}."}) + "\n"

    try:
        if dataset.startswith("custom:"):
            name = dataset.split(":", 1)[1]
            train_loader, test_loader, num_classes, in_channels, input_size = get_custom(name, batch_size, augment=augment)
            is_csv = False
        elif dataset.startswith("csv:"):
            name = dataset.split(":", 1)[1]
            train_loader, test_loader, num_classes, in_channels, input_size = get_csv(name, batch_size)
            is_csv = True
        else:
            train_loader, test_loader, num_classes, in_channels, input_size = get_builtin(dataset, batch_size)
            is_csv = False
    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Dataset error: {e}"}) + "\n"
        return

    try:
        model = None
        if is_csv:
            model = build_mlp(in_features=in_channels, num_classes=num_classes).to(device)
            yield json.dumps({"type": "log", "message": f"CSV mode: training a compact MLP on {in_channels} numeric features (CNNs are built for images). The canvas layout is ignored for CSVs."}) + "\n"
        else:
            estimated = estimate_model_parameters(layers, num_classes=num_classes, in_channels=in_channels, input_size=input_size)
            yield json.dumps({"type": "log", "message": f"Model size estimate: {estimated:,} parameters (limit: 5,000,000)."}) + "\n"
            model = build_model(layers, num_classes=num_classes, in_channels=in_channels, input_size=input_size).to(device)
    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Could not build the model: {e}"}) + "\n"
        return
    if resume and not is_csv:
        if not os.path.isfile(MODEL_PATH):
            yield json.dumps({"type": "log", "message": "Resume requested, but no saved weights exist yet — training from scratch."}) + "\n"
        else:
            try:
                sd = torch.load(MODEL_PATH, map_location=device, weights_only=True)
                model.load_state_dict(sd, strict=True)
                yield json.dumps({"type": "log", "message": "Resumed from your saved weights — training continues where it left off."}) + "\n"
            except Exception:
                yield json.dumps({"type": "error", "message": "Saved weights don't match this architecture. Untick 'Resume' to train from scratch, or restore the exact same layers."}) + "\n"
                return
    yield json.dumps({"type": "log", "message": f"Model built: {sum(p.numel() for p in model.parameters()):,} parameters"}) + "\n"

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr) if opt_name == "adam" else torch.optim.SGD(model.parameters(), lr=lr)
    scheduler = None
    if lr_schedule == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    elif lr_schedule == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=max(1, epochs // 3), gamma=0.1)
    if scheduler is not None:
        yield json.dumps({"type": "log", "message": f"Learning-rate schedule: {lr_schedule} decay over {epochs} epoch(s)."}) + "\n"

    has_bn = any(isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)) for m in model.modules())
    singles_skipped = 0
    val_acc = 0.0
    try:
      for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        for inputs, labels in train_loader:
            if inputs.size(0) == 1 and has_bn:
                # BatchNorm cannot compute batch statistics from a single sample
                singles_skipped += 1
                continue
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * inputs.size(0)
            correct += (outputs.argmax(1) == labels).sum().item()
            total += labels.size(0)

        if total == 0:
            yield json.dumps({"type": "error", "message": "Dataset produced no batches. Check the file format."}) + "\n"
            return

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_correct = 0
        val_total = 0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += labels.size(0)
        val_acc = val_correct / val_total
        if scheduler is not None:
            scheduler.step()

        yield json.dumps({
            "type": "epoch",
            "point": {
                "epoch": epoch,
                "loss": round(float(train_loss), 4),
                "accuracy": round(float(train_acc), 4),
                "valAccuracy": round(float(val_acc), 4),
                "learningRate": round(float(optimizer.param_groups[0]["lr"]), 10),
            }
        }) + "\n"

    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Training stopped: {e}"}) + "\n"
        return

    if singles_skipped:
        yield json.dumps({"type": "log", "message": f"Note: skipped {singles_skipped} single-sample batch(es) — BatchNorm needs at least 2 samples per batch."}) + "\n"

    if is_csv:
        yield json.dumps({"type": "done", "accuracy": round(float(val_acc), 4), "saved": False}) + "\n"
    else:
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(model.state_dict(), MODEL_PATH)
        yield json.dumps({"type": "done", "accuracy": round(float(val_acc), 4), "saved": MODEL_PATH}) + "\n"

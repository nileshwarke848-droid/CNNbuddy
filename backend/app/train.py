"""Training loop — streams epoch results as JSON lines."""
import json
import os
import torch
import torch.nn as nn
from .model import build_model
from .datasets import get_builtin, get_custom, get_csv

MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_PATH = os.path.join(MODEL_DIR, "model.pt")


def build_mlp(in_features: int, num_classes: int):
    return nn.Sequential(
        nn.Linear(in_features, 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, 64), nn.ReLU(), nn.Dropout(0.2),
        nn.Linear(64, num_classes),
    )


def train_stream(layers: list, settings: dict):
    dataset = settings.get("dataset", "mnist")
    epochs = int(settings.get("epochs", 5))
    batch_size = int(settings.get("batchSize", 32))
    lr = float(settings.get("learningRate", 0.001))
    opt_name = settings.get("optimizer", "adam")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    yield json.dumps({"type": "log", "message": f"Using device: {device}"})

    try:
        if dataset.startswith("custom:"):
            name = dataset.split(":", 1)[1]
            train_loader, test_loader, num_classes, in_channels, input_size = get_custom(name, batch_size)
            is_csv = False
        elif dataset.startswith("csv:"):
            name = dataset.split(":", 1)[1]
            train_loader, test_loader, num_classes, in_channels, input_size = get_csv(name, 64)
            is_csv = True
        else:
            train_loader, test_loader, num_classes, in_channels, input_size = get_builtin(dataset, batch_size)
            is_csv = False
    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Dataset error: {e}"})
        return

    if is_csv:
        model = build_mlp(in_features=in_channels, num_classes=num_classes).to(device)
        yield json.dumps({"type": "log", "message": f"CSV mode: training a compact MLP on {in_channels} numeric features (CNNs are built for images). The canvas layout is ignored for CSVs."})
    else:
        model = build_model(layers, num_classes=num_classes, in_channels=in_channels, input_size=input_size).to(device)
    yield json.dumps({"type": "log", "message": f"Model built: {sum(p.numel() for p in model.parameters()):,} parameters"})

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr) if opt_name == "adam" else torch.optim.SGD(model.parameters(), lr=lr)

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
            yield json.dumps({"type": "error", "message": "Dataset produced no batches. Check the file format."})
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

        yield json.dumps({
            "type": "epoch",
            "point": {
                "epoch": epoch,
                "loss": round(float(train_loss), 4),
                "accuracy": round(float(train_acc), 4),
                "valAccuracy": round(float(val_acc), 4),
            }
        })

    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Training stopped: {e}"})
        return

    if singles_skipped:
        yield json.dumps({"type": "log", "message": f"Note: skipped {singles_skipped} single-sample batch(es) — BatchNorm needs at least 2 samples per batch."})

    if is_csv:
        yield json.dumps({"type": "done", "accuracy": round(float(val_acc), 4), "saved": False})
    else:
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(model.state_dict(), MODEL_PATH)
        yield json.dumps({"type": "done", "accuracy": round(float(val_acc), 4), "saved": MODEL_PATH})

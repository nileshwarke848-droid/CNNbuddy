"""Training loop — streams epoch results as JSON lines."""
import json
import os
import threading
import torch
import torch.nn as nn
from .model import build_model, build_table_model, estimate_model_parameters
from .model_limits import memory_verdict
from .datasets import CSV_ROOT, get_builtin, get_custom, get_table
from . import tables as table_specs
from .training_validation import validate_training_dataset

from .paths import DATA_DIR, data_path

MODEL_DIR = DATA_DIR
MODEL_PATH = data_path("model.pt")


def _task_phrase(spec: dict) -> str:
    """One plain sentence saying what this spreadsheet model is being asked to do."""
    label = (spec.get("labelColumn") or {}).get("name", "answer")
    if spec.get("task") == "number":
        return f"learning to estimate the number in '{label}' from the other columns"
    return f"learning to pick one of {len(spec.get('labels') or [])} answers for '{label}' from the other columns"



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
    try:
        dataset = validate_training_dataset(settings.get("dataset", ""))
    except ValueError as exc:
        yield json.dumps({"type": "error", "message": str(exc)}) + "\n"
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

    is_table = False
    regression = False
    table_name = None
    table_spec = None
    table_task = "category"
    report = None
    in_features = 0
    outputs = 0
    label_std = 1.0
    class_labels = None
    try:
        if dataset.startswith("custom:"):
            name = dataset.split(":", 1)[1]
            train_loader, test_loader, num_classes, in_channels, input_size, class_labels = get_custom(name, batch_size, augment=augment)
        elif dataset.startswith("csv:"):
            table_name = dataset.split(":", 1)[1]
            csv_path = os.path.join(CSV_ROOT, f"{table_name}.csv")
            table_spec = table_specs.build_spec(
                csv_path,
                label=settings.get("labelColumn"),
                task=str(settings.get("tableTask") or "auto").strip().lower(),
            )
            table_specs.save_spec(table_name, table_spec)
            table_task = table_spec["task"]
            regression = table_task == "number"
            is_table = True
            yield json.dumps({"type": "log", "message": f"Spreadsheet mode: {_task_phrase(table_spec)}."}) + "\n"
            for note in table_spec["notes"]:
                yield json.dumps({"type": "log", "message": f"  • {note}"}) + "\n"
            train_loader, test_loader, table_task, in_features, outputs = get_table(table_name, table_spec, batch_size)
            label_std = float((table_spec.get("labelStats") or {}).get("std") or 1.0)
            num_classes = outputs
        else:
            train_loader, test_loader, num_classes, in_channels, input_size = get_builtin(dataset, batch_size)
    except table_specs.TableError as e:
        yield json.dumps({"type": "error", "message": f"Spreadsheet problem: {e}"}) + "\n"
        return
    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Dataset error: {e}"}) + "\n"
        return

    try:
        if is_table:
            model, report = build_table_model(layers, in_features, outputs, task=table_task)
            if report["used"]:
                yield json.dumps({"type": "log", "message": "Model from your canvas: " + " → ".join(report["used"])}) + "\n"
            for line in report["skipped"]:
                yield json.dumps({"type": "log", "message": f"Not used for a spreadsheet: {line}"}) + "\n"
            yield json.dumps({"type": "log", "message": f"Table model: {report['parameters']:,} parameters, {in_features} input number(s) per row → "
                                                        f"{'one estimated number' if regression else f'{outputs} possible answers'}."}) + "\n"
            table_warnings, table_refusal, _table_size = memory_verdict(report["parameters"])
            for warning in table_warnings:
                yield json.dumps({"type": "log", "message": warning}) + "\n"
            if table_refusal:
                yield json.dumps({"type": "error", "message": table_refusal}) + "\n"
                return
        else:
            model = None
            estimated = estimate_model_parameters(
                layers, num_classes=num_classes, in_channels=in_channels,
                input_size=input_size, batch_size=batch_size,
            )
            size_warnings, size_refusal, size = memory_verdict(estimated)
            yield json.dumps({"type": "log", "message": f"Model size estimate: {estimated:,} parameters — about "
                                                        f"{size['weights']} of weights, {size['training']} while training."}) + "\n"
            for warning in size_warnings:
                yield json.dumps({"type": "log", "message": warning}) + "\n"
            if size_refusal:
                yield json.dumps({"type": "error", "message": size_refusal}) + "\n"
                return
            model = build_model(layers, num_classes=num_classes, in_channels=in_channels, input_size=input_size)
    except Exception as e:
        yield json.dumps({"type": "error", "message": f"Could not build the model: {e}"}) + "\n"
        return
    model = model.to(device)
    weights_file = table_specs.weights_path(table_name) if is_table else MODEL_PATH
    if resume:
        if not os.path.isfile(weights_file):
            yield json.dumps({"type": "log", "message": "Resume requested, but no saved weights exist yet — training from scratch."}) + "\n"
        else:
            try:
                sd = torch.load(weights_file, map_location=device, weights_only=True)
                model.load_state_dict(sd, strict=True)
                yield json.dumps({"type": "log", "message": "Resumed from your saved weights — training continues where it left off."}) + "\n"
            except Exception:
                yield json.dumps({"type": "error", "message": "Saved weights don't match this model. Untick 'Resume' to train from scratch, or restore the exact same blocks."}) + "\n"
                return
    yield json.dumps({"type": "log", "message": f"Model built: {sum(p.numel() for p in model.parameters()):,} parameters"}) + "\n"

    criterion = nn.SmoothL1Loss() if regression else nn.CrossEntropyLoss()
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
    val_error = 0.0
    try:
      for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        running_error = 0.0
        correct = 0
        total = 0
        for inputs, labels in train_loader:
            if inputs.size(0) == 1 and has_bn:
                # BatchNorm cannot compute batch statistics from a single sample
                singles_skipped += 1
                continue
            inputs, labels = inputs.to(device), labels.to(device)
            optimizer.zero_grad()
            predictions = model(inputs)
            loss = criterion(predictions, labels)
            loss.backward()
            optimizer.step()
            batch = labels.size(0)
            total += batch
            if regression:
                running_loss += loss.item() * batch
                with torch.no_grad():
                    running_error += (predictions - labels).abs().sum().item() * label_std
            else:
                running_loss += loss.item() * batch
                correct += (predictions.argmax(1) == labels).sum().item()

        if total == 0:
            yield json.dumps({"type": "error", "message": "Dataset produced no batches. Check the file format."}) + "\n"
            return

        train_loss = running_loss / total
        train_acc = correct / total

        model.eval()
        val_correct = 0
        val_total = 0
        val_abs_error = 0.0
        with torch.no_grad():
            for inputs, labels in test_loader:
                inputs, labels = inputs.to(device), labels.to(device)
                predictions = model(inputs)
                val_total += labels.size(0)
                if regression:
                    val_abs_error += (predictions - labels).abs().sum().item() * label_std
                else:
                    val_correct += (predictions.argmax(1) == labels).sum().item()
        val_acc = val_correct / val_total if val_total else 0.0
        val_error = (val_abs_error / val_total) if (regression and val_total) else 0.0
        if scheduler is not None:
            scheduler.step()

        if regression:
            yield json.dumps({
                "type": "epoch",
                "metric": "mae",
                "point": {
                    "epoch": epoch,
                    "loss": round(float(train_loss), 4),
                    "error": round(float(running_error / total), 4),
                    "valLoss": round(float(val_error), 4),
                    "metric": "mae",
                    "learningRate": round(float(optimizer.param_groups[0]["lr"]), 10),
                }
            }) + "\n"
        else:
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

    if is_table:
        # The whole point of this path: a spreadsheet model is SAVED and can be
        # used again on new rows from 🔎 Use my model.
        os.makedirs(os.path.dirname(weights_file), exist_ok=True)
        torch.save(model.state_dict(), weights_file)
        # Save the exact shape too, so "Use my model" can rebuild this network
        # later without depending on the canvas still looking the same.
        table_specs.record_plan(table_name, report)
        payload = {
            "name": table_name,
            "task": table_task,
            "label": (table_spec.get("labelColumn") or {}).get("name"),
            "labels": table_spec.get("labels") or [],
            "labelStats": table_spec.get("labelStats"),
            "featureCount": in_features,
            "rows": table_spec.get("rows") or {},
            "notes": table_spec.get("notes") or [],
            "parameters": (report or {}).get("parameters"),
        }
        if regression:
            result = {"task": "number", "meanAbsoluteError": round(float(val_error), 4),
                      "epochs": epochs, "featureCount": in_features,
                      "parameters": (report or {}).get("parameters"), "rows": table_spec.get("rows") or {}}
            table_specs.record_result(table_name, result)
            yield json.dumps({"type": "done", "metric": "mae", "task": "number",
                              "meanAbsoluteError": round(float(val_error), 4),
                              "saved": weights_file, "table": payload}) + "\n"
        else:
            result = {"task": "category", "accuracy": round(float(val_acc), 4),
                      "epochs": epochs, "featureCount": in_features,
                      "parameters": (report or {}).get("parameters"), "rows": table_spec.get("rows") or {}}
            table_specs.record_result(table_name, result)
            yield json.dumps({"type": "done", "metric": "accuracy", "task": "category",
                              "accuracy": round(float(val_acc), 4),
                              "saved": weights_file, "table": payload}) + "\n"
    else:
        os.makedirs(MODEL_DIR, exist_ok=True)
        torch.save(model.state_dict(), MODEL_PATH)
        try:
            from .model_metadata import write_model_metadata
            from .gradcam import class_names
            labels = class_labels if class_labels is not None else class_names(dataset, num_classes)
            write_model_metadata(MODEL_PATH, dataset, layers, labels, provenance="trained")
        except Exception as exc:
            # The trained weights remain useful to the normal CNN UI, but My
            # Agent fails closed unless provenance is durably associated.
            yield json.dumps({"type": "log", "message": f"Weights saved, but the agent prediction provenance could not be recorded: {str(exc)[:180]}. Retrain or check available disk space before using the AI agent prediction tool."}) + "\n"
        yield json.dumps({"type": "done", "accuracy": round(float(val_acc), 4), "saved": MODEL_PATH}) + "\n"

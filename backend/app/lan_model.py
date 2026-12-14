"""Validate and install portable, weights-only CNNbuddy LAN model bundles."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import uuid
from typing import Any

from .lan_training import validate_job_config
from .shapes import dataset_meta

BUNDLE_FORMAT = "cnnbuddy.lan-model"
BUNDLE_VERSION = 1
MAX_BUNDLE_BYTES = 64 * 1024 * 1024
MAX_PARAMETERS = 5_000_000
PREPROCESSING_IDS = {
    "mnist": "mnist-to-tensor-normalize-0.1307-0.3081-v1",
    "fashion": "fashion-to-tensor-normalize-0.2860-0.3530-v1",
    "cifar10": "cifar10-to-tensor-normalize-0.4914-0.4822-0.4465-v1",
}


def validate_bundle_metadata(value: Any) -> dict[str, Any]:
    """Validate untrusted primitive bundle fields before constructing a model."""
    if not isinstance(value, dict) or value.get("format") != BUNDLE_FORMAT or value.get("version") != BUNDLE_VERSION:
        raise ValueError("This is not a supported CNNbuddy LAN model bundle. Download a fresh bundle from the coordinator.")
    required = {"format", "version", "session_id", "dataset", "layers", "training", "metrics", "torch_version", "model_spec", "preprocessing", "model_state_dict"}
    if set(value) != required:
        raise ValueError("The model bundle is missing required metadata or contains unsupported fields.")
    session_id = value.get("session_id")
    try:
        uuid.UUID(hex=str(session_id))
    except (TypeError, ValueError, AttributeError) as exc:
        raise ValueError("The model bundle has an invalid session identifier.") from exc
    training = value.get("training")
    if not isinstance(training, dict) or set(training) != {"epochs", "batchSize", "learningRate", "optimizer"}:
        raise ValueError("The model bundle's training settings are malformed.")
    config = validate_job_config({
        "dataset": value.get("dataset"), "layers": value.get("layers"), **training,
    })
    if config["estimatedParameters"] > MAX_PARAMETERS:
        raise ValueError("This model is too large to accept from another computer: models shared between computers keep a five-million-parameter limit, even though training on this computer alone allows far more.")
    model_spec = value.get("model_spec")
    if not isinstance(model_spec, dict) or set(model_spec) != {"inputChannels", "inputSize", "numClasses"}:
        raise ValueError("The model bundle's input shape metadata is malformed.")
    expected_spec = {"mnist": {"inputChannels": 1, "inputSize": 28, "numClasses": 10},
                     "fashion": {"inputChannels": 1, "inputSize": 28, "numClasses": 10},
                     "cifar10": {"inputChannels": 3, "inputSize": 32, "numClasses": 10}}[config["dataset"]]
    if model_spec != expected_spec:
        raise ValueError("The model bundle's declared input shape or class count does not match its dataset.")
    if value.get("preprocessing") != PREPROCESSING_IDS[config["dataset"]]:
        raise ValueError("This bundle uses unknown dataset preprocessing. Upgrade CNNbuddy before importing it.")
    metrics = value.get("metrics")
    if not isinstance(metrics, dict) or set(metrics) != {"accuracy", "valAccuracy"}:
        raise ValueError("The model bundle's training metrics are malformed.")
    for key, metric in metrics.items():
        if not isinstance(metric, (int, float)) or not 0.0 <= float(metric) <= 1.0:
            raise ValueError(f"The model bundle has an invalid {key} metric.")
    torch_version = value.get("torch_version")
    if not isinstance(torch_version, str) or not torch_version or len(torch_version) > 40:
        raise ValueError("The model bundle has an invalid PyTorch version label.")
    state = value.get("model_state_dict")
    if not isinstance(state, dict) or not state or len(state) > 1000:
        raise ValueError("The model bundle does not contain a usable state dictionary.")
    return {
        "sessionId": str(session_id), "dataset": config["dataset"],
        "layers": config["layers"],
        "settings": {key: config[key] for key in ("epochs", "batchSize", "learningRate", "optimizer")},
        "estimatedParameters": config["estimatedParameters"], "modelSpec": expected_spec,
        "preprocessing": PREPROCESSING_IDS[config["dataset"]],
        "metrics": {key: float(metrics[key]) for key in ("accuracy", "valAccuracy")},
        "torchVersion": torch_version,
    }


def _build_and_validate_state(bundle: dict[str, Any], metadata: dict[str, Any]):
    import torch
    from .model import build_model

    meta = dataset_meta(metadata["dataset"])
    model = build_model(metadata["layers"], num_classes=meta["num_classes"],
                        in_channels=meta["in_channels"], input_size=meta["input_size"]).cpu()
    actual_params = sum(parameter.numel() for parameter in model.parameters())
    if actual_params > MAX_PARAMETERS:
        raise ValueError("The built model is too large to accept from another computer: shared models keep a five-million-parameter limit, even though training on this computer alone allows far more.")
    state = bundle["model_state_dict"]
    if any(not isinstance(key, str) for key in state):
        raise ValueError("The model bundle contains a non-text weight name.")
    expected = model.state_dict()
    if set(state) != set(expected):
        missing = sorted(set(expected) - set(state))
        extra = sorted(set(state) - set(expected))
        details = []
        if missing: details.append(f"missing keys: {', '.join(missing[:4])}")
        if extra: details.append(f"unexpected keys: {', '.join(extra[:4])}")
        raise ValueError("The weights do not match the bundled CNN architecture (" + "; ".join(details) + ").")
    for key, expected_tensor in expected.items():
        incoming = state[key]
        if (not torch.is_tensor(incoming) or tuple(incoming.shape) != tuple(expected_tensor.shape)
                or incoming.dtype != expected_tensor.dtype or incoming.layout != expected_tensor.layout):
            raise ValueError(f"Weight '{key}' has a shape, dtype, or layout that does not match this CNN architecture.")
        if incoming.is_floating_point() and not torch.isfinite(incoming).all().item():
            raise ValueError(f"Weight '{key}' contains a non-finite value and cannot be imported.")
    try:
        model.load_state_dict(state, strict=True)
    except (RuntimeError, TypeError) as exc:
        raise ValueError("The model weights could not be loaded strictly into the bundled architecture.") from exc
    return model, state


def _architecture_signature(layers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"type": layer["type"], "params": layer["params"]} for layer in layers]


def inspect_bundle(bundle: Any) -> dict[str, Any]:
    """Validate metadata, rebuild the CNN and verify all tensor shapes without installing."""
    metadata = validate_bundle_metadata(bundle)
    _build_and_validate_state(bundle, metadata)
    return metadata


def install_bundle(bundle: Any, model_path: str, mode: str = "replace",
                   current_dataset: str = "", current_layers: Any = None) -> dict[str, Any]:
    """Validate a bundle completely, then atomically install its raw state dict.

    `replace` lets the user adopt the bundle's architecture. `match` refuses to
    overwrite weights unless the current dataset and validated layers match.
    """
    metadata = validate_bundle_metadata(bundle)
    if mode not in {"replace", "match"}:
        raise ValueError("Choose either 'replace project' or 'matching architecture' import mode.")
    if mode == "match":
        current = validate_job_config({"dataset": current_dataset, "layers": current_layers})
        if (current["dataset"] != metadata["dataset"]
                or _architecture_signature(current["layers"]) != _architecture_signature(metadata["layers"])):
            raise ValueError("This model does not match the current project's dataset and architecture. Choose 'replace project' to adopt the bundled setup.")
    _, state = _build_and_validate_state(bundle, metadata)
    destination = os.path.abspath(model_path)
    directory = os.path.dirname(destination)
    os.makedirs(directory, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix="cnnbuddy-model-", suffix=".pt", dir=directory)
    os.close(fd)
    backup_path = destination + ".previous"
    backup_temp = None
    try:
        import torch
        torch.save(state, temp_path)
        with open(temp_path, "rb") as file:
            os.fsync(file.fileno())
        if os.path.isfile(destination):
            backup_fd, backup_temp = tempfile.mkstemp(prefix="cnnbuddy-model-backup-", suffix=".pt", dir=directory)
            os.close(backup_fd)
            shutil.copyfile(destination, backup_temp)
            with open(backup_temp, "rb") as file:
                os.fsync(file.fileno())
            os.replace(backup_temp, backup_path)
            backup_temp = None
        os.replace(temp_path, destination)
        try:
            from .model_metadata import write_model_metadata, metadata_path
            from .gradcam import class_names
            write_model_metadata(
                destination, metadata["dataset"], metadata["layers"],
                class_names(metadata["dataset"], metadata["modelSpec"]["numClasses"]),
                provenance="cnnbuddy-lan-bundle",
            )
        except Exception:
            # Import remains available to CNNbuddy's existing model screen,
            # but My Agent will refuse this file without verified provenance.
            try:
                os.unlink(metadata_path(destination))
            except (OSError, UnboundLocalError):
                pass
    finally:
        for path in (temp_path, backup_temp):
            if path and os.path.exists(path):
                try: os.unlink(path)
                except OSError: pass
    return {**metadata, "mode": mode, "backupCreated": os.path.isfile(backup_path)}


def parse_current_layers(raw: str) -> Any:
    if not isinstance(raw, str) or len(raw) > 64 * 1024:
        raise ValueError("The current architecture data is too large to compare safely.")
    try:
        value = json.loads(raw)
    except (TypeError, json.JSONDecodeError) as exc:
        raise ValueError("The current architecture could not be read for compatibility checking.") from exc
    if not isinstance(value, list):
        raise ValueError("The current architecture must be a list of CNN layers.")
    return value

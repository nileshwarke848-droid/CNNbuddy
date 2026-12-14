"""Authenticated-by-digest provenance for CNNbuddy's one local image model.

This sidecar is not a checkpoint and never causes a file to be loaded. It records
which validated canvas, dataset, and ordered class labels produced the adjacent
state dict. Missing, malformed, or stale metadata deliberately disables My Agent
inference instead of risking a label/index mismatch.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from typing import Any

SCHEMA_VERSION = 2
_MAX_METADATA_BYTES = 1_048_576
_MAX_MODEL_BYTES = 512 * 1024 * 1024
_HEX_256 = re.compile(r"^[0-9a-f]{64}$")


def architecture_signature(layers: Any) -> list[dict[str, Any]]:
    if not isinstance(layers, list) or not 1 <= len(layers) <= 128:
        raise ValueError("The CNN canvas must contain between 1 and 128 layers.")
    result = []
    for layer in layers:
        if not isinstance(layer, dict):
            raise ValueError("The CNN canvas contains an invalid layer.")
        layer_type = layer.get("type")
        params = layer.get("params", {})
        if not isinstance(layer_type, str) or not 1 <= len(layer_type) <= 40:
            raise ValueError("The CNN canvas contains an invalid layer type.")
        if not isinstance(params, dict) or len(params) > 64:
            raise ValueError("The CNN canvas contains invalid layer settings.")
        try:
            # Exclude UI labels and IDs; only fields used by the CNN builder count.
            safe_params = json.loads(json.dumps(params, sort_keys=True, allow_nan=False))
        except (TypeError, ValueError) as exc:
            raise ValueError("The CNN canvas settings must contain plain finite JSON values.") from exc
        result.append({"type": layer_type, "params": safe_params})
    return result


def class_names_signature(class_names: Any) -> str:
    """Bind a classifier to the ordered labels used for its output indices."""
    if not isinstance(class_names, list) or not 1 <= len(class_names) <= 100_000:
        raise ValueError("The model needs a bounded list of class names for provenance.")
    if any(not isinstance(name, str) or not name or len(name) > 255 for name in class_names):
        raise ValueError("Model class names must be non-empty text of at most 255 characters.")
    payload = json.dumps(class_names, ensure_ascii=False, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        while True:
            block = source.read(1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def metadata_path(model_path: str) -> str:
    return os.path.abspath(model_path) + ".meta.json"


def write_model_metadata(model_path: str, dataset: str, layers: Any,
                         class_names: Any, provenance: str = "trained") -> dict[str, Any]:
    if not isinstance(dataset, str) or not dataset or len(dataset) > 120:
        raise ValueError("A valid dataset id is required for model provenance.")
    if provenance not in {"trained", "cnnbuddy-lan-bundle"}:
        raise ValueError("Unsupported model provenance.")
    model_path = os.path.abspath(model_path)
    if not os.path.isfile(model_path):
        raise ValueError("CNNbuddy could not record metadata for a missing model file.")
    value = {
        "schema": SCHEMA_VERSION,
        "dataset": dataset,
        "layers": architecture_signature(layers),
        "classNamesSha256": class_names_signature(class_names),
        "sha256": _sha256_file(model_path),
        "provenance": provenance,
    }
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    directory = os.path.dirname(model_path)
    fd, temporary = tempfile.mkstemp(prefix="cnnbuddy-model-meta-", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(payload)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, metadata_path(model_path))
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return value


def read_model_metadata(model_path: str) -> dict[str, Any] | None:
    model_path = os.path.abspath(model_path)
    sidecar = metadata_path(model_path)
    try:
        if (not os.path.isfile(model_path)
                or os.path.getsize(model_path) > _MAX_MODEL_BYTES
                or os.path.getsize(sidecar) > _MAX_METADATA_BYTES):
            return None
        with open(sidecar, "r", encoding="utf-8") as source:
            value = json.load(source)
        if (not isinstance(value, dict)
                or set(value) != {"schema", "dataset", "layers", "classNamesSha256", "sha256", "provenance"}
                or value.get("schema") != SCHEMA_VERSION
                or not isinstance(value.get("dataset"), str)
                or value.get("provenance") not in {"trained", "cnnbuddy-lan-bundle"}
                or not isinstance(value.get("classNamesSha256"), str)
                or not _HEX_256.fullmatch(value["classNamesSha256"])
                or not isinstance(value.get("sha256"), str)
                or not _HEX_256.fullmatch(value["sha256"])):
            return None
        signature = architecture_signature(value.get("layers"))
        if signature != value["layers"] or _sha256_file(model_path) != value["sha256"]:
            return None
        return value
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return None


def matching_model_metadata(model_path: str, dataset: str, layers: Any,
                            class_names: Any) -> dict[str, Any] | None:
    try:
        signature = architecture_signature(layers)
        labels_signature = class_names_signature(class_names)
    except ValueError:
        return None
    value = read_model_metadata(model_path)
    if (value is None or value["dataset"] != dataset
            or value["layers"] != signature
            or value["classNamesSha256"] != labels_signature):
        return None
    return value

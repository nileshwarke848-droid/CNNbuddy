"""Consent-based, small trusted-LAN DDP session coordinator.

The network protocol accepts only a signed CNNbuddy session invite and a fixed
training configuration. It never accepts Python code or shell commands from a
remote computer. This first version is CPU-only, two-to-five nodes, and built-in
image datasets only. Traffic uses AES-GCM with a key shared out-of-band in the
invite code; the LAN itself is still a trusted-network boundary.
"""
from __future__ import annotations

import base64
import copy
import hmac
import ipaddress
import json
import math
import os
import secrets
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from datetime import datetime, timedelta
from typing import Any

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .lan_groups import STORE as LAN_IDENTITY, LanGroupStore, _canonical
try:
    from .train import _TRAIN_LOCK
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    # Unit tests can exercise invite/auth/session logic without installing PyTorch.
    _TRAIN_LOCK = threading.Lock()

MAX_NODES = 5
MAX_EPOCHS = 20
MAX_LAYERS = 30
MASTER_PORT = 29500
SESSION_TTL_SECONDS = 20 * 60
MAX_LOG_LINES = 200
from .paths import DATA_DIR as APP_DATA_DIR, data_path

DATA_DIR = data_path("lan_training")
_BACKEND_DIR = APP_DATA_DIR if getattr(sys, "frozen", False) else os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_ACTIVATIONS = {"relu", "leaky_relu", "elu", "selu", "gelu", "silu", "swish", "mish", "sigmoid", "tanh", "softmax", "hardtanh", "prelu"}
_ALLOWED_LAYER_PARAMS = {
    "conv2d": {"filters", "kernel", "stride", "padding", "groups"},
    "activation": {"kind"},
    "maxpool": {"size", "stride"}, "avgpool": {"size", "stride"},
    "batchnorm": set(), "dropout": {"rate"}, "dropout2d": {"rate"},
    "flatten": set(), "dense": {"units"}, "resblock": {"filters", "stride"},
    "gap": set(), "seblock": {"reduction"},
    "globalmaxpool": set(), "pad": {"size", "kind"}, "upsample": {"scale", "mode"},
    "convtranspose": {"filters", "kernel", "stride", "padding"}, "pixelshuffle": {"scale"},
    "adaptivepool": {"size", "kind"}, "groupnorm": {"groups"},
    "alphadropout": {"rate"}, "gaussnoise": {"std"},
    "bottleneck": {"filters", "stride"}, "invertedresidual": {"filters", "stride", "expand"},
    "spatialattention": {"kernel"},
}


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _public_hex(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()


def _seal(secret: bytes, session_id: str, payload: dict[str, Any]) -> dict[str, str]:
    nonce = os.urandom(12)
    ciphertext = AESGCM(secret).encrypt(nonce, _canonical(payload), session_id.encode("ascii"))
    return {"data": base64.b64encode(nonce + ciphertext).decode("ascii")}


def _open(secret: bytes, session_id: str, envelope: Any) -> dict[str, Any]:
    try:
        raw = base64.b64decode(envelope["data"], validate=True)
        if len(raw) < 28 or len(raw) > 256_000:
            raise ValueError
        clear = AESGCM(secret).decrypt(raw[:12], raw[12:], session_id.encode("ascii"))
        value = json.loads(clear.decode("utf-8"))
        if not isinstance(value, dict):
            raise ValueError
        return value
    except (KeyError, TypeError, ValueError, InvalidTag, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("This training request is not valid for the current invite. Paste the full, current invite code.") from exc


def _clean_layer_list(layers: Any, dataset: str) -> tuple[list[dict[str, Any]], int]:
    if not isinstance(layers, list) or not 1 <= len(layers) <= MAX_LAYERS:
        raise ValueError(f"Use between 1 and {MAX_LAYERS} CNN layers for a shared training session.")
    channels, spatial = (3, 64) if dataset == "custom" else (3, 32) if dataset == "cifar10" else (1, 28)
    flat: int | None = None
    estimated = 0
    cleaned = []
    last_dense: int | None = None
    for index, raw in enumerate(layers):
        if not isinstance(raw, dict) or raw.get("type") not in _ALLOWED_LAYER_PARAMS:
            raise ValueError(f"Layer {index + 1} is not supported for safe shared training.")
        kind = str(raw["type"])
        params = raw.get("params", {})
        if not isinstance(params, dict) or set(params) - _ALLOWED_LAYER_PARAMS[kind]:
            raise ValueError(f"Layer {index + 1} has settings that are not supported for shared training.")
        label = str(raw.get("label", kind))[:60]
        p: dict[str, Any] = {}
        if kind == "conv2d":
            if flat is not None:
                raise ValueError("A convolution cannot come after Flatten or Dense.")
            filters = int(params.get("filters", 32)); kernel = int(params.get("kernel", 3))
            stride = int(params.get("stride", 1)); padding = int(params.get("padding", 1))
            groups = int(params.get("groups", 1))
            if not 1 <= filters <= 128 or not 1 <= kernel <= 7 or not 1 <= stride <= 4 or not 0 <= padding <= 3 or not 1 <= groups <= 32 or channels % groups:
                raise ValueError("A convolution setting is outside safe limits or its groups do not divide the input channels.")
            estimated += filters * (channels // groups) * kernel * kernel
            spatial = (spatial + 2 * padding - kernel) // stride + 1
            if spatial < 1:
                raise ValueError("These layers shrink the image to nothing. Remove a pool or reduce its size.")
            channels = filters
            p = {"filters": filters, "kernel": kernel, "stride": stride, "padding": padding, "groups": groups}
        elif kind in {"maxpool", "avgpool"}:
            if flat is not None:
                raise ValueError("A pool layer cannot come after Flatten or Dense.")
            size = int(params.get("size", 2)); stride = int(params.get("stride", 2))
            if not 2 <= size <= 4 or not 1 <= stride <= 4:
                raise ValueError("Pool size or stride is outside safe limits.")
            spatial = (spatial - size) // stride + 1
            if spatial < 1:
                raise ValueError("These layers shrink the image to nothing. Remove a pool or reduce its size.")
            p = {"size": size, "stride": stride}
        elif kind == "resblock":
            if flat is not None:
                raise ValueError("A residual block cannot come after Flatten or Dense.")
            filters = int(params.get("filters", 32)); stride = int(params.get("stride", 1))
            if not 1 <= filters <= 128 or not 1 <= stride <= 2:
                raise ValueError("Residual-block settings are outside safe limits.")
            estimated += channels * filters * 9 + filters * filters * 9
            if stride != 1 or channels != filters:
                estimated += channels * filters
            channels = filters; spatial = (spatial - 1) // stride + 1
            p = {"filters": filters, "stride": stride}
        elif kind == "gap":
            if flat is not None:
                raise ValueError("Global average pooling cannot come after Flatten or Dense.")
            # One number per feature map: the Dense after it reads `channels`.
            flat = channels
            spatial = 1
        elif kind == "globalmaxpool":
            if flat is not None:
                raise ValueError("Global max pooling cannot come after Flatten or Dense.")
            flat = channels
            spatial = 1
        elif kind == "pad":
            if flat is not None:
                raise ValueError("Padding cannot come after Flatten or Dense.")
            size = int(params.get("size", 1))
            mode = str(params.get("kind", "zero")).casefold()
            if not 1 <= size <= 8 or mode not in {"zero", "reflect"}:
                raise ValueError("Padding must be 1-8 pixels per side and either zero or reflect.")
            spatial += 2 * size
            p = {"size": size, "kind": mode}
        elif kind == "upsample":
            if flat is not None:
                raise ValueError("Resize cannot come after Flatten or Dense.")
            scale = float(params.get("scale", 2))
            mode = str(params.get("mode", "nearest")).casefold()
            if not 0.5 <= scale <= 4 or mode not in {"nearest", "bilinear"}:
                raise ValueError("Resize must scale by 0.5-4 and be nearest or bilinear.")
            spatial = int(spatial * scale + 1e-9)
            if spatial > 512:
                raise ValueError("That resize makes the picture too large for shared training.")
            p = {"scale": scale, "mode": mode}
        elif kind == "convtranspose":
            if flat is not None:
                raise ValueError("Upsample Conv cannot come after Flatten or Dense.")
            filters = int(params.get("filters", 32)); kernel = int(params.get("kernel", 3))
            stride = int(params.get("stride", 2)); padding = int(params.get("padding", 1))
            if not 1 <= filters <= 128 or not 1 <= kernel <= 7 or not 1 <= stride <= 4 or not 0 <= padding <= 3:
                raise ValueError("An Upsample Conv setting is outside safe limits for shared training.")
            estimated += filters * channels * kernel * kernel + filters
            spatial = (spatial - 1) * stride - 2 * padding + kernel
            if spatial < 1 or spatial > 512:
                raise ValueError("That Upsample Conv produces an unusable picture size.")
            channels = filters
            p = {"filters": filters, "kernel": kernel, "stride": stride, "padding": padding}
        elif kind == "pixelshuffle":
            if flat is not None:
                raise ValueError("Pixel Shuffle cannot come after Flatten or Dense.")
            scale = int(params.get("scale", 2))
            if not 2 <= scale <= 4 or channels % (scale * scale):
                raise ValueError("Pixel Shuffle needs a scale of 2-4 and a channel count divisible by scale squared.")
            channels //= scale * scale
            spatial *= scale
            p = {"scale": scale}
        elif kind == "adaptivepool":
            if flat is not None:
                raise ValueError("Pool-to-size cannot come after Flatten or Dense.")
            size = int(params.get("size", 4))
            mode = str(params.get("kind", "avg")).casefold()
            if not 1 <= size <= 16 or mode not in {"avg", "max"}:
                raise ValueError("Pool-to-size must be 1-16 and average or max.")
            spatial = size
            p = {"size": size, "kind": mode}
        elif kind == "groupnorm":
            groups = int(params.get("groups", 4))
            if flat is None:
                if groups < 1 or groups > channels or channels % groups:
                    raise ValueError("GroupNorm needs a group count that divides the channels exactly.")
                estimated += channels * 2
            p = {"groups": groups}
        elif kind == "alphadropout":
            rate = float(params.get("rate", 0.2))
            if not 0 <= rate <= 0.8:
                raise ValueError("Alpha Dropout must be between 0 and 0.8 for shared training.")
            p = {"rate": rate}
        elif kind == "gaussnoise":
            std = float(params.get("std", 0.05))
            if not 0 <= std <= 1:
                raise ValueError("Noise strength must be between 0 and 1 for shared training.")
            p = {"std": std}
        elif kind == "bottleneck":
            if flat is not None:
                raise ValueError("A bottleneck block cannot come after Flatten or Dense.")
            filters = int(params.get("filters", 32)); stride = int(params.get("stride", 1))
            if not 1 <= filters <= 64 or not 1 <= stride <= 2:
                raise ValueError("A bottleneck block takes 1-64 filters and a stride of 1 or 2 in shared training.")
            out = filters * 4
            estimated += channels * filters + filters * filters * 9 + filters * out + 4 * out
            if stride != 1 or channels != out:
                estimated += channels * out
            channels = out; spatial = (spatial - 1) // stride + 1
            p = {"filters": filters, "stride": stride}
        elif kind == "invertedresidual":
            if flat is not None:
                raise ValueError("An inverted residual block cannot come after Flatten or Dense.")
            filters = int(params.get("filters", 32)); stride = int(params.get("stride", 1))
            expand = int(params.get("expand", 4))
            if not 1 <= filters <= 128 or not 1 <= stride <= 2 or not 1 <= expand <= 6:
                raise ValueError("An inverted residual block takes 1-128 filters, a stride of 1 or 2, and an expand of 1-6.")
            hidden = channels * expand
            estimated += channels * hidden + hidden * 9 + hidden * filters + 2 * (2 * hidden + filters)
            channels = filters; spatial = (spatial - 1) // stride + 1
            p = {"filters": filters, "stride": stride, "expand": expand}
        elif kind == "spatialattention":
            if flat is not None:
                raise ValueError("Spatial attention cannot come after Flatten or Dense.")
            kernel = int(params.get("kernel", 7))
            if not 1 <= kernel <= 9 or kernel % 2 == 0:
                raise ValueError("Spatial attention takes an odd kernel size from 1 to 9.")
            estimated += 2 * kernel * kernel + 1
            p = {"kernel": kernel}
        elif kind == "seblock":
            if flat is not None:
                raise ValueError("An SE block cannot come after Flatten or Dense.")
            reduction = int(params.get("reduction", 8))
            if not 2 <= reduction <= 64:
                raise ValueError("The SE block's reduction must be between 2 and 64 (8 is the usual choice).")
            hidden = max(2, channels // reduction)
            estimated += channels * hidden + hidden + hidden * channels + channels
            p = {"reduction": reduction}
        elif kind == "activation":
            activation = str(params.get("kind", "relu")).casefold()
            if activation not in _ACTIVATIONS:
                raise ValueError("That activation is not supported in shared training.")
            p = {"kind": activation}
        elif kind in {"dropout", "dropout2d"}:
            rate = float(params.get("rate", 0.3 if kind == "dropout" else 0.25))
            if not 0 <= rate <= 0.8:
                raise ValueError("Dropout must be between 0 and 0.8 for shared training.")
            p = {"rate": rate}
        elif kind == "dense":
            units = int(params.get("units", 128))
            if not 1 <= units <= 512:
                raise ValueError("Dense layers can have up to 512 units in shared training.")
            input_features = flat if flat is not None else channels * spatial * spatial
            estimated += input_features * units + units
            flat = units; last_dense = units; p = {"units": units}
        elif kind == "flatten":
            if flat is not None:
                raise ValueError("Only one Flatten layer is allowed.")
            flat = channels * spatial * spatial
        elif kind == "batchnorm":
            estimated += channels * 2
        cleaned.append({"type": kind, "label": label, "params": p})
        if estimated > 5_000_000:
            raise ValueError("This network is too large for shared training, which keeps its own 5-million-parameter limit because it runs on other people's computers. Training on this computer alone allows far more.")
    output_features = flat if flat is not None else channels * spatial * spatial
    if last_dense != 10:
        estimated += output_features * 10 + 10
    if estimated > 5_000_000:
        raise ValueError("This network is too large for shared training, which keeps its own 5-million-parameter limit because it runs on other people's computers. Training on this computer alone allows far more.")
    return cleaned, estimated


def measure_weights(path: str) -> dict[str, float]:
    """Re-evaluate a saved training bundle on its held-out split.

    Returns {"accuracy", "loss"} from actually loading the weights and
    running the test split — the `measured` dict a spot-check compares
    against the declared metrics. Requires PyTorch and the dataset on
    this machine; each missing piece raises a named refusal instead of
    an invented number, so an unmeasurable checkpoint can only ever
    become "spot-check incomplete" on the chain.
    """
    try:
        import torch
    except ImportError as exc:
        raise ValueError("PyTorch is not installed on this computer, so the "
                         "weights cannot be re-measured here — the spot-check "
                         "must wait for a computer that can measure them.") from exc
    try:
        bundle = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:
        bundle = torch.load(path, map_location="cpu")
    except Exception as exc:
        raise ValueError("The weights file could not be read for "
                         "measurement.") from exc
    if not isinstance(bundle, dict) or "model_state_dict" not in bundle:
        raise ValueError("That file is not a CNNbuddy training bundle, so "
                         "there is nothing to measure.")
    spec = bundle.get("model_spec") or {}
    dataset = str(bundle.get("dataset", ""))
    try:
        from .model import build_model
        model = build_model(bundle.get("layers") or [],
                            num_classes=int(spec.get("numClasses", 10)),
                            in_channels=int(spec.get("inputChannels", 1)),
                            input_size=int(spec.get("inputSize", 28)))
        model.load_state_dict(bundle["model_state_dict"])
        model.eval()
    except Exception as exc:
        raise ValueError("The saved weights do not match a model this "
                         "version can rebuild, so they cannot be measured.") from exc
    from .lan_train_worker import _datasets
    from .paths import data_path
    try:
        _train, test_set, _channels, _size = _datasets(dataset,
                                                        data_path("lan-training"))
    except ValueError as exc:
        raise ValueError(str(exc)) from exc
    import torch.nn as nn
    from torch.utils.data import DataLoader
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loader = DataLoader(test_set, batch_size=256, shuffle=False, num_workers=0)
    loss_total, correct, seen = 0.0, 0, 0
    with torch.no_grad():
        for images, labels in loader:
            outputs = model(images)
            loss_total += float(criterion(outputs, labels))
            correct += int((outputs.argmax(dim=1) == labels).sum())
            seen += int(labels.size(0))
    if seen == 0:
        raise ValueError("The held-out split is empty on this computer, so "
                         "there is nothing to measure.")
    return {"accuracy": round(correct / seen, 5),
            "loss": round(loss_total / seen, 5)}


def validate_job_config(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError("The shared-training setup is not in the expected format.")
    dataset = str(value.get("dataset", "mnist")).casefold()
    if dataset not in {"mnist", "fashion", "cifar10"}:
        raise ValueError("The first shared-training version supports MNIST, Fashion-MNIST, and CIFAR-10 only.")
    try:
        epochs = int(value.get("epochs", 5)); batch_size = int(value.get("batchSize", 32))
        learning_rate = float(value.get("learningRate", 0.001))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Epochs, batch size, and learning rate must be numbers.") from exc
    if not 1 <= epochs <= MAX_EPOCHS or not 2 <= batch_size <= 256 or not 0.00001 <= learning_rate <= 0.1:
        raise ValueError(f"Use 1–{MAX_EPOCHS} epochs, a batch size from 2–256, and a learning rate from 0.00001–0.1.")
    optimizer = str(value.get("optimizer", "adam")).casefold()
    if optimizer not in {"adam", "sgd"}:
        raise ValueError("Choose Adam or SGD for shared training.")
    try:
        layers, param_count = _clean_layer_list(value.get("layers"), dataset)
    except (TypeError, OverflowError) as exc:
        raise ValueError("One of the layer settings is not a usable number or text value.") from exc
    return {"dataset": dataset, "epochs": epochs, "batchSize": batch_size,
            "learningRate": learning_rate, "optimizer": optimizer, "layers": layers,
            "estimatedParameters": param_count}


class LanTrainingManager:
    """In-memory session state plus fixed local training-process launcher."""

    def __init__(self, identity: LanGroupStore = LAN_IDENTITY):
        self.identity = identity
        self._lock = threading.RLock()
        self._owner: dict[str, Any] | None = None
        self._worker: dict[str, Any] | None = None
        os.makedirs(DATA_DIR, exist_ok=True)

    @staticmethod
    def _is_active(target: dict[str, Any] | None) -> bool:
        return bool(target and target.get("phase") in {"waiting", "waiting-owner", "approved", "starting", "running"})

    @property
    def local_address(self) -> str:
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
                sock.connect(("192.0.2.1", 80))  # UDP connect only selects the outbound interface; it sends no packet.
                address = sock.getsockname()[0]
            if ipaddress.ip_address(address).is_private:
                return address
        except (OSError, ValueError):
            pass
        return ""

    @staticmethod
    def _torch_version() -> str:
        try:
            import torch
            return str(torch.__version__)
        except Exception:
            return "unknown"

    @staticmethod
    def _torch_compatibility(version: str) -> tuple[str, str] | None:
        try:
            base = version.split("+", 1)[0]
            pieces = base.split(".")
            return pieces[0], pieces[1]
        except (AttributeError, IndexError):
            return None

    def _expire_pending(self) -> None:
        now = int(time.time())
        for target in (self._owner, self._worker):
            if target and target.get("phase") in {"waiting", "waiting-owner", "approved"} and now > target.get("expires", now + 1):
                target["phase"] = "failed"
                target["error"] = "This training invitation expired. Ask the coordinator for a new invite."

    def status(self) -> dict[str, Any]:
        torch_version = self._torch_version()
        with self._lock:
            self._expire_pending()
            return {
                "enabled": os.environ.get("CNNBUDDY_LAN_TRAINING") == "1",
                "peerId": self.identity.peer_id,
                "localAddress": self.local_address,
                "port": 8000,
                "torchVersion": torch_version,
                "torchAvailable": torch_version != "unknown",
                "ownerSession": self._owner_status() if self._owner else None,
                "workerSession": self._worker_status() if self._worker else None,
            }

    def _owner_status(self) -> dict[str, Any]:
        assert self._owner is not None
        session = self._owner
        return {
            "id": session["id"], "phase": session["phase"], "worldSize": session["world_size"],
            "dataset": session["config"]["dataset"], "epochs": session["config"]["epochs"],
            "parameters": session["config"]["estimatedParameters"], "batchSize": session["config"]["batchSize"],
            "learningRate": session["config"]["learningRate"], "optimizer": session["config"]["optimizer"],
            "layers": session["config"]["layers"], "inviteCode": session["invite_code"],
            "participants": [self._participant_status(p) for p in session["participants"].values()],
            "progress": session.get("progress"), "logs": list(session["logs"]),
            "error": session.get("error", ""), "modelReady": bool(session.get("model_path") and os.path.isfile(session["model_path"])),
            "groupId": session.get("group_id", ""), "bridge": session.get("bridge"),
            "bridgeError": session.get("bridgeError", ""),
        }

    @staticmethod
    def _participant_status(p: dict[str, Any]) -> dict[str, Any]:
        return {"peerId": p["peer_id"], "address": p["address"], "torchVersion": p["torch_version"],
                "ownerApproved": p["owner_approved"], "workerApproved": p["worker_approved"],
                "ready": p["owner_approved"] and p["worker_approved"], "phase": p.get("phase", "waiting")}

    def _worker_status(self) -> dict[str, Any]:
        assert self._worker is not None
        w = self._worker
        return {"id": w["id"], "phase": w["phase"], "worldSize": w["world_size"], "dataset": w["config"]["dataset"],
                "epochs": w["config"]["epochs"], "parameters": w["config"]["estimatedParameters"],
                "batchSize": w["config"]["batchSize"], "learningRate": w["config"]["learningRate"],
                "optimizer": w["config"]["optimizer"], "layers": w["config"]["layers"],
                "coordinator": w["coordinator_url"], "progress": w.get("progress"),
                "logs": list(w["logs"]), "error": w.get("error", "")}

    def create_session(self, coordinator_url: str, job: dict[str, Any],
                       world_size: int = 2, group_id: str = "") -> dict[str, Any]:
        if self._torch_version() == "unknown":
            raise ValueError("PyTorch is not installed for this CNNbuddy backend. Install the backend requirements before coordinating training.")
        config = validate_job_config(job)
        try:
            world_size = int(world_size)
        except (TypeError, ValueError) as exc:
            raise ValueError("Choose between 2 and 5 computers.") from exc
        if not 2 <= world_size <= MAX_NODES:
            raise ValueError(f"The first shared-training version supports 2–{MAX_NODES} computers.")
        base = LanGroupStore._validate_peer_url(coordinator_url)
        if urllib.parse.urlsplit(base).port != 8000:
            raise ValueError("For now, use CNNbuddy’s normal private-network address on port 8000.")
        with self._lock:
            self._expire_pending()
            if self._is_active(self._owner):
                raise ValueError("This computer already owns an unfinished shared-training session.")
            if self._is_active(self._worker):
                raise ValueError("This computer is already part of another shared-training session.")
            session_id = uuid.uuid4().hex
            secret = secrets.token_bytes(32)
            expires = int(time.time()) + SESSION_TTL_SECONDS
            fields = {
                "version": 1, "session_id": session_id, "coordinator_url": base,
                "secret": secret.hex(), "owner_pub": _public_hex(self.identity._private_key),
                "world_size": world_size, "config": config, "expires": expires,
            }
            group_id = str(group_id or "").strip()[:64]
            if group_id:
                # Bound into the signed invite: joining computers see the
                # same target group and cannot be handed a different one.
                fields["group_id"] = group_id
            invite = {**fields, "signature": self.identity._private_key.sign(_canonical(fields)).hex()}
            self._owner = {
                "id": session_id, "secret": secret, "config": config, "world_size": world_size,
                "coordinator_url": base, "owner_pub": fields["owner_pub"], "expires": expires,
                "invite_code": _b64(_canonical(invite)), "participants": {}, "phase": "waiting",
                "logs": [], "progress": None, "error": "", "process": None,
                "model_path": os.path.join(DATA_DIR, f"{session_id}.pt"),
                "group_id": group_id, "bridge": None, "bridgeError": "",
            }
            return self._owner_status()

    @staticmethod
    def _decode_invite(code: str) -> dict[str, Any]:
        try:
            if not isinstance(code, str) or len(code) > 20_000:
                raise ValueError
            invite = json.loads(_unb64(code.strip()).decode("utf-8"))
            fields = {key: invite[key] for key in ("version", "session_id", "coordinator_url", "secret", "owner_pub", "world_size", "config", "expires")}
            if "group_id" in invite:
                fields["group_id"] = str(invite["group_id"])[:64]
            pub = bytes.fromhex(fields["owner_pub"]); signature = bytes.fromhex(invite["signature"])
            secret = bytes.fromhex(fields["secret"])
            if fields["version"] != 1 or len(pub) != 32 or len(signature) != 64 or len(secret) != 32:
                raise ValueError
            Ed25519PublicKey.from_public_bytes(pub).verify(signature, _canonical(fields))
            if len(str(fields["session_id"])) != 32 or int(fields["expires"]) < int(time.time()):
                raise ValueError
            base = LanGroupStore._validate_peer_url(str(fields["coordinator_url"]))
            if base != fields["coordinator_url"] or urllib.parse.urlsplit(base).port != 8000:
                raise ValueError
            fields["config"] = validate_job_config(fields["config"])
            nodes = int(fields["world_size"])
            if not 2 <= nodes <= MAX_NODES:
                raise ValueError
            fields["world_size"] = nodes
            fields["secret_bytes"] = secret
            return fields
        except (KeyError, TypeError, ValueError, InvalidSignature) as exc:
            raise ValueError("That session invite is invalid or expired. Ask the session owner for a fresh code.") from exc

    def join_session(self, code: str) -> dict[str, Any]:
        local_torch_version = self._torch_version()
        if local_torch_version == "unknown":
            raise ValueError("PyTorch is not installed for this CNNbuddy backend. Install the backend requirements before joining.")
        invite = self._decode_invite(code)
        with self._lock:
            if self._is_active(self._worker):
                raise ValueError("This computer is already part of another shared-training session.")
            if self._is_active(self._owner):
                raise ValueError("This computer is already coordinating a shared-training session.")
        peer_public = self.identity._public_key_hex()
        proof = {"session_id": invite["session_id"], "peer_id": self.identity.peer_id,
                 "peer_pub": peer_public, "torch_version": local_torch_version,
                 "python_version": sys.version.split()[0]}
        signed = {**proof, "signature": self.identity._private_key.sign(_canonical(proof)).hex()}
        response = self._remote_post(invite["coordinator_url"] + f"/api/lan-training/join/{invite['session_id']}",
                                     _seal(invite["secret_bytes"], invite["session_id"], signed))
        result = _open(invite["secret_bytes"], invite["session_id"], response)
        if not result.get("ok"):
            raise ValueError(str(result.get("detail", "The owner did not accept this request.")))
        with self._lock:
            self._worker = {
                "id": invite["session_id"], "secret": invite["secret_bytes"], "config": invite["config"],
                "world_size": invite["world_size"], "coordinator_url": invite["coordinator_url"],
                "owner_pub": invite["owner_pub"], "owner_approved": False, "worker_approved": False,
                "phase": "waiting", "logs": [], "progress": None, "error": "", "process": None,
                "model_path": "", "expires": invite["expires"],
            }
        return self._worker_status()

    @staticmethod
    def _remote_post(url: str, envelope: dict[str, Any]) -> dict[str, Any]:
        request = urllib.request.Request(url, data=_canonical(envelope),
                                         headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                raw = response.read(256_001)
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read(4096).decode("utf-8")).get("detail")
            except Exception:
                detail = None
            raise ValueError(str(detail or "The other computer refused the training request.")) from exc
        except Exception as exc:
            raise ValueError("Could not reach the other CNNbuddy computer. Check its private IP, port 8000, firewall, and that LAN training is enabled there.") from exc
        try:
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict) or not isinstance(data.get("envelope"), dict):
                raise ValueError
            return data["envelope"]
        except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
            raise ValueError("The other computer returned an unreadable training response.") from exc

    def receive_join(self, session_id: str, envelope: Any, source_ip: str) -> dict[str, Any]:
        with self._lock:
            session = self._owner
            if not session or session["id"] != session_id or session["phase"] != "waiting" or int(time.time()) > session["expires"]:
                raise ValueError("That training session is closed or no longer accepting computers.")
            payload = _open(session["secret"], session_id, envelope)
            try:
                address = ipaddress.ip_address(source_ip)
                peer_pub = bytes.fromhex(payload["peer_pub"])
                peer_signature = bytes.fromhex(payload["signature"])
                peer_id = str(payload["peer_id"])
                peer_torch = str(payload.get("torch_version", "unknown"))
                proof = {"session_id": session_id, "peer_id": peer_id, "peer_pub": payload["peer_pub"],
                         "torch_version": peer_torch,
                         "python_version": str(payload.get("python_version", "unknown"))}
                Ed25519PublicKey.from_public_bytes(peer_pub).verify(peer_signature, _canonical(proof))
                if len(peer_pub) != 32 or self.identity.peer_id == peer_id:
                    raise ValueError
                from .p2p import node_id
                if node_id(payload["peer_pub"]) != peer_id:
                    raise ValueError
                if not (address.is_private or address.is_loopback or address.is_link_local):
                    raise ValueError
            except (KeyError, TypeError, ValueError, InvalidSignature) as exc:
                raise ValueError("The joining computer did not pass its identity and local-network check.") from exc
            local_compat = self._torch_compatibility(self._torch_version())
            peer_compat = self._torch_compatibility(peer_torch)
            if local_compat is None or peer_compat is None or local_compat != peer_compat:
                raise ValueError("Both computers must use compatible PyTorch versions with the same major and minor version.")
            if peer_id in session["participants"] and session["participants"][peer_id].get("phase") != "declined":
                return {"envelope": _seal(session["secret"], session_id, {"ok": True})}
            active_count = sum(p.get("phase") != "declined" for p in session["participants"].values())
            if active_count >= session["world_size"] - 1:
                raise ValueError("This session already has all the computers it needs.")
            host = f"[{source_ip}]" if address.version == 6 else source_ip
            session["participants"][peer_id] = {
                "peer_id": peer_id, "peer_pub": payload["peer_pub"], "address": source_ip,
                "peer_url": f"http://{host}:8000", "torch_version": str(payload.get("torch_version", "unknown"))[:40],
                "python_version": str(payload.get("python_version", "unknown"))[:40],
                "owner_approved": False, "worker_approved": False, "phase": "waiting",
                "progress": None, "error": "",
            }
            session["logs"].append(f"Join request from CNNbuddy computer {peer_id[:10]} at {source_ip}.")
            return {"envelope": _seal(session["secret"], session_id, {"ok": True})}

    def approve_peer(self, peer_id: str) -> dict[str, Any]:
        with self._lock:
            self._expire_pending()
            session = self._owner
            participant = session and session["participants"].get(peer_id)
            if not participant or session["phase"] != "waiting":
                raise ValueError("That computer has not requested to join this session.")
            participant["owner_approved"] = True
            action = self._signed_control(session, {"action": "owner_approved", "peer_id": peer_id})
            try:
                response = self._remote_post(participant["peer_url"] + f"/api/lan-training/control/{session['id']}",
                                             _seal(session["secret"], session["id"], action))
                if not _open(session["secret"], session["id"], response).get("ok"):
                    raise ValueError("The other computer did not confirm the approval.")
            except ValueError:
                participant["owner_approved"] = False
                raise
            return self._owner_status()

    def worker_consent(self, allow: bool) -> dict[str, Any]:
        with self._lock:
            self._expire_pending()
            worker = self._worker
            if not worker or worker["phase"] not in {"waiting", "waiting-owner", "approved"}:
                raise ValueError("There is no pending training approval to change on this computer.")
            proof = {"session_id": worker["id"], "peer_id": self.identity.peer_id, "allowed": bool(allow)}
            payload = {**proof, "signature": self.identity._private_key.sign(_canonical(proof)).hex()}
            response = self._remote_post(worker["coordinator_url"] + f"/api/lan-training/worker-consent/{worker['id']}",
                                         _seal(worker["secret"], worker["id"], payload))
            result = _open(worker["secret"], worker["id"], response)
            if not result.get("ok"):
                raise ValueError(str(result.get("detail", "The coordinator could not record your approval.")))
            worker["worker_approved"] = bool(allow)
            worker["phase"] = ("declined" if not allow else
                                "approved" if worker["owner_approved"] else "waiting-owner")
            return self._worker_status()

    def receive_worker_consent(self, session_id: str, envelope: Any) -> dict[str, Any]:
        with self._lock:
            session = self._owner
            if not session or session["id"] != session_id or session["phase"] != "waiting":
                raise ValueError("That training session is no longer accepting approvals.")
            payload = _open(session["secret"], session_id, envelope)
            peer_id = str(payload.get("peer_id", ""))
            peer = session["participants"].get(peer_id)
            if not peer:
                raise ValueError("That computer has not joined this session.")
            allowed = payload.get("allowed") is True
            try:
                proof = {"session_id": session_id, "peer_id": peer_id, "allowed": allowed}
                signature = bytes.fromhex(payload["signature"])
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(peer["peer_pub"])).verify(signature, _canonical(proof))
            except (KeyError, ValueError, InvalidSignature) as exc:
                raise ValueError("The computer's consent check did not match its identity.") from exc
            peer["worker_approved"] = allowed
            peer["phase"] = ("declined" if not allowed else
                             "approved" if peer["owner_approved"] else "waiting-owner")
            return {"envelope": _seal(session["secret"], session_id, {"ok": True})}

    def _signed_control(self, session: dict[str, Any], control: dict[str, Any]) -> dict[str, Any]:
        payload = {"session_id": session["id"], **control}
        payload["signature"] = self.identity._private_key.sign(_canonical(payload)).hex()
        return payload

    def receive_control(self, session_id: str, envelope: Any) -> dict[str, Any]:
        with self._lock:
            self._expire_pending()
            worker = self._worker
            if not worker or worker["id"] != session_id:
                raise ValueError("This computer has no matching training invite open.")
            payload = _open(worker["secret"], session_id, envelope)
            signature = payload.pop("signature", "")
            try:
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(worker["owner_pub"])).verify(
                    bytes.fromhex(signature), _canonical(payload)
                )
            except (TypeError, ValueError, InvalidSignature) as exc:
                raise ValueError("This start command was not signed by the session owner.") from exc
            if payload.get("peer_id") != self.identity.peer_id:
                raise ValueError("This signed training command was intended for a different computer.")
            action = payload.get("action")
            if action == "owner_approved":
                worker["owner_approved"] = True
                if worker["worker_approved"]:
                    worker["phase"] = "approved"
                return {"envelope": _seal(worker["secret"], session_id, {"ok": True})}
            if action == "progress":
                event = payload.get("event")
                if isinstance(event, dict) and event.get("type") == "epoch" and isinstance(event.get("point"), dict):
                    worker["progress"] = event["point"]
                elif isinstance(event, dict) and event.get("type") == "log":
                    worker["logs"].append(str(event.get("message", ""))[:300])
                    worker["logs"] = worker["logs"][-MAX_LOG_LINES:]
                return {"envelope": _seal(worker["secret"], session_id, {"ok": True})}
            if action == "cancel":
                self._stop_process(worker, "cancelled")
                return {"envelope": _seal(worker["secret"], session_id, {"ok": True})}
            if action != "start" or not worker["worker_approved"] or not worker["owner_approved"] or worker["phase"] != "approved":
                raise ValueError("This computer has not approved the training session.")
            if payload.get("rank") != 1 or payload.get("world_size") != worker["world_size"]:
                raise ValueError("The training start settings do not match this invitation.")
            master_addr = str(payload.get("master_addr", ""))
            try:
                address = ipaddress.ip_address(master_addr)
                if (not (address.is_private or address.is_loopback or address.is_link_local)
                        or address.is_unspecified or address.is_multicast
                        or int(payload.get("master_port", 0)) != MASTER_PORT):
                    raise ValueError
            except (ValueError, TypeError) as exc:
                raise ValueError("The coordinator address or training port is not allowed.") from exc
            worker["phase"] = "starting"
            try:
                self._launch(worker, rank=1, master_addr=master_addr, master_port=MASTER_PORT)
            except Exception as exc:
                worker["phase"] = "failed"
                worker["error"] = str(exc)[:400]
                raise
            return {"envelope": _seal(worker["secret"], session_id, {"ok": True})}

    def start_session(self) -> dict[str, Any]:
        with self._lock:
            self._expire_pending()
            session = self._owner
            if not session or session["phase"] != "waiting":
                raise ValueError("There is no waiting session to start.")
            participants = [p for p in session["participants"].values() if p.get("phase") != "declined"]
            if len(participants) != session["world_size"] - 1 or any(not (p["owner_approved"] and p["worker_approved"]) for p in participants):
                raise ValueError("Wait until every invited computer has joined and both people have approved the session.")
            address = urllib.parse.urlsplit(session["coordinator_url"]).hostname
            try:
                coordinator_ip = ipaddress.ip_address(address or "")
                family = socket.AF_INET6 if coordinator_ip.version == 6 else socket.AF_INET
                with socket.socket(family, socket.SOCK_STREAM) as probe:
                    bind_target = (address, MASTER_PORT, 0, 0) if coordinator_ip.version == 6 else (address, MASTER_PORT)
                    probe.bind(bind_target)
            except OSError as exc:
                raise ValueError(f"TCP port {MASTER_PORT} is already in use or cannot be opened on this computer. Close the other app or check its firewall.") from exc
            except ValueError as exc:
                raise ValueError("The coordinator address must be a private IP address, not a computer name.") from exc
            started = []
            try:
                for rank, peer in enumerate(participants, start=1):
                    control = self._signed_control(session, {
                        "action": "start", "peer_id": peer["peer_id"], "rank": rank,
                        "world_size": session["world_size"], "master_addr": address,
                        "master_port": MASTER_PORT,
                    })
                    response = self._remote_post(peer["peer_url"] + f"/api/lan-training/control/{session['id']}",
                                                 _seal(session["secret"], session["id"], control))
                    if not _open(session["secret"], session["id"], response).get("ok"):
                        raise ValueError("A computer did not confirm it was ready to start.")
                    started.append(peer)
                session["phase"] = "starting"
                self._launch(session, rank=0, master_addr=address, master_port=MASTER_PORT)
            except Exception as exc:
                for peer in started:
                    try:
                        cancel = self._signed_control(session, {"action": "cancel", "peer_id": peer["peer_id"]})
                        self._remote_post(peer["peer_url"] + f"/api/lan-training/control/{session['id']}",
                                          _seal(session["secret"], session["id"], cancel))
                    except Exception:
                        pass
                session["phase"] = "failed"
                session["error"] = str(exc)
                raise ValueError(str(exc)) from exc
            return self._owner_status()

    def _launch(self, target: dict[str, Any], rank: int, master_addr: str, master_port: int) -> None:
        if not _TRAIN_LOCK.acquire(blocking=False):
            raise ValueError("A training run is already using this computer. Wait for it to finish first.")
        config = {
            "session_id": target["id"], "dataset": target["config"]["dataset"],
            "epochs": target["config"]["epochs"], "batchSize": target["config"]["batchSize"],
            "learningRate": target["config"]["learningRate"], "optimizer": target["config"]["optimizer"],
            "layers": target["config"]["layers"], "rank": rank, "world_size": target["world_size"],
            "master_addr": master_addr, "master_port": master_port,
            "output_path": target.get("model_path", ""),
        }
        fd, config_path = tempfile.mkstemp(prefix="lan_train_", suffix=".json", dir=DATA_DIR)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(config, file)
                file.flush(); os.fsync(file.fileno())
            os.chmod(config_path, 0o600)
            worker_command = (
                [sys.executable, "--lan-worker", config_path]
                if getattr(sys, "frozen", False)
                else [sys.executable, "-m", "app.lan_train_worker", config_path]
            )
            worker_env = os.environ.copy()
            worker_env["CNNBUDDY_DATA_DIR"] = APP_DATA_DIR
            process = subprocess.Popen(
                worker_command,
                cwd=_BACKEND_DIR, env=worker_env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, bufsize=1,
            )
            target["process"] = process
            target["config_path"] = config_path
            target["phase"] = "running"
            target["logs"].append(f"Started computer {rank + 1}/{target['world_size']} on CPU; waiting for the other computers.")
            thread = threading.Thread(target=self._read_process, args=(target,), daemon=True,
                                      name=f"lan-train-{target['id'][:8]}-{rank}")
            target["thread"] = thread
            thread.start()
        except Exception:
            _TRAIN_LOCK.release()
            if os.path.exists(config_path):
                os.unlink(config_path)
            raise

    def _broadcast_owner_event(self, session: dict[str, Any], event: dict[str, Any]) -> None:
        for peer in session["participants"].values():
            try:
                control = self._signed_control(session, {
                    "action": "progress", "peer_id": peer["peer_id"], "event": event,
                })
                self._remote_post(peer["peer_url"] + f"/api/lan-training/control/{session['id']}",
                                  _seal(session["secret"], session["id"], control))
            except Exception:
                continue

    def _read_process(self, target: dict[str, Any]) -> None:
        process: subprocess.Popen[str] = target["process"]
        try:
            if process.stdout:
                for line in process.stdout:
                    line = line.rstrip("\r\n")
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        event = {"type": "log", "message": line[:500]}
                    if target is self._owner:
                        self._record_event(target, event)
                        if event.get("type") in {"epoch", "log"}:
                            self._broadcast_owner_event(target, event)
                    else:
                        self._record_event(target, event)
                        self._report_worker_event(target, event)
            return_code = process.wait()
            if target["phase"] == "cancelled":
                return
            target["phase"] = "completed" if return_code == 0 else "failed"
            if return_code != 0:
                target["error"] = f"Training process stopped with exit code {return_code}. Check the messages below."
                if target is self._owner:
                    for peer in target["participants"].values():
                        try:
                            cancel = self._signed_control(target, {"action": "cancel", "peer_id": peer["peer_id"]})
                            self._remote_post(peer["peer_url"] + f"/api/lan-training/control/{target['id']}",
                                              _seal(target["secret"], target["id"], cancel))
                        except Exception:
                            pass
            elif target is not self._owner:
                self._report_worker_event(target, {"type": "worker_finished", "phase": target["phase"]})
        except Exception as exc:
            target["phase"] = "failed"
            target["error"] = str(exc)[:300]
        finally:
            if target.get("config_path") and os.path.exists(target["config_path"]):
                try: os.unlink(target["config_path"])
                except OSError: pass
            try: _TRAIN_LOCK.release()
            except RuntimeError: pass

    def _record_event(self, target: dict[str, Any], event: dict[str, Any]) -> None:
        kind = event.get("type")
        if kind == "epoch":
            target["progress"] = event.get("point")
        elif kind == "done":
            target["progress"] = {"epoch": target["config"]["epochs"], "accuracy": event.get("accuracy"),
                                  "valAccuracy": event.get("valAccuracy"), "loss": event.get("loss")}
            self._bridge_to_chain(target, event)
        elif kind == "error":
            target["error"] = str(event.get("message", "Training failed."))[:400]
        elif kind == "log":
            target["logs"].append(str(event.get("message", ""))[:500])
        target["logs"] = target["logs"][-MAX_LOG_LINES:]

    def measure_session(self, session_id: str) -> dict[str, float]:
        """Re-evaluate a finished session's saved weights on the held-out
        split — exactly the numbers a spot-check must compare against.

        This is the measurement hook: it never invents a number. Without
        PyTorch, without the dataset, or without the weights file it
        refuses by name, so the spot-check posts "spot-check incomplete"
        rather than guessing. Any member holding the weights file can run
        it (the model route serves the bytes over the LAN).
        """
        with self._lock:
            session = self._owner
            if not session or session["id"] != session_id:
                raise ValueError("That training session was not found on this computer.")
            path = session.get("model_path") or ""
        if not path or not os.path.isfile(path):
            raise ValueError("This session has no saved weights file on this "
                             "computer to measure.")
        return measure_weights(path)

    def _bridge_to_chain(self, target: dict[str, Any], event: dict[str, Any]) -> None:
        """Post the finished session's weights into the group's
        tamper-proof checkpoint chain (when the session named a group).

        The held-out accuracy is the declared metric — spot-checks
        compare it against a fresh measurement of the same weights, so
        only valAccuracy bridges. Any refusal (accept gate, banned, no
        group) is recorded on the session and never crashes ingestion.
        """
        group_id = str(target.get("group_id") or "")
        target["bridge"] = None
        target["bridgeError"] = ""
        if not group_id:
            return
        weights_hash = str(event.get("weightsHash") or "")
        val = event.get("valAccuracy")
        if len(weights_hash) != 64 or not all(c in "0123456789abcdef" for c in weights_hash):
            target["bridgeError"] = ("The finished session did not produce a "
                                     "hash-pinned weights file, so nothing was "
                                     "written to the chain.")
            return
        if not isinstance(val, (int, float)) or not math.isfinite(float(val)):
            target["bridgeError"] = ("No held-out accuracy in the finished "
                                     "session, so nothing was written to the "
                                     "chain — a declared metric a spot-check "
                                     "cannot re-measure would be dishonest.")
            return
        from .wan_training import checkpoint_from_session
        config = target["config"]
        title = f"Shared training — {config['dataset']}"
        try:
            bridged = checkpoint_from_session(
                self.identity, group_id, title=title, spec=config,
                weights_hash=weights_hash,
                metrics={"accuracy": round(float(val), 5)})
            target["bridge"] = {"runId": bridged["runId"],
                                "round": bridged["checkpoint"]["round"],
                                "created": bridged["created"]}
            target["bridgeError"] = ""
        except ValueError as exc:
            target["bridge"] = None
            target["bridgeError"] = str(exc)

    def _report_worker_event(self, worker: dict[str, Any], event: dict[str, Any]) -> None:
        proof = {"session_id": worker["id"], "peer_id": self.identity.peer_id, "event": event}
        payload = {**proof, "signature": self.identity._private_key.sign(_canonical(proof)).hex()}
        try:
            self._remote_post(worker["coordinator_url"] + f"/api/lan-training/worker-status/{worker['id']}",
                              _seal(worker["secret"], worker["id"], payload))
        except Exception:
            pass

    def receive_worker_event(self, session_id: str, envelope: Any) -> dict[str, Any]:
        with self._lock:
            session = self._owner
            if not session or session["id"] != session_id:
                raise ValueError("That training session was not found on this computer.")
            payload = _open(session["secret"], session_id, envelope)
            peer_id = str(payload.get("peer_id", "")); peer = session["participants"].get(peer_id)
            if not peer:
                raise ValueError("That computer is not part of this session.")
            proof = {"session_id": session_id, "peer_id": peer_id, "event": payload.get("event")}
            try:
                Ed25519PublicKey.from_public_bytes(bytes.fromhex(peer["peer_pub"])).verify(
                    bytes.fromhex(payload["signature"]), _canonical(proof)
                )
            except (KeyError, ValueError, InvalidSignature) as exc:
                raise ValueError("The training update did not match the computer's identity.") from exc
            event = payload.get("event")
            if isinstance(event, dict):
                if event.get("type") == "epoch":
                    peer["progress"] = event.get("point")
                    peer["phase"] = "running"
                elif event.get("type") == "worker_finished":
                    peer["phase"] = event.get("phase", "completed")
                    if peer["phase"] in {"failed", "cancelled"}:
                        terminal = "cancelled" if peer["phase"] == "cancelled" else "failed"
                        session["phase"] = terminal
                        session["error"] = f"Computer {peer_id[:8]} {('left the session' if terminal == 'cancelled' else 'stopped before finishing')}."
                        self._stop_process(session, terminal)
                        for other in session["participants"].values():
                            if other["peer_id"] == peer_id:
                                continue
                            try:
                                cancel = self._signed_control(session, {"action": "cancel", "peer_id": other["peer_id"]})
                                self._remote_post(other["peer_url"] + f"/api/lan-training/control/{session_id}",
                                                  _seal(session["secret"], session_id, cancel))
                            except Exception:
                                pass
                elif event.get("type") == "error":
                    peer["phase"] = "failed"; peer["error"] = str(event.get("message", ""))[:400]
                    session["phase"] = "failed"
                    session["error"] = f"Computer {peer_id[:8]} reported: {peer['error']}"
                    self._stop_process(session, "failed")
                    for other in session["participants"].values():
                        if other["peer_id"] == peer_id:
                            continue
                        try:
                            cancel = self._signed_control(session, {"action": "cancel", "peer_id": other["peer_id"]})
                            self._remote_post(other["peer_url"] + f"/api/lan-training/control/{session_id}",
                                              _seal(session["secret"], session_id, cancel))
                        except Exception:
                            pass
                elif event.get("type") == "log":
                    session["logs"].append(f"{peer_id[:8]}: {str(event.get('message', ''))[:300]}")
            return {"envelope": _seal(session["secret"], session_id, {"ok": True})}

    def leave_session(self) -> dict[str, Any]:
        with self._lock:
            worker = self._worker
            if not worker or worker["phase"] not in {"starting", "running"}:
                raise ValueError("There is no active shared training on this computer to stop.")
            self._report_worker_event(worker, {"type": "worker_finished", "phase": "cancelled"})
            self._stop_process(worker, "cancelled")
            return self._worker_status()

    def cancel_owner(self) -> dict[str, Any]:
        with self._lock:
            session = self._owner
            if not session:
                return {"ok": True}
            for peer in session["participants"].values():
                try:
                    control = self._signed_control(session, {"action": "cancel", "peer_id": peer["peer_id"]})
                    self._remote_post(peer["peer_url"] + f"/api/lan-training/control/{session['id']}",
                                      _seal(session["secret"], session["id"], control))
                except Exception:
                    pass
            self._stop_process(session, "cancelled")
            return {"ok": True}

    @staticmethod
    def _stop_process(target: dict[str, Any], phase: str) -> None:
        target["phase"] = phase
        process = target.get("process")
        if process and process.poll() is None:
            process.terminate()
            try: process.wait(timeout=3)
            except subprocess.TimeoutExpired: process.kill()

    def clear_finished(self) -> None:
        with self._lock:
            for attr in ("_owner", "_worker"):
                value = getattr(self, attr)
                process = value.get("process") if value else None
                process_done = process is None or process.poll() is not None
                if value and value["phase"] in {"completed", "failed", "cancelled", "declined"} and process_done:
                    setattr(self, attr, None)

    def shutdown(self) -> None:
        if self._owner:
            try:
                self.cancel_owner()
            except Exception:
                pass
        worker = self._worker
        if worker and worker.get("phase") in {"starting", "running"}:
            try:
                self._report_worker_event(worker, {"type": "worker_finished", "phase": "cancelled"})
            except Exception:
                pass
        for target in (self._owner, worker):
            if target:
                self._stop_process(target, "cancelled")


TRAINING = LanTrainingManager()

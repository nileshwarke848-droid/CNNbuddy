"""Pure-Python guards for rejecting oversized CNN training jobs before allocation."""


def estimate_model_parameters(layers: list, num_classes: int = 10, in_channels: int = 1, input_size: int = 28) -> int:
    """Conservative parameter estimate used to reject oversized training jobs before allocation."""
    if len(layers) > 128:
        raise ValueError("A model is limited to 128 blocks to keep it manageable.")
    channels, spatial, flat, total = in_channels, input_size, None, 0
    last_linear = None
    for layer in layers:
        t, p = layer.get("type"), layer.get("params", {})
        if t == "conv2d":
            out = int(p.get("filters", 32)); kernel = int(p.get("kernel", 3)); stride = int(p.get("stride", 1)); pad = int(p.get("padding", 1)); groups = int(p.get("groups", 1))
            if not 1 <= out <= 512 or not 1 <= kernel <= 11 or not 1 <= stride <= 8 or not 0 <= pad <= 10 or groups < 1 or channels % groups or out % groups:
                raise ValueError("Conv2D settings exceed safe limits or use incompatible groups; use 1–512 filters, kernels up to 11, strides up to 8, and valid groups.")
            if flat is not None: raise ValueError("Conv2D can't come after Flatten.")
            total += out * (channels // groups) * kernel * kernel + out
            channels = out; spatial = (spatial + 2 * pad - kernel) // stride + 1
        elif t == "gap":
            if flat is not None: raise ValueError("Global Average Pooling can't come after Flatten.")
            spatial = 1
        elif t == "globalmaxpool":
            if flat is not None: raise ValueError("Global Max Pooling can't come after Flatten.")
            spatial = 1
        elif t == "pad":
            if flat is not None: raise ValueError("Padding can't come after Flatten — there are no pixels left to pad.")
            size = int(p.get("size", 1)); kind = str(p.get("kind", "zero")).lower()
            if not 1 <= size <= 32: raise ValueError("Padding is limited to 1–32 pixels per side.")
            if kind not in ("zero", "reflect"): raise ValueError("Padding can be 'zero' (black edge) or 'reflect' (mirrored edge).")
            spatial += 2 * size
        elif t == "upsample":
            if flat is not None: raise ValueError("Resize can't come after Flatten — there are no pixels left to resize.")
            scale = float(p.get("scale", 2)); mode = str(p.get("mode", "nearest")).lower()
            if not 0.25 <= scale <= 8: raise ValueError("Resize scale must be between 0.25 and 8.")
            if mode not in ("nearest", "bilinear"): raise ValueError("Resize can be 'nearest' (copy the pixel) or 'bilinear' (blend neighbours).")
            spatial = int(spatial * scale + 1e-9)
            if spatial > 4096: raise ValueError("That resize makes the picture too large to train here — use a smaller scale.")
        elif t == "convtranspose":
            if flat is not None: raise ValueError("Upsample Conv can't come after Flatten.")
            out = int(p.get("filters", 32)); kernel = int(p.get("kernel", 3))
            stride = int(p.get("stride", 2)); pad = int(p.get("padding", 1))
            if not 1 <= out <= 512 or not 1 <= kernel <= 11 or not 1 <= stride <= 8 or not 0 <= pad <= 10:
                raise ValueError("Upsample Conv settings exceed safe limits; use 1–512 filters, kernels up to 11, strides up to 8.")
            total += out * channels * kernel * kernel + out
            channels = out
            spatial = (spatial - 1) * stride - 2 * pad + kernel
            if spatial < 1:
                raise ValueError("That Upsample Conv shrinks the picture to nothing instead of growing it. "
                                 "Use a smaller stride, more padding, or a Resize block instead.")
        elif t == "pixelshuffle":
            if flat is not None: raise ValueError("Pixel Shuffle can't come after Flatten.")
            r = int(p.get("scale", 2))
            if not 2 <= r <= 8: raise ValueError("Pixel Shuffle scale must be between 2 and 8.")
            if channels % (r * r):
                raise ValueError(f"Pixel Shuffle with scale {r} needs the channel count ({channels}) divisible by {r * r}. "
                                 "Put a Conv2D with the right number of filters before it, or use Resize instead.")
            channels //= r * r
            spatial *= r
        elif t == "adaptivepool":
            if flat is not None: raise ValueError("Pool-to-size can't come after Flatten.")
            size = int(p.get("size", 4)); kind = str(p.get("kind", "avg")).lower()
            if not 1 <= size <= 256: raise ValueError("Pool-to-size must be between 1 and 256.")
            if kind not in ("avg", "max"): raise ValueError("Pool-to-size can average or take the strongest value.")
            spatial = size
        elif t == "groupnorm":
            groups = int(p.get("groups", 4))
            if flat is not None:
                total += 2 * flat          # becomes LayerNorm over the list
            else:
                if groups < 1 or groups > channels:
                    raise ValueError(f"GroupNorm needs between 1 and {channels} groups for this many channels.")
                if channels % groups:
                    raise ValueError(f"GroupNorm needs the channel count ({channels}) divisible by groups ({groups}). "
                                     f"Pick a divisor of {channels}, or use BatchNorm.")
                total += 2 * channels
        elif t == "alphadropout":
            rate = float(p.get("rate", 0.2))
            if not 0 <= rate <= 0.8: raise ValueError("Alpha Dropout must be between 0 and 0.8.")
        elif t == "gaussnoise":
            std = float(p.get("std", 0.05))
            if not 0 <= std <= 1: raise ValueError("Noise strength must be between 0 and 1.")
        elif t == "bottleneck":
            if flat is not None: raise ValueError("A Bottleneck block can't come after Flatten.")
            f = int(p.get("filters", 32)); stride = int(p.get("stride", 1))
            if not 1 <= f <= 256 or not 1 <= stride <= 2:
                raise ValueError("Bottleneck blocks take 1–256 filters and a stride of 1 or 2.")
            out = f * 4
            total += channels * f + 2 * f          # 1×1 squeeze + its norm
            total += f * f * 9 + 2 * f             # 3×3 work + its norm
            total += f * out + 2 * out             # 1×1 expand + its norm
            if stride != 1 or channels != out: total += channels * out + 2 * out   # skip path
            channels = out; spatial = (spatial - 1) // stride + 1
        elif t == "invertedresidual":
            if flat is not None: raise ValueError("An Inverted Residual block can't come after Flatten.")
            f = int(p.get("filters", 32)); stride = int(p.get("stride", 1)); expand = int(p.get("expand", 4))
            if not 1 <= f <= 512 or not 1 <= stride <= 2 or not 1 <= expand <= 8:
                raise ValueError("Inverted Residual blocks take 1–512 filters, a stride of 1 or 2, and an expand factor of 1–8.")
            hidden = channels * expand
            total += channels * hidden + 2 * hidden     # 1×1 widen + norm
            total += hidden * 9 + 2 * hidden            # depthwise 3×3 + norm
            total += hidden * f + 2 * f                 # 1×1 project + norm
            channels = f; spatial = (spatial - 1) // stride + 1
        elif t == "spatialattention":
            if flat is not None: raise ValueError("Spatial Attention can't come after Flatten — it needs a grid of pixels to point at.")
            k = int(p.get("kernel", 7))
            if not 1 <= k <= 15 or k % 2 == 0: raise ValueError("Spatial Attention takes an odd kernel size from 1 to 15 (7 is the usual choice).")
            total += 2 * k * k + 1
        elif t == "seblock":
            if flat is not None: raise ValueError("Squeeze-and-Excitation can't come after Flatten.")
            reduction = int(p.get("reduction", 8))
            if not 2 <= reduction <= 64:
                raise ValueError("Squeeze-and-Excitation reduction must be between 2 and 64 (8 is a good default).")
            hidden = max(2, channels // reduction)
            total += channels * hidden + hidden + hidden * channels + channels
        elif t in ("maxpool", "avgpool"):
            if flat is not None: raise ValueError(f"{t} can't come after Flatten.")
            size = int(p.get("size", 2)); stride = int(p.get("stride", 2))
            if not 1 <= size <= 16 or not 1 <= stride <= 8: raise ValueError("Pooling size or stride is outside safe limits.")
            spatial = (spatial - size) // stride + 1
        elif t == "resblock":
            if flat is not None: raise ValueError("Residual Block can't come after Flatten.")
            out = int(p.get("filters", 32)); stride = int(p.get("stride", 1))
            if not 1 <= out <= 512 or not 1 <= stride <= 8: raise ValueError("Residual Block settings exceed safe limits.")
            total += channels * out * 9 + out * out * 9 + 4 * out
            if channels != out or stride != 1: total += channels * out + 2 * out
            channels = out; spatial = (spatial - 1) // stride + 1
        elif t == "dense":
            units = int(p.get("units", 128))
            if not 1 <= units <= 2048: raise ValueError("Dense layers are limited to 2,048 units each.")
            incoming = flat if flat is not None else channels * spatial * spatial
            total += incoming * units + units
            flat = units; last_linear = units
        elif t == "flatten":
            flat = channels * spatial * spatial
        if spatial < 1:
            raise ValueError("A layer shrinks the feature map below 1×1; remove or resize that layer.")
        if total > 5_000_000:
            raise ValueError("This model would exceed the 5-million-parameter training limit. Use fewer/smaller blocks to reduce memory use.")
    if last_linear is None:
        total += (flat if flat is not None else channels * spatial * spatial) * num_classes + num_classes
    elif last_linear != num_classes:
        total += last_linear * num_classes + num_classes
    if total > 5_000_000:
        raise ValueError("This model would exceed the 5-million-parameter training limit. Use fewer/smaller blocks to reduce memory use.")
    return total


# ---------------------------------------------------------------------------
# Table (spreadsheet) models — pure-Python planner.
#
# The decisions about which canvas blocks a table model uses live here, with no
# PyTorch, so they can be unit-tested on any machine and reused by the
# pre-flight check. backend/app/model.py only turns the finished plan into real
# layers, which keeps the two from drifting apart.
# ---------------------------------------------------------------------------

PICTURE_ONLY_LAYERS = (
    "conv2d", "maxpool", "avgpool", "resblock", "dropout2d", "gap", "seblock",
    "globalmaxpool", "pad", "upsample", "convtranspose", "pixelshuffle",
    "adaptivepool", "bottleneck", "invertedresidual", "spatialattention",
)
# Blocks that are new for pictures but perfectly sensible on a flat row of numbers.
TABLE_FRIENDLY_LAYERS = ("groupnorm", "alphadropout", "gaussnoise")
_SQUASHING_ACTIVATIONS = ("softmax", "sigmoid", "tanh", "hardtanh")
_KNOWN_ACTIVATIONS = ("relu", "leaky_relu", "elu", "selu", "gelu", "silu", "swish", "mish",
                      "sigmoid", "tanh", "softmax", "hardtanh", "prelu")
MAX_DENSE_UNITS = 2048
DEFAULT_TABLE_HIDDEN = 64


def default_table_plan(in_features: int, outputs: int, task: str = "category") -> dict:
    """CNNbuddy's standard small spreadsheet network, as a plan."""
    hidden = DEFAULT_TABLE_HIDDEN
    steps = [
        {"op": "linear", "in": in_features, "out": hidden, "label": "Dense 64"},
        {"op": "activation", "kind": "relu", "label": "ReLU"},
        {"op": "dropout", "rate": 0.2, "label": "Dropout 0.2"},
        {"op": "linear", "in": hidden, "out": hidden, "label": "Dense 64"},
        {"op": "activation", "kind": "relu", "label": "ReLU"},
        {"op": "dropout", "rate": 0.2, "label": "Dropout 0.2"},
        {"op": "linear", "in": hidden, "out": outputs, "label": f"Answer layer → {outputs}"},
    ]
    return {
        "task": task, "width": in_features, "outputs": outputs, "fallback": True,
        "steps": steps, "parameters": count_table_parameters(steps),
        "used": [f"CNNbuddy's standard spreadsheet network (your canvas had no Dense block): "
                 f"{in_features} → {hidden} → {hidden} → {outputs}"],
        "skipped": [], "removedSoftmax": False,
    }


def count_table_parameters(steps: list) -> int:
    total = 0
    for step in steps:
        op = step.get("op")
        if op == "linear":
            total += int(step["in"]) * int(step["out"]) + int(step["out"])
        elif op in ("batchnorm", "layernorm"):
            total += 2 * int(step["width"])
        elif op == "activation" and step.get("kind") == "prelu":
            total += 1
    return total


def plan_table_model(layers: list, in_features: int, outputs: int, task: str = "category") -> dict:
    """Decide what a spreadsheet model will actually be, without touching PyTorch.

    A row of numbers has no pixels in it, so picture blocks cannot be used. They
    are reported as skipped rather than quietly dropped, and the blocks that do
    make sense for a flat list of numbers — Dense, Dropout, BatchNorm and the
    activations — are used in canvas order. When the canvas has no Dense block at
    all (new projects start empty), CNNbuddy falls back to its standard small
    network and says so out loud.
    """
    in_features = max(1, int(in_features))
    outputs = max(1, int(outputs))
    task = "number" if str(task).lower() == "number" else "category"
    steps: list = []
    used: list = []
    skipped: list = []
    width = in_features
    dense_count = 0

    for layer in layers or []:
        t = str(layer.get("type") or "")
        p = layer.get("params") or {}
        label = str(layer.get("label") or t)
        if t in ("start", "end", "note"):
            continue
        if t in PICTURE_ONLY_LAYERS:
            skipped.append(f"{label} — works on picture pixels, and a spreadsheet row has none")
            continue
        if t == "flatten":
            used.append(f"{label} (already flat — a spreadsheet row is a list of numbers)")
            continue
        if t == "dense":
            try:
                units = int(p.get("units", 64))
            except (TypeError, ValueError):
                units = 64
            if units < 1 or units > MAX_DENSE_UNITS:
                skipped.append(f"{label} — Dense blocks are limited to 1–{MAX_DENSE_UNITS} units")
                continue
            steps.append({"op": "linear", "in": width, "out": units, "label": f"Dense {units}"})
            width = units
            dense_count += 1
            used.append(f"Dense {units}")
            continue
        if t == "dropout":
            try:
                rate = float(p.get("rate", 0.2))
            except (TypeError, ValueError):
                rate = 0.2
            rate = min(max(rate, 0.0), 0.9)
            steps.append({"op": "dropout", "rate": rate, "label": f"Dropout {rate:g}"})
            used.append(f"Dropout {rate:g}")
            continue
        if t == "batchnorm":
            if width < 2:
                skipped.append(f"{label} — needs at least 2 numbers flowing through it")
                continue
            steps.append({"op": "batchnorm", "width": width, "label": "BatchNorm"})
            used.append("BatchNorm")
            continue
        if t == "groupnorm":
            # A row has no channels to group, so the honest equivalent is LayerNorm.
            if width < 2:
                skipped.append(f"{label} — needs at least 2 numbers flowing through it")
                continue
            steps.append({"op": "layernorm", "width": width, "label": "LayerNorm"})
            used.append("LayerNorm (your GroupNorm block, applied to the whole row)")
            continue
        if t == "alphadropout":
            try:
                rate = float(p.get("rate", 0.2))
            except (TypeError, ValueError):
                rate = 0.2
            rate = min(max(rate, 0.0), 0.9)
            steps.append({"op": "alphadropout", "rate": rate, "label": f"Alpha Dropout {rate:g}"})
            used.append(f"Alpha Dropout {rate:g}")
            continue
        if t == "gaussnoise":
            try:
                std = float(p.get("std", 0.05))
            except (TypeError, ValueError):
                std = 0.05
            std = min(max(std, 0.0), 1.0)
            steps.append({"op": "noise", "std": std, "label": f"Noise {std:g}"})
            used.append(f"Noise {std:g} (training only)")
            continue
        if t == "activation":
            kind = str(p.get("kind", "relu")).lower()
            if kind not in _KNOWN_ACTIVATIONS:
                skipped.append(f"{label} — unknown activation '{kind}'")
                continue
            if task == "number" and kind in _SQUASHING_ACTIVATIONS:
                skipped.append(f"{label} — squashes the answer into a fixed range, which is wrong when estimating a number")
                continue
            steps.append({"op": "activation", "kind": kind, "label": label})
            used.append(label if label.lower() != "activation" else kind)
            continue
        skipped.append(f"{label} — not used for spreadsheet models")

    if dense_count == 0:
        plan = default_table_plan(in_features, outputs, task)
        plan["skipped"] = skipped          # still tell the user what was left out and why
        return plan

    removed_softmax = False
    if task == "category" and steps and steps[-1].get("op") == "activation" and steps[-1].get("kind") == "softmax":
        steps.pop()
        removed_softmax = True
        skipped.append("Softmax at the end — removed, because CNNbuddy's scoring step already applies it")

    ends_with_answer = bool(steps) and steps[-1].get("op") == "linear" and steps[-1].get("out") == outputs
    if not ends_with_answer:
        head_label = f"Answer layer → {outputs}" + (" estimated number" if outputs == 1 and task == "number" else " choices")
        steps.append({"op": "linear", "in": width, "out": outputs, "label": head_label})
        used.append(head_label)

    parameters = count_table_parameters(steps)
    if parameters > 5_000_000:
        raise ValueError(f"This spreadsheet model would need {parameters:,} parameters (limit 5,000,000). "
                         "Use smaller Dense blocks — a spreadsheet rarely needs more than 64–256 units.")
    return {
        "task": task, "width": in_features, "outputs": outputs, "fallback": False,
        "steps": steps, "parameters": parameters,
        "used": used, "skipped": skipped, "removedSoftmax": removed_softmax,
    }


def estimate_table_parameters(layers: list, in_features: int, outputs: int, task: str = "category") -> int:
    """Parameter count for a spreadsheet model — same 5-million limit as pictures."""
    return plan_table_model(layers, in_features, outputs, task=task)["parameters"]

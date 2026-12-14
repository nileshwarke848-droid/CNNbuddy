"""Pure-Python guards for rejecting oversized CNN training jobs before allocation.

How big is too big
------------------
The ceiling is 10 billion parameters, set by the owner on 2026-12-04. A parameter
count on its own is a poor proxy for "will this run on your computer", so the
number is a ceiling and the real rule is memory:

  * every parameter is four bytes (float32),
  * training with Adam needs four copies of them — the weights, the gradients and
    two momentum buffers,
  * so a 10-billion-parameter model is about 40 GB of weights and about 160 GB
    while training, before a single picture is loaded.

`memory_verdict()` says that in plain English and refuses only when the model
cannot fit in this machine's memory at all. When memory cannot be read (an
unusual platform, a restricted container) it fails open: the user gets the
numbers and decides, because a wrong refusal is worse than an honest warning.

Set `CNNBUDDY_MAX_PARAMETERS` to a smaller number to keep a classroom machine
safe. It cannot be raised above the ceiling.

Shared (LAN) training keeps its own much lower limit in `lan_training.py`,
because that runs on other people's computers and not just this one.
"""
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

MAX_PARAMETERS_CEILING = 10_000_000_000   # the owner's number, 2026-12-04
MAX_SPATIAL_SIZE = 4096                   # bound shape arithmetic and feature-map dimensions
MAX_FEATURE_MAP_ELEMENTS = 16_777_216     # per-map guard for pathological tensor shapes
MAX_TRAINING_ACTIVATION_BYTES = 512 * 1024 * 1024  # estimated saved activations per training batch
BYTES_PER_PARAMETER = 4                   # float32 weights
TRAINING_MEMORY_FACTOR = 4                # weights + gradients + two Adam moments
MEMORY_WARN_SHARE = 0.5                   # warn once training needs half the machine
ENV_MAX_PARAMETERS = "CNNBUDDY_MAX_PARAMETERS"
CNN_LAYER_TYPES = frozenset({
    "conv2d", "activation", "maxpool", "avgpool", "gap", "seblock", "spatialattention",
    "bottleneck", "invertedresidual", "pad", "upsample", "convtranspose", "pixelshuffle",
    "globalmaxpool", "adaptivepool", "groupnorm", "alphadropout", "gaussnoise", "resblock",
    "batchnorm", "dropout", "dropout2d", "flatten", "dense",
})


def max_parameters() -> int:
    """The parameter ceiling in force: 10 billion, or a lower number if opted into."""
    raw = os.environ.get(ENV_MAX_PARAMETERS)
    if raw is None or not str(raw).strip():
        return MAX_PARAMETERS_CEILING
    try:
        value = int(str(raw).strip().replace("_", "").replace(",", ""))
    except ValueError:
        return MAX_PARAMETERS_CEILING
    if value < 1:
        return MAX_PARAMETERS_CEILING
    return min(value, MAX_PARAMETERS_CEILING)


def total_ram_bytes() -> Optional[int]:
    """Physical memory in bytes, or None when this platform will not say.

    Never raises — an unreadable number must not turn into a false refusal.
    """
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys) or None
            return None
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except Exception:
        return None
    return None


def available_ram_bytes() -> Optional[int]:
    """Best-effort current free physical memory; never raises or guesses."""
    try:
        if sys.platform == "win32":
            import ctypes

            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatusEx()
            status.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullAvailPhys) or None
            return None
        pages = os.sysconf("SC_AVPHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return int(pages) * int(page_size)
    except Exception:
        return None
    return None


def plain_bytes(count: float) -> str:
    """Bytes as something a person reads: 960 bytes, 15.3 MB, 40 GB."""
    value = float(count)
    if abs(value) < 1024:
        return f"{int(value):,} bytes"
    for unit in ("KB", "MB", "GB", "TB"):
        value /= 1024
        if abs(value) < 1024 or unit == "TB":
            text = f"{value:,.1f}".rstrip("0").rstrip(".")
            return f"{text} {unit}"
    return f"{value:,.1f} TB"


def memory_estimate(parameters: int) -> Dict[str, Any]:
    """What a model of this size costs in memory, before any data is loaded."""
    parameters = max(0, int(parameters))
    weights = parameters * BYTES_PER_PARAMETER
    training = weights * TRAINING_MEMORY_FACTOR
    ram = total_ram_bytes()
    return {
        "parameters": parameters,
        "weightBytes": weights,
        "trainingBytes": training,
        "ramBytes": ram,
        "weights": plain_bytes(weights),
        "training": plain_bytes(training),
        "ram": plain_bytes(ram) if ram else None,
        "shareOfRam": round(training / ram, 2) if ram else None,
    }


def memory_verdict(parameters: int) -> Tuple[List[str], Optional[str], Dict[str, Any]]:
    """(warnings, refusal, estimate) for a model of this size, in plain English.

    The refusal is about physics, not policy: it fires only when the weights,
    gradients and momentum buffers cannot fit in this computer's memory.
    """
    estimate = memory_estimate(parameters)
    weights, training, ram = estimate["weightBytes"], estimate["trainingBytes"], estimate["ramBytes"]
    per_million = plain_bytes(1_000_000 * BYTES_PER_PARAMETER * TRAINING_MEMORY_FACTOR)
    if ram is None:
        return [(
            f"This model needs about {estimate['weights']} for its weights and roughly "
            f"{estimate['training']} while training (weights, gradients and two momentum buffers), "
            "before any pictures are loaded. CNNbuddy could not read this computer's memory, so it "
            "cannot say whether that fits — if it does not, the run will crawl or the computer may "
            "freeze."
        )], None, estimate
    if training > ram:
        return [], (
            f"This model would need about {estimate['training']} of memory while training and this "
            f"computer has {estimate['ram']}, so it cannot fit — the run would freeze the machine or "
            f"be killed part-way through. Use fewer or smaller blocks: every 1 million parameters "
            f"costs about {per_million} while training."
        ), estimate
    warnings: List[str] = []
    if training > ram * MEMORY_WARN_SHARE:
        warnings.append(
            f"This model needs about {estimate['training']} of the {estimate['ram']} this computer "
            "has, so training will be slow and other apps may struggle. Close other programs, or use "
            "fewer or smaller blocks."
        )
    return warnings, None, estimate


def _too_big_message(total: int, kind: str = "model") -> str:
    estimate = memory_estimate(total)
    return (
        f"This {kind} would need about {total:,} parameters, above the {max_parameters():,} limit set "
        f"on this computer — roughly {estimate['weights']} of weights and {estimate['training']} while "
        f"training. Use fewer or smaller blocks, or set {ENV_MAX_PARAMETERS} higher if this machine "
        "really has the memory for it."
    )


def estimate_model_parameters(
    layers: list,
    num_classes: int = 10,
    in_channels: int = 1,
    input_size: int = 28,
    batch_size: Optional[int] = None,
) -> int:
    """Estimate parameters and reject unsafe feature-map sizes before allocation.

    When ``batch_size`` is supplied for a training preflight, approximate the
    sum of saved feature-map activations (including the internal maps in compound
    residual blocks) and refuse batches above the fixed memory guard.
    """
    if len(layers) > 128:
        raise ValueError("A model is limited to 128 blocks to keep it manageable.")
    limit = max_parameters()
    if not 1 <= int(in_channels) <= 512:
        raise ValueError("Input channels must be between 1 and 512.")
    if not 1 <= int(input_size) <= MAX_SPATIAL_SIZE:
        raise ValueError(f"Input size must be between 1 and {MAX_SPATIAL_SIZE} pixels.")
    if not 1 <= int(num_classes) <= 100_000:
        raise ValueError("The number of output classes must be between 1 and 100,000.")
    channels, spatial, flat, total = int(in_channels), int(input_size), None, 0
    if batch_size is not None:
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or not 1 <= batch_size <= 128:
            raise ValueError("Training batch size must be between 1 and 128.")
        activation_elements = channels * spatial * spatial
        if activation_elements * batch_size * BYTES_PER_PARAMETER > MAX_TRAINING_ACTIVATION_BYTES:
            raise ValueError("The training batch's input images exceed CNNbuddy's activation-memory guard; reduce the batch size or input dimensions.")
    else:
        activation_elements = 0
    if channels * spatial * spatial > MAX_FEATURE_MAP_ELEMENTS:
        raise ValueError("The input feature map exceeds the per-map limit; reduce the input size or channel count.")
    last_linear = None
    for layer in layers:
        t, p = layer.get("type"), layer.get("params", {})
        if t not in CNN_LAYER_TYPES:
            continue  # placeholder and unknown blocks do not become runtime modules
        extra_activation_elements = 0
        if t == "conv2d":
            out = int(p.get("filters", 32)); kernel = int(p.get("kernel", 3)); stride = int(p.get("stride", 1)); pad = int(p.get("padding", 1)); groups = int(p.get("groups", 1))
            if not 1 <= out <= 512 or not 1 <= kernel <= 11 or not 1 <= stride <= 8 or not 0 <= pad <= 10 or groups < 1 or channels % groups or out % groups:
                raise ValueError("Conv2D settings exceed safe limits or use incompatible groups; use 1–512 filters, kernels up to 11, strides up to 8, and valid groups.")
            if flat is not None: raise ValueError("Conv2D can't come after Flatten.")
            total += out * (channels // groups) * kernel * kernel + out
            channels = out; spatial = (spatial + 2 * pad - kernel) // stride + 1
        elif t == "activation":
            if str(p.get("kind", "relu")).lower() == "prelu":
                total += 1  # nn.PReLU defaults to one learned slope
        elif t == "batchnorm":
            total += 2 * (flat if flat is not None else channels)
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
            input_channels = channels
            out = f * 4
            total += channels * f + 2 * f          # 1×1 squeeze + its norm
            total += f * f * 9 + 2 * f             # 3×3 work + its norm
            total += f * out + 2 * out             # 1×1 expand + its norm
            if stride != 1 or channels != out: total += channels * out + 2 * out   # skip path
            channels = out; spatial = (spatial - 1) // stride + 1
            extra_activation_elements = 2 * f * spatial * spatial
            if stride != 1 or input_channels != out:
                extra_activation_elements += out * spatial * spatial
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
            extra_activation_elements = 2 * hidden * spatial * spatial
        elif t == "spatialattention":
            if flat is not None: raise ValueError("Spatial Attention can't come after Flatten — it needs a grid of pixels to point at.")
            k = int(p.get("kernel", 7))
            if not 1 <= k <= 15 or k % 2 == 0: raise ValueError("Spatial Attention takes an odd kernel size from 1 to 15 (7 is the usual choice).")
            total += 2 * k * k + 1
            extra_activation_elements = 4 * spatial * spatial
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
            if not 1 <= out <= 512 or stride not in (1, 2): raise ValueError("Residual Block settings exceed safe limits; use 1–512 filters and stride 1 or 2.")
            input_channels = channels
            total += channels * out * 9 + out * out * 9 + 4 * out
            if channels != out or stride != 1: total += channels * out + 2 * out
            channels = out; spatial = (spatial - 1) // stride + 1
            extra_activation_elements = 2 * out * spatial * spatial
            if input_channels != out or stride != 1:
                extra_activation_elements += out * spatial * spatial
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
        if flat is None and (spatial > MAX_SPATIAL_SIZE
                             or channels * spatial * spatial > MAX_FEATURE_MAP_ELEMENTS):
            raise ValueError(
                "A feature map exceeds the per-map shape limit (4,096 pixels per side and "
                "16,777,216 values); reduce the input size or resize the layer."
            )
        if batch_size is not None and t != "flatten":
            current_elements = flat if flat is not None else channels * spatial * spatial
            activation_elements += current_elements + extra_activation_elements
            if activation_elements * batch_size * BYTES_PER_PARAMETER > MAX_TRAINING_ACTIVATION_BYTES:
                raise ValueError(
                    f"Estimated training activations for batch size {batch_size} exceed CNNbuddy's "
                    f"{plain_bytes(MAX_TRAINING_ACTIVATION_BYTES)} memory guard; reduce the batch size "
                    "or simplify or resize the model."
                )
        if total > limit:
            raise ValueError(_too_big_message(total))
    final_layer_added = last_linear is None or last_linear != num_classes
    if last_linear is None:
        total += (flat if flat is not None else channels * spatial * spatial) * num_classes + num_classes
    elif last_linear != num_classes:
        total += last_linear * num_classes + num_classes
    if batch_size is not None and final_layer_added:
        activation_elements += num_classes
        if activation_elements * batch_size * BYTES_PER_PARAMETER > MAX_TRAINING_ACTIVATION_BYTES:
            raise ValueError(
                f"Estimated training activations for batch size {batch_size} exceed CNNbuddy's "
                f"{plain_bytes(MAX_TRAINING_ACTIVATION_BYTES)} memory guard; reduce the batch size "
                "or simplify or resize the model."
            )
    if total > limit:
        raise ValueError(_too_big_message(total))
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
    if parameters > max_parameters():
        raise ValueError(f"{_too_big_message(parameters, 'spreadsheet model')} "
                         "Use smaller Dense blocks — a spreadsheet rarely needs more than 64–256 units.")
    return {
        "task": task, "width": in_features, "outputs": outputs, "fallback": False,
        "steps": steps, "parameters": parameters,
        "used": used, "skipped": skipped, "removedSoftmax": removed_softmax,
    }


def estimate_table_parameters(layers: list, in_features: int, outputs: int, task: str = "category") -> int:
    """Parameter count for a spreadsheet model — same 5-million limit as pictures."""
    return plan_table_model(layers, in_features, outputs, task=task)["parameters"]

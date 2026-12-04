"""Build a PyTorch CNN from CNNbuddy layer JSON."""
import torch
import torch.nn as nn

from .model_limits import PICTURE_ONLY_LAYERS, estimate_model_parameters, plan_table_model

# Blocks that need a grid of pixels. Listed once so build_model, the shape
# simulator, the parameter guard and the table planner cannot drift apart.
PICTURE_BLOCKS = tuple(PICTURE_ONLY_LAYERS)


def _safe_stride(value, cap: int = 2) -> int:
    """Clamp a stride to 1..cap so a bad number cannot divide by zero or invert a picture."""
    try:
        stride = int(value)
    except (TypeError, ValueError):
        return 1
    return max(1, min(cap, stride))


def _scaled_size(spatial: int, scale: float) -> int:
    """Resize maths that matches PyTorch's Upsample and the TypeScript mirror."""
    return int(spatial * scale + 1e-9)


def _activation(kind: str):
    table = {
        "relu": nn.ReLU,
        "leaky_relu": lambda: nn.LeakyReLU(0.1),
        "elu": nn.ELU,
        "selu": nn.SELU,
        "gelu": nn.GELU,
        "silu": nn.SiLU,
        "swish": nn.SiLU,
        "mish": nn.Mish,
        "sigmoid": nn.Sigmoid,
        "tanh": nn.Tanh,
        "softmax": lambda: nn.Softmax(dim=1),
        "hardtanh": nn.Hardtanh,
        "prelu": nn.PReLU,
    }
    factory = table.get(kind)
    if factory is None:
        known = ", ".join(sorted(table))
        raise ValueError(f"Unknown activation kind '{kind}'. Known: {known}.")
    return factory()


class ResidualBlock(nn.Module):
    """Basic ResNet block: two 3×3 convs + identity (or 1×1) skip connection."""

    def __init__(self, cin: int, filters: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, filters, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(filters)
        self.conv2 = nn.Conv2d(filters, filters, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(filters)
        self.relu = nn.ReLU()
        self.downsample = None
        if stride != 1 or cin != filters:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, filters, 1, stride=stride, bias=False),
                nn.BatchNorm2d(filters),
            )

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: the model learns how much each feature map matters.

    Averages each feature map to one number ("squeeze"), passes those numbers
    through a tiny two-layer network, and multiplies each map by the 0-1 weight
    it gets back ("excite"). The shape is unchanged, it costs very few
    parameters, and it usually buys real accuracy. This is *channel* attention:
    it decides which kinds of feature to trust, not where in the picture to look.
    """

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = int(channels)
        self.reduction = max(2, int(reduction))
        hidden = max(2, self.channels // self.reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Linear(self.channels, hidden), nn.ReLU(),
            nn.Linear(hidden, self.channels), nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.gate(self.pool(x).flatten(1)).unsqueeze(-1).unsqueeze(-1)
        return x * scale


class Bottleneck(nn.Module):
    """ResNet bottleneck: squeeze 1x1, work 3x3, expand 1x1 — with a skip.

    The classic deep-network block. It is one module from the outside, so a flat
    nn.Sequential can run it even though it branches inside (exactly like
    ResidualBlock and SEBlock already do).
    """

    expansion = 4

    def __init__(self, cin: int, filters: int, stride: int = 1):
        super().__init__()
        mid = max(1, int(filters))
        out = mid * self.expansion
        self.out_channels = out
        self.conv1 = nn.Conv2d(cin, mid, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid, 3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, out, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(out)
        self.relu = nn.ReLU()
        self.downsample = None
        if stride != 1 or cin != out:
            self.downsample = nn.Sequential(
                nn.Conv2d(cin, out, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out),
            )

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class InvertedResidual(nn.Module):
    """MobileNetV2 block: widen 1x1, depthwise 3x3, project 1x1 back down.

    "Inverted" because it goes narrow -> wide -> narrow, the opposite of the
    ResNet bottleneck. Cheap on a phone-class budget, which is why MobileNet uses
    it. Skips only when the stride is 1 and the width does not change.
    """

    def __init__(self, cin: int, filters: int, stride: int = 1, expand: int = 4):
        super().__init__()
        stride = 1 if int(stride) < 1 else min(2, int(stride))
        expand = max(1, min(8, int(expand)))
        hidden = max(1, int(cin) * expand)
        self.out_channels = int(filters)
        self.use_skip = (stride == 1 and int(cin) == int(filters))
        self.conv1 = nn.Conv2d(cin, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, stride=stride, padding=1, groups=hidden, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.conv3 = nn.Conv2d(hidden, int(filters), 1, bias=False)
        self.bn3 = nn.BatchNorm2d(int(filters))
        self.relu = nn.ReLU6()

    def forward(self, x):
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return out + x if self.use_skip else out


class SpatialAttention(nn.Module):
    """Where to look: score every pixel 0-1 and turn the picture up or down there.

    Averages and maxes across the channels (so it keeps 2 maps), convolves them
    into a single 0-1 mask, and multiplies. This is the complement of the SE
    block: SE decides *which features* to trust, this decides *which places*.
    """

    def __init__(self, kernel: int = 7):
        super().__init__()
        k = max(1, int(kernel))
        if k % 2 == 0:
            k += 1
        self.kernel = k
        self.conv = nn.Conv2d(2, 1, k, padding=k // 2, bias=True)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        top = x.amax(dim=1, keepdim=True)
        return x * self.sigmoid(self.conv(torch.cat([mean, top], dim=1)))


class GaussianNoise(nn.Module):
    """Training-only jitter: adds noise while learning, does nothing when predicting.

    A regularizer like Dropout, but instead of switching neurons off it makes the
    numbers slightly wrong on purpose, so the model cannot lean on exact values.
    """

    def __init__(self, std: float = 0.05):
        super().__init__()
        self.std = max(0.0, float(std))

    def forward(self, x):
        if not self.training or self.std == 0.0:
            return x
        return x + torch.randn_like(x) * self.std


def build_model(layers: list, num_classes: int = 10, in_channels: int = 1, input_size: int = 28):
    """layers: list of dicts {type, params}"""
    modules = []
    channels = in_channels
    flat_size = None  # computed lazily

    # First pass: build conv stack, track spatial size
    spatial = input_size
    for layer in layers:
        t = layer.get("type")
        p = layer.get("params", {})
        if flat_size is not None and t in PICTURE_BLOCKS:
            raise ValueError(f"'{t}' works on a grid of pixels, and a Flatten already turned that grid into one long list. "
                             f"Move '{t}' above the Flatten, or use Dense/Dropout/BatchNorm/GroupNorm below it.")
        if t == "conv2d":
            out_ch = int(p.get("filters", 32))
            k = int(p.get("kernel", 3))
            s = int(p.get("stride", 1))
            pad = int(p.get("padding", 1))
            groups = int(p.get("groups", 1))
            if groups > 1 and channels % groups != 0:
                raise ValueError(
                    f"Grouped/depthwise conv needs input channels ({channels}) divisible by groups ({groups}). "
                    f"Add a Pointwise (1x1) conv first to expand channels, or lower groups to a divisor of {channels}.")
            modules.append(nn.Conv2d(channels, out_ch, k, stride=s, padding=pad, groups=groups))
            channels = out_ch
            spatial = (spatial + 2 * pad - k) // s + 1
        elif t == "activation":
            kind = str(p.get("kind", "relu")).lower()
            modules.append(_activation(kind))
        elif t == "maxpool":
            size = int(p.get("size", 2))
            stride = int(p.get("stride", 2))
            modules.append(nn.MaxPool2d(size, stride=stride))
            spatial = (spatial - size) // stride + 1
        elif t == "avgpool":
            size = int(p.get("size", 2))
            stride = int(p.get("stride", 2))
            modules.append(nn.AvgPool2d(size, stride=stride))
            spatial = (spatial - size) // stride + 1
        elif t == "gap":
            # Adaptive pool to 1x1, then flatten: a Dense after this needs only
            # `channels` inputs instead of channels x width x height, which is what
            # keeps real-photo models under the 5-million-parameter limit.
            modules.append(nn.AdaptiveAvgPool2d(1))
            modules.append(nn.Flatten())
            spatial = 1
            flat_size = channels
        elif t == "seblock":
            modules.append(SEBlock(channels, int(p.get("reduction", 8))))
        elif t == "spatialattention":
            modules.append(SpatialAttention(int(p.get("kernel", 7))))
        elif t == "bottleneck":
            f = max(1, int(p.get("filters", 32)))
            stride = _safe_stride(p.get("stride", 1))
            modules.append(Bottleneck(channels, f, stride))
            channels = f * Bottleneck.expansion
            spatial = (spatial - 1) // stride + 1
        elif t == "invertedresidual":
            f = max(1, int(p.get("filters", 32)))
            stride = _safe_stride(p.get("stride", 1))
            modules.append(InvertedResidual(channels, f, stride, int(p.get("expand", 4))))
            channels = f
            spatial = (spatial - 1) // stride + 1
        elif t == "pad":
            size = max(0, int(p.get("size", 1)))
            kind = str(p.get("kind", "zero")).lower()
            modules.append(nn.ReflectionPad2d(size) if kind == "reflect" else nn.ZeroPad2d(size))
            spatial = spatial + 2 * size
        elif t == "upsample":
            scale = min(8.0, max(0.25, float(p.get("scale", 2))))
            mode = str(p.get("mode", "nearest")).lower()
            if mode == "bilinear":
                modules.append(nn.Upsample(scale_factor=scale, mode="bilinear", align_corners=False))
            else:
                modules.append(nn.Upsample(scale_factor=scale, mode="nearest"))
            spatial = _scaled_size(spatial, scale)
        elif t == "convtranspose":
            f = max(1, int(p.get("filters", 32)))
            k = max(1, int(p.get("kernel", 3)))
            stride = _safe_stride(p.get("stride", 2), cap=8)
            pad = max(0, int(p.get("padding", 1)))
            modules.append(nn.ConvTranspose2d(channels, f, k, stride=stride, padding=pad))
            channels = f
            spatial = (spatial - 1) * stride - 2 * pad + k
            if spatial < 1:
                raise ValueError("That Upsample Conv shrinks the picture to nothing instead of growing it. "
                                 "Use a smaller stride, more padding, or a Resize block instead.")
        elif t == "pixelshuffle":
            r = max(2, int(p.get("scale", 2)))
            if channels % (r * r) != 0:
                raise ValueError(f"Pixel Shuffle with scale {r} needs the channel count ({channels}) to be divisible by {r * r}. "
                                 f"Put a Conv2D with {r * r * max(1, channels // (r * r))} filters before it, or use Resize instead.")
            modules.append(nn.PixelShuffle(r))
            channels = channels // (r * r)
            spatial = spatial * r
        elif t == "globalmaxpool":
            modules.append(nn.AdaptiveMaxPool2d(1))
            modules.append(nn.Flatten())
            spatial = 1
            flat_size = channels
        elif t == "adaptivepool":
            size = max(1, int(p.get("size", 4)))
            kind = str(p.get("kind", "avg")).lower()
            modules.append(nn.AdaptiveMaxPool2d(size) if kind == "max" else nn.AdaptiveAvgPool2d(size))
            spatial = size
        elif t == "groupnorm":
            groups = max(1, int(p.get("groups", 4)))
            if flat_size is not None:
                # After a Flatten there are no channels left to group, so the
                # honest equivalent is LayerNorm over the list.
                modules.append(nn.LayerNorm(flat_size))
            else:
                if channels % groups != 0:
                    raise ValueError(f"GroupNorm needs the channel count ({channels}) divisible by groups ({groups}). "
                                     f"Pick a divisor of {channels}, or use BatchNorm.")
                modules.append(nn.GroupNorm(groups, channels))
        elif t == "alphadropout":
            modules.append(nn.AlphaDropout(float(p.get("rate", 0.2))))
        elif t == "gaussnoise":
            modules.append(GaussianNoise(float(p.get("std", 0.05))))
        elif t == "resblock":
            f = max(1, int(p.get("filters", 32)))
            stride = _safe_stride(p.get("stride", 1))
            modules.append(ResidualBlock(channels, f, stride))
            channels = f
            spatial = (spatial - 1) // stride + 1
        elif t == "batchnorm":
            if flat_size is not None:
                modules.append(nn.BatchNorm1d(flat_size))
            else:
                modules.append(nn.BatchNorm2d(channels))
        elif t == "dropout":
            modules.append(nn.Dropout(float(p.get("rate", 0.3))))
        elif t == "dropout2d":
            modules.append(nn.Dropout2d(float(p.get("rate", 0.25))))
        elif t == "flatten":
            modules.append(nn.Flatten())
            flat_size = channels * spatial * spatial
        elif t == "dense":
            units = int(p.get("units", 128))
            if flat_size is None:
                # No flatten yet — assume flattened
                flat_size = channels * spatial * spatial
                modules.append(nn.Flatten())
            modules.append(nn.Linear(flat_size, units))
            flat_size = units

    # Ensure output layer exists
    if flat_size is None:
        flat_size = channels * spatial * spatial
        modules.append(nn.Flatten())
        modules.append(nn.Linear(flat_size, num_classes))
    else:
        # If last dense is not num_classes, add final classifier
        # Check last Linear
        last_linear = None
        for m in reversed(modules):
            if isinstance(m, nn.Linear):
                last_linear = m
                break
        if last_linear is not None and last_linear.out_features != num_classes:
            modules.append(nn.Linear(last_linear.out_features, num_classes))

    model = nn.Sequential(*modules)
    return model


def build_table_model(layers: list, in_features: int, outputs: int, task: str = "category"):
    """Build a spreadsheet (table) model from the user's canvas.

    All the *decisions* — which canvas blocks apply to a row of numbers, in what
    order, how wide, what gets skipped and why — live in the PyTorch-free
    ``model_limits.plan_table_model`` so they can be unit-tested anywhere and
    shared with the pre-flight check. This function only turns that plan into
    real layers.

    Returns (model, plan).
    """
    plan = plan_table_model(layers, in_features, outputs, task=task)
    return table_model_from_plan(plan), plan


def table_model_from_plan(plan: dict):
    """Turn a table-model plan back into real layers.

    Prediction calls this with the plan stored beside the weights, so it rebuilds
    exactly the network that was trained. It never depends on the canvas still
    looking the same, and it cannot quietly use a different model than the one
    that produced the score.
    """
    steps = (plan or {}).get("steps") or []
    if not steps:
        raise ValueError("That spreadsheet model has no saved shape - train it again to save one.")
    modules = []
    for step in steps:
        op = step.get("op")
        if op == "linear":
            modules.append(nn.Linear(int(step["in"]), int(step["out"])))
        elif op == "dropout":
            modules.append(nn.Dropout(float(step["rate"])))
        elif op == "batchnorm":
            modules.append(nn.BatchNorm1d(int(step["width"])))
        elif op == "layernorm":
            modules.append(nn.LayerNorm(int(step["width"])))
        elif op == "alphadropout":
            modules.append(nn.AlphaDropout(float(step["rate"])))
        elif op == "noise":
            modules.append(GaussianNoise(float(step["std"])))
        elif op == "activation":
            modules.append(_activation(str(step["kind"])))
        else:
            raise ValueError(f"Unknown table model step '{op}'")
    model = nn.Sequential(*modules)
    expected = int((plan or {}).get("parameters") or 0)
    actual = sum(p.numel() for p in model.parameters())
    if expected and abs(actual - expected) > 8:
        raise ValueError(f"The saved spreadsheet model does not match its recipe (planned {expected:,} parameters, built {actual:,}) - train it again.")
    return model


def model_summary(model) -> str:
    return str(model)

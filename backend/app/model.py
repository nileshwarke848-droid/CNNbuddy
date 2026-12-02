"""Build a PyTorch CNN from CNNbuddy layer JSON."""
import torch
import torch.nn as nn

from .model_limits import estimate_model_parameters, plan_table_model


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
        if flat_size is not None and t in ("conv2d", "maxpool", "avgpool", "resblock", "dropout2d", "gap", "seblock"):
            raise ValueError(f"'{t}' can't come after a Flatten — only Dense/Dropout/BatchNorm below it. Move it above the Flatten.")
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
        elif t == "resblock":
            f = int(p.get("filters", 32))
            stride = int(p.get("stride", 1))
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

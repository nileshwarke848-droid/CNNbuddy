"""Build a PyTorch CNN from CNNbuddy layer JSON."""
import torch
import torch.nn as nn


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
        return nn.ReLU()
    return factory()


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
        if t == "conv2d":
            out_ch = int(p.get("filters", 32))
            k = int(p.get("kernel", 3))
            s = int(p.get("stride", 1))
            pad = int(p.get("padding", 1))
            groups = int(p.get("groups", 1))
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


def model_summary(model) -> str:
    return str(model)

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

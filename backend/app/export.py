"""Export model as PyTorch / Keras Python code — dims computed, not guessed."""
import re

from .shapes import dataset_meta


def validate_onnx_config(layers, dataset: str = "mnist") -> dict:
    """Normalize and bound a CNN before doing an ONNX export."""
    _guard_csv(dataset)
    from .lan_training import _clean_layer_list, validate_job_config
    raw_dataset = str(dataset or "mnist").strip()
    normalized_dataset = raw_dataset.casefold()
    if normalized_dataset.startswith("custom:"):
        slug = raw_dataset.split(":", 1)[1]
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", slug):
            raise ValueError("Choose a valid custom image-folder dataset before exporting ONNX.")
        clean_layers, parameters = _clean_layer_list(layers, "custom")
        return {"dataset": f"custom:{slug}", "layers": clean_layers, "estimatedParameters": parameters}
    if normalized_dataset not in {"mnist", "fashion", "cifar10"}:
        raise ValueError("ONNX export supports MNIST, Fashion-MNIST, CIFAR-10, and custom image folders.")
    return validate_job_config({"dataset": normalized_dataset, "layers": layers})


def export_onnx_model(layers, dataset: str = "mnist") -> bytes:
    """Export the current trained CNN as a checked ONNX inference graph.

    The graph accepts float32 NCHW tensors that already have the dataset's
    CNNbuddy normalization applied and returns raw class logits.
    """
    import io
    import json
    import os

    import onnx
    import torch
    from .model import build_model
    from .train import MODEL_PATH
    from .lan_model import PREPROCESSING_IDS

    config = validate_onnx_config(layers, dataset)
    meta = dataset_meta(config["dataset"])
    model = build_model(config["layers"], num_classes=meta["num_classes"],
                        in_channels=meta["in_channels"], input_size=meta["input_size"]).cpu()
    if not os.path.isfile(MODEL_PATH):
        raise ValueError("Train this architecture first, or import a compatible trained model, before exporting ONNX.")
    try:
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
    except Exception as exc:
        raise ValueError("The saved weights do not match this canvas. Train it or import matching weights before exporting ONNX.") from exc
    model.eval()
    preprocessing = PREPROCESSING_IDS.get(config["dataset"], "custom-folder-to-tensor-normalize-0.5-0.5-v1")
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    dummy = torch.zeros(1, meta["in_channels"], meta["input_size"], meta["input_size"], dtype=torch.float32)
    stream = io.BytesIO()
    try:
        torch.onnx.export(
            model, dummy, stream, export_params=True, opset_version=17,
            do_constant_folding=True, input_names=["images"], output_names=["logits"],
            dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}},
            dynamo=False,
        )
        graph = onnx.load_model_from_string(stream.getvalue())
        onnx.helper.set_model_props(graph, {
            "cnnbuddy.format": "cnn-model-v1",
            "cnnbuddy.dataset": config["dataset"],
            "cnnbuddy.preprocessing": preprocessing,
            "cnnbuddy.input": f"float32 NCHW [batch,{meta['in_channels']},{meta['input_size']},{meta['input_size']}], normalized per dataset",
            "cnnbuddy.output": "raw class logits; apply softmax for probabilities",
            "cnnbuddy.layers": json.dumps(config["layers"], ensure_ascii=False, sort_keys=True, separators=(",", ":")),
            "cnnbuddy.parameters": str(parameter_count),
        })
        onnx.checker.check_model(graph)
        return graph.SerializeToString()
    except Exception as exc:
        raise ValueError(f"The ONNX exporter could not produce a checked graph: {str(exc)[:240]}") from exc


class KerasUnsupportedError(Exception):
    """Raised when the architecture can't be faithfully expressed in Keras Sequential."""

RESBLOCK_DEF = '''class ResidualBlock(nn.Module):
    # Basic ResNet block: two 3x3 convs + identity (or 1x1) skip connection.
    def __init__(self, cin, filters, stride=1):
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

'''


SEBLOCK_DEF = '''class SEBlock(nn.Module):
    # Squeeze-and-Excitation: score each feature map 0..1 and turn it up or down.
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(2, int(channels) // max(2, int(reduction)))
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.gate = nn.Sequential(
            nn.Linear(int(channels), hidden), nn.ReLU(),
            nn.Linear(hidden, int(channels)), nn.Sigmoid(),
        )

    def forward(self, x):
        scale = self.gate(self.pool(x).flatten(1)).unsqueeze(-1).unsqueeze(-1)
        return x * scale

'''


def _sim(layers, in_channels, input_size):
    spatial = input_size
    channels = in_channels
    flat = None
    steps = []
    for layer in layers:
        t = layer.get("type")
        p = layer.get("params", {})
        if t == "conv2d":
            k, s, pad = int(p.get("kernel", 3)), int(p.get("stride", 1)), int(p.get("padding", 1))
            f = int(p.get("filters", 32))
            steps.append(("conv2d", dict(p), channels, f, (spatial + 2 * pad - k) // s + 1))
            spatial = (spatial + 2 * pad - k) // s + 1
            channels = f
        elif t == "maxpool":
            size, stride = int(p.get("size", 2)), int(p.get("stride", 2))
            steps.append(("maxpool", dict(p), channels, channels, (spatial - size) // stride + 1))
            spatial = (spatial - size) // stride + 1
        elif t == "avgpool":
            size, stride = int(p.get("size", 2)), int(p.get("stride", 2))
            steps.append(("avgpool", dict(p), channels, channels, (spatial - size) // stride + 1))
            spatial = (spatial - size) // stride + 1
        elif t == "gap":
            steps.append(("gap", dict(p), channels, channels, 1))
            spatial = 1
            flat = channels
        elif t == "seblock":
            steps.append(("seblock", dict(p), channels, channels, spatial))
        elif t == "resblock":
            f = int(p.get("filters", 32))
            stride = int(p.get("stride", 1))
            steps.append(("resblock", dict(p), channels, f, (spatial - 1) // stride + 1))
            spatial = (spatial - 1) // stride + 1
            channels = f
        elif t == "flatten":
            flat = channels * spatial * spatial
            steps.append(("flatten", dict(p), channels, channels, spatial))
        elif t == "dense":
            if flat is None:
                flat = channels * spatial * spatial
            units = int(p.get("units", 128))
            steps.append(("dense", dict(p), flat, units, None))
            flat = units
        elif t == "activation":
            steps.append(("activation", dict(p), channels, channels, spatial))
        elif t == "batchnorm":
            if flat is not None:
                steps.append(("batchnorm", dict(p), flat, flat, None))
            else:
                steps.append(("batchnorm", dict(p), channels, channels, spatial))
        elif t == "dropout":
            steps.append(("dropout", dict(p), flat if flat is not None else channels, flat if flat is not None else channels, spatial if flat is None else None))
        elif t == "dropout2d":
            steps.append(("dropout2d", dict(p), flat if flat is not None else channels, flat if flat is not None else channels, spatial if flat is None else None))
    if flat is None:
        flat = channels * spatial * spatial
    return steps, channels, spatial, flat


def _guard_csv(dataset: str):
    if str(dataset).lower().startswith("csv:"):
        raise ValueError("Code export covers picture models only so far — a spreadsheet model does train from your canvas blocks, but there is no export for it yet. Use an image dataset (mnist / fashion / cifar10 / your own image folder).")


def _guard_order(layers):
    seen_flat = False
    for l in layers:
        t = l.get("type")
        if t == "flatten":
            seen_flat = True
            continue
        if seen_flat and t in ("conv2d", "maxpool", "avgpool", "resblock", "dropout2d", "gap", "seblock"):
            raise ValueError(f"'{t}' can't come after a Flatten — only Dense/Dropout/BatchNorm below it. Move it above the Flatten.")


def export_pytorch_code(layers, dataset: str = "mnist") -> str:
    _guard_csv(dataset)
    _guard_order(layers)
    meta = dataset_meta(dataset)
    in_ch, size = meta["in_channels"], meta["input_size"]
    num_classes = meta["num_classes"]
    steps, _, _, _ = _sim(layers, in_ch, size)

    uses_resblock = any(k == "resblock" for k, *_ in steps)
    uses_seblock = any(k == "seblock" for k, *_ in steps)
    lines = [
        "# Generated by CNNbuddy — PyTorch version (run with: python model_pytorch.py)",
        "import torch",
        "import torch.nn as nn",
        "",
    ]
    if uses_resblock:
        lines.append(RESBLOCK_DEF)
    if uses_seblock:
        lines.append(SEBLOCK_DEF)
    lines += [
        "in_channels = " + str(in_ch),
        "input_size = " + str(size),
        "num_classes = " + str(num_classes),
        "",
        "model = nn.Sequential(",
    ]
    flattened = False
    for kind, p, cin, cout, _s in steps:
        if kind == "conv2d":
            f = int(p.get("filters", 32))
            k = int(p.get("kernel", 3))
            groups = int(p.get("groups", 1))
            grp = f", groups={groups}" if groups > 1 else ""
            lines.append(f"    nn.Conv2d({cin}, {f}, {k}, stride={int(p.get('stride', 1))}, padding={int(p.get('padding', 1))}{grp}),")
        elif kind == "activation":
            kind_map = {
                "relu": "nn.ReLU()", "leaky_relu": "nn.LeakyReLU(0.1)", "elu": "nn.ELU()",
                "selu": "nn.SELU()", "gelu": "nn.GELU()", "silu": "nn.SiLU()", "swish": "nn.SiLU()",
                "mish": "nn.Mish()", "sigmoid": "nn.Sigmoid()", "tanh": "nn.Tanh()",
                "softmax": "nn.Softmax(dim=1)", "hardtanh": "nn.Hardtanh()", "prelu": "nn.PReLU()",
            }
            act_kind = str(p.get("kind", "relu")).lower()
            if act_kind in kind_map:
                lines.append(f"    {kind_map[act_kind]},")
            else:
                lines.append(f"    nn.ReLU(),  # WARNING: '{act_kind}' unknown to the exporter — substituted ReLU, check your gates!")
        elif kind == "maxpool":
            lines.append(f"    nn.MaxPool2d({int(p.get('size', 2))}, stride={int(p.get('stride', 2))}),")
        elif kind == "avgpool":
            lines.append(f"    nn.AvgPool2d({int(p.get('size', 2))}, stride={int(p.get('stride', 2))}),")
        elif kind == "gap":
            lines.append("    nn.AdaptiveAvgPool2d(1),  # global average pooling: each feature map becomes one number")
            lines.append("    nn.Flatten(),")
            flattened = True
        elif kind == "seblock":
            lines.append(f"    SEBlock({cin}, reduction={int(p.get('reduction', 8))}),  # channel attention gate")
        elif kind == "resblock":
            f = int(p.get("filters", 32))
            lines.append(f"    ResidualBlock({cin}, {f}, stride={int(p.get('stride', 1))}),  # skip connection")
        elif kind == "batchnorm":
            lines.append(f"    nn.BatchNorm1d({cin})," if flattened else f"    nn.BatchNorm2d({cin}),")
        elif kind == "dropout":
            lines.append(f"    nn.Dropout({float(p.get('rate', 0.3))}),")
        elif kind == "dropout2d":
            lines.append(f"    nn.Dropout2d({float(p.get('rate', 0.25))}),")
        elif kind == "flatten":
            lines.append("    nn.Flatten(),")
            flattened = True
        elif kind == "dense":
            if not flattened:
                lines.append("    nn.Flatten(),")  # match training: auto-flatten before dense
                flattened = True
            lines.append(f"    nn.Linear({cin}, {cout}),")
    tail = _tail_linear(steps, num_classes)
    if tail != num_classes:  # match training: only append classifier on mismatch
        lines.append(f"    nn.Linear({tail}, {num_classes}),")
    lines += [
        ")",
        "",
        'if __name__ == "__main__":',
        "    x = torch.randn(1, in_channels, input_size, input_size)",
        "    print(model(x).shape)",
    ]
    return "\n".join(lines)


def _tail_linear(steps, num_classes):
    flat = None
    for kind, p, cin, cout, _s in steps:
        if kind == "dense":
            flat = cout
    return flat if flat is not None else 128


def export_keras_code(layers, dataset: str = "mnist") -> str:
    _guard_csv(dataset)
    _guard_order(layers)
    if any(l.get("type") == "resblock" for l in layers):
        raise KerasUnsupportedError(
            "Residual blocks need skip connections, which Keras Sequential cannot express. "
            "Use Export PyTorch (fully supported), or replace the Residual Block with Conv2D + BatchNorm + ReLU layers."
        )
    if any(l.get("type") == "seblock" for l in layers):
        raise KerasUnsupportedError(
            "The Squeeze-and-Excitation block branches (it averages the maps, scores them, then multiplies), "
            "which Keras Sequential cannot express. Use Export PyTorch (fully supported), or remove that block."
        )
    meta = dataset_meta(dataset)
    shape = meta["shape"]
    num_classes = meta["num_classes"]
    steps, _, _, _ = _sim(layers, meta["in_channels"], meta["input_size"])

    lines = [
        "# Generated by CNNbuddy — Keras / TensorFlow version (run with: python model_keras.py)",
        "import tensorflow as tf",
        "from tensorflow import keras",
        "from tensorflow.keras import layers",
        "",
        "model = keras.Sequential([",
        f"    layers.Input(shape={shape}),",
    ]
    flattened = False
    for kind, p, cin, cout, _s in steps:
        if kind == "conv2d":
            pad = "same" if int(p.get("padding", 1)) >= 1 else "valid"
            groups = int(p.get("groups", 1))
            grp = f", groups={groups}" if groups > 1 else ""
            # No baked-in activation: CNNbuddy activations are explicit nodes, so the
            # exported net must apply only the ones you placed — same semantics as PyTorch.
            lines.append(f"    layers.Conv2D({int(p.get('filters', 32))}, {int(p.get('kernel', 3))}, strides={int(p.get('stride', 1))}, padding='{pad}'{grp}),")
        elif kind == "activation":
            act = str(p.get("kind", "relu")).lower()
            keras_plain = {"relu", "sigmoid", "tanh", "softmax", "selu", "gelu", "swish"}
            if act == "leaky_relu":
                lines.append("    layers.LeakyReLU(negative_slope=0.1),")
            elif act == "elu":
                lines.append("    layers.ELU(),")
            elif act == "prelu":
                lines.append("    layers.PReLU(),")
            elif act == "silu":
                lines.append("    layers.Activation('swish'),")
            elif act == "mish":
                lines.append("    layers.Activation('mish'),  # TF >= 2.13; else swap for a Lambda(tf.nn.mish)")
            elif act == "hardtanh":
                lines.append("    layers.Activation('hard_tanh'),")
            elif act in keras_plain:
                lines.append(f"    layers.Activation('{act}'),")
            else:
                raise KerasUnsupportedError(
                    f"Activation '{act}' isn't known to the Keras exporter. "
                    "Supported: relu, leaky_relu, elu, selu, gelu, silu/swish, mish, sigmoid, tanh, softmax, hardtanh, prelu."
                )
        elif kind == "maxpool":
            lines.append(f"    layers.MaxPooling2D(pool_size={int(p.get('size', 2))}, strides={int(p.get('stride', 2))}),")
        elif kind == "avgpool":
            lines.append(f"    layers.AveragePooling2D(pool_size={int(p.get('size', 2))}, strides={int(p.get('stride', 2))}),")
        elif kind == "gap":
            lines.append("    layers.GlobalAveragePooling2D(),  # each feature map becomes one number; the result is already flat")
            flattened = True
        elif kind == "batchnorm":
            lines.append("    layers.BatchNormalization(),")
        elif kind == "dropout":
            lines.append(f"    layers.Dropout({float(p.get('rate', 0.3))}),")
        elif kind == "dropout2d":
            lines.append(f"    layers.SpatialDropout2D({float(p.get('rate', 0.25))}),")
        elif kind == "flatten":
            lines.append("    layers.Flatten(),")
            flattened = True
        elif kind == "dense":
            if not flattened:
                lines.append("    layers.Flatten(),  # match training: auto-flatten before dense")
                flattened = True
            units = int(p.get('units', 128))
            # No baked-in activation: the canvas applies gates explicitly, and training
            # feeds raw logits to CrossEntropyLoss — so exported Dense stays linear too.
            lines.append(f"    layers.Dense({units}),")
    tail = _tail_linear(steps, num_classes)
    if tail != num_classes:  # match training: classifier appended when last dense doesn't match
        lines.append(f"    layers.Dense({num_classes}),")
    lines += [
        "])",
        'model.compile(optimizer="adam", loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True), metrics=["accuracy"])',
        "model.summary()",
    ]
    return "\n".join(lines)

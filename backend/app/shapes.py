import os
import json
"""Simulate tensor shapes through the CNNbuddy layer stack.
Used by /api/architecture, the canvas inspector and the code exports."""


def simulate_shapes(layers, in_channels=1, input_size=28):
    """Return list of dicts with in/out spatial shape + channels per layer."""
    spatial = input_size
    channels = in_channels
    flat = None
    out = []
    for layer in layers:
        t = layer.get("type")
        p = layer.get("params", {})
        rec = {"index": len(out), "type": t, "label": layer.get("label", t)}
        if t == "conv2d":
            filters = int(p.get("filters", 32))
            k, s, pad = int(p.get("kernel", 3)), int(p.get("stride", 1)), int(p.get("padding", 1))
            rec.update(inShape=f"{spatial}×{spatial}×{channels}", outShape=f"{(spatial + 2 * pad - k) // s + 1}×{(spatial + 2 * pad - k) // s + 1}×{filters}")
            channels = filters
            spatial = (spatial + 2 * pad - k) // s + 1
        elif t == "activation":
            shape = str(flat) if flat is not None else f"{spatial}×{spatial}×{channels}"
            rec.update(inShape=shape, outShape=shape)
        elif t == "maxpool":
            size, stride = int(p.get("size", 2)), int(p.get("stride", 2))
            ns = (spatial - size) // stride + 1
            rec.update(inShape=f"{spatial}×{spatial}×{channels}", outShape=f"{ns}×{ns}×{channels}")
            spatial = ns
        elif t == "avgpool":
            size, stride = int(p.get("size", 2)), int(p.get("stride", 2))
            ns = (spatial - size) // stride + 1
            rec.update(inShape=f"{spatial}×{spatial}×{channels}", outShape=f"{ns}×{ns}×{channels}")
            spatial = ns
        elif t == "gap":
            if flat is not None:
                rec.update(inShape=str(flat), outShape=str(flat))   # nothing left to pool
            else:
                # Global Average Pooling: every feature map becomes one number, so the
                # grid collapses to 1×1 and a Dense after it needs only `channels` inputs.
                rec.update(inShape=f"{spatial}×{spatial}×{channels}", outShape=f"1×1×{channels}")
                spatial = 1
        elif t == "seblock":
            shape = str(flat) if flat is not None else f"{spatial}×{spatial}×{channels}"
            rec.update(inShape=shape, outShape=shape)
        elif t == "resblock":
            f = int(p.get("filters", 32))
            stride = int(p.get("stride", 1))
            ns = (spatial - 1) // stride + 1
            rec.update(inShape=f"{spatial}×{spatial}×{channels}", outShape=f"{ns}×{ns}×{f}")
            spatial = ns
            channels = f
        elif t == "dropout2d":
            rec.update(inShape=(f"{spatial}×{spatial}×{channels}" if flat is None else str(flat)),
                       outShape=(f"{spatial}×{spatial}×{channels}" if flat is None else str(flat)))
        elif t in ("start", "end", "note"):
            rec.update(inShape="·", outShape="·")
        elif t == "batchnorm":
            shape = str(flat) if flat is not None else f"{spatial}×{spatial}×{channels}"
            rec.update(inShape=shape, outShape=shape)
        elif t == "dropout":
            rec.update(inShape=(f"{spatial}×{spatial}×{channels}" if flat is None else str(flat)),
                       outShape=(f"{spatial}×{spatial}×{channels}" if flat is None else str(flat)))
        elif t == "flatten":
            flat = channels * spatial * spatial
            rec.update(inShape=f"{spatial}×{spatial}×{channels}", outShape=str(flat))
        elif t == "dense":
            units = int(p.get("units", 128))
            if flat is None:
                flat = channels * spatial * spatial
            rec.update(inShape=str(flat), outShape=str(units))
            flat = units
        out.append(rec)
    return out


def final_linear_size(layers, in_channels=1, input_size=28):
    spatial = input_size
    channels = in_channels
    flat = None
    for layer in layers:
        t = layer.get("type")
        p = layer.get("params", {})
        if t == "conv2d":
            k, s, pad = int(p.get("kernel", 3)), int(p.get("stride", 1)), int(p.get("padding", 1))
            channels = int(p.get("filters", 32))
            spatial = (spatial + 2 * pad - k) // s + 1
        elif t in ("maxpool", "avgpool"):
            size, stride = int(p.get("size", 2)), int(p.get("stride", 2))
            spatial = (spatial - size) // stride + 1
        elif t == "gap":
            spatial = 1
        elif t == "resblock":
            stride = int(p.get("stride", 1))
            spatial = (spatial - 1) // stride + 1
            channels = int(p.get("filters", 32))
        elif t == "flatten":
            flat = channels * spatial * spatial
        elif t == "dense":
            if flat is None:
                flat = channels * spatial * spatial
            flat = int(p.get("units", 128))
    if flat is None:
        flat = channels * spatial * spatial
    return flat


# Single source of truth for built-in datasets — shared/dataset_meta.json,
# consumed by the frontend too (frontend/src/lib/simulate.ts). Do not edit here.
from .paths import shared_path

_META_PATH = shared_path("dataset_meta.json")
with open(_META_PATH, encoding="utf-8") as _f:
    DATASET_META = {k: {**v, "shape": tuple(v["shape"])} for k, v in json.load(_f).items()}


def dataset_meta(name: str):
    if name and name.startswith("csv:"):
        from .datasets import custom_num_classes
        return {"in_channels": 1, "input_size": 0, "num_classes": custom_num_classes(name), "shape": (1, 1, 1)}
    if name and name.startswith("custom:"):
        from .datasets import custom_num_classes
        return {"in_channels": 3, "input_size": 64, "num_classes": custom_num_classes(name), "shape": (64, 64, 3)}
    return DATASET_META.get((name or "mnist").lower(), DATASET_META["mnist"])

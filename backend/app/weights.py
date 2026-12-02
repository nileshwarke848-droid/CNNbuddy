"""Build/inspect the CNN behind the canvas — weight stats + 12x12 filter thumbnails."""
import os
import numpy as np
import torch

from .model import build_model, ResidualBlock, SEBlock, Bottleneck, InvertedResidual, SpatialAttention
from .shapes import dataset_meta

from .paths import data_path

MODEL_PATH = data_path("model.pt")


def _thumbnail(mat: np.ndarray, thumb: int = 12):
    a = np.asarray(mat, dtype=np.float32)
    if a.size == 0:
        return [[0.0] * thumb for _ in range(thumb)]
    lo, hi = float(a.min()), float(a.max())
    span = (hi - lo) or 1.0
    ys = np.linspace(0, a.shape[0] - 1, thumb).astype(int)
    xs = np.linspace(0, a.shape[1] - 1, thumb).astype(int)
    small = a[np.ix_(ys, xs)]
    return ((small - lo) / span).round(3).tolist()


def _hist(flat: np.ndarray, bins: int = 24):
    if flat.size == 0:
        return {"lo": 0.0, "hi": 0.0, "bins": [0] * bins}
    lo, hi = float(flat.min()), float(flat.max())
    if hi <= lo:
        hi = lo + 1e-6
    h, _ = np.histogram(flat, bins=bins, range=(lo, hi))
    return {"lo": round(lo, 4), "hi": round(hi, 4), "bins": [int(x) for x in h.tolist()]}


def inspect_model(layers, dataset: str = "mnist") -> dict:
    if dataset.startswith("csv:"):
        return {"trained": False, "params": 0, "dataset": dataset, "layers": [],
                "note": "Spreadsheet models have no picture filters to draw. Use a picture dataset to inspect filters; the Train panel shows what a spreadsheet model learned from."}
    meta = dataset_meta(dataset)
    model = build_model(layers, num_classes=meta["num_classes"],
                        in_channels=meta["in_channels"], input_size=meta["input_size"])

    trained = False
    if os.path.isfile(MODEL_PATH):
        try:
            sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
            model.load_state_dict(sd)
            trained = True
        except Exception:
            trained = False  # architecture changed since last training

    # Walk TOP-LEVEL modules in order; attach each to the index of the matching layer type.
    # (children() not modules() — a ResidualBlock shows up once, not as its 4 inner layers.)
    layer_indices = {t: [] for t in ("conv2d", "dense", "batchnorm", "resblock", "seblock",
                                     "convtranspose", "groupnorm", "bottleneck", "invertedresidual",
                                     "spatialattention")}
    for i, layer in enumerate(layers):
        t = layer.get("type")
        if t in layer_indices:
            layer_indices[t].append(i)

    def layer_pos(t):
        seen = per_type_seen[t]
        lst = layer_indices[t]
        return lst[seen] if seen < len(lst) else -1  # -1 = auto-appended classifier

    per_type_seen = {"conv2d": 0, "dense": 0, "batchnorm": 0, "resblock": 0, "seblock": 0,
                     "convtranspose": 0, "groupnorm": 0, "bottleneck": 0, "invertedresidual": 0,
                     "spatialattention": 0}

    out = []
    with torch.no_grad():
        for module in model.children():
            if getattr(module, "weight", None) is not None and module.weight.numel() == 0:
                continue  # skip degenerate tensors (e.g. zero-width Linear)
            if isinstance(module, ResidualBlock):
                pos = layer_pos("resblock")
                per_type_seen["resblock"] += 1
                params = sum(p.numel() for p in module.parameters())
                out.append({
                    "type": "resblock",
                    "layerIndex": pos,
                    "shape": [module.conv2.out_channels, module.conv1.in_channels],
                    "params": int(params),
                    "note": "Residual (skip-connection) block — trained as one unit. Its two convs share the skip path.",
                })
                continue
            if isinstance(module, (Bottleneck, InvertedResidual)):
                kind = "bottleneck" if isinstance(module, Bottleneck) else "invertedresidual"
                pos = layer_pos(kind)
                per_type_seen[kind] += 1
                params = sum(p.numel() for p in module.parameters())
                out.append({
                    "type": kind,
                    "layerIndex": pos,
                    "shape": [module.out_channels, module.conv1.in_channels],
                    "params": int(params),
                    "note": ("ResNet bottleneck — squeeze, work, expand, plus a skip. Trained as one unit."
                             if kind == "bottleneck" else
                             "MobileNetV2 block — widen, depthwise, project back down. Trained as one unit."),
                })
                continue
            if isinstance(module, SpatialAttention):
                pos = layer_pos("spatialattention")
                per_type_seen["spatialattention"] += 1
                w = module.conv.weight.detach().cpu().numpy()
                out.append({
                    "type": "spatialattention",
                    "layerIndex": pos,
                    "shape": list(w.shape),
                    "params": int(sum(p.numel() for p in module.parameters())),
                    "wMean": round(float(w.mean()), 5),
                    "wStd": round(float(w.std()), 5),
                    "note": "Where-to-look gate — one 0-1 mask per picture, learned from the channel average and maximum.",
                })
                continue
            if isinstance(module, torch.nn.ConvTranspose2d):
                w = module.weight.detach().cpu().numpy()
                out.append({
                    "type": "convtranspose",
                    "layerIndex": layer_pos("convtranspose"),
                    "shape": list(w.shape),
                    "wMean": round(float(w.mean()), 5),
                    "wStd": round(float(w.std()), 5),
                    "filterCount": int(module.out_channels),
                    "note": "Learned upsampling — each input pixel grows into a small patch.",
                })
                per_type_seen["convtranspose"] += 1
                continue
            if isinstance(module, torch.nn.GroupNorm):
                w = module.weight.detach().cpu().numpy()
                out.append({
                    "type": "groupnorm",
                    "layerIndex": layer_pos("groupnorm"),
                    "shape": list(w.shape),
                    "wMean": round(float(w.mean()), 5),
                    "wStd": round(float(w.std()), 5),
                    "note": f"Normalizes {module.num_groups} group(s) of channels separately — steadier than BatchNorm for tiny batches.",
                })
                per_type_seen["groupnorm"] += 1
                continue
            if isinstance(module, SEBlock):
                pos = layer_pos("seblock")
                per_type_seen["seblock"] += 1
                params = sum(p.numel() for p in module.parameters())
                out.append({
                    "type": "seblock",
                    "layerIndex": pos,
                    "shape": [module.channels, max(2, module.channels // module.reduction)],
                    "params": int(params),
                    "note": "Squeeze-and-Excitation gate — a tiny network that scores each feature map 0-1 and turns it up or down. There are no picture filters to draw here.",
                })
                continue
            if isinstance(module, torch.nn.Conv2d):
                w = module.weight.detach().cpu().numpy()
                entry = {
                    "type": "conv2d",
                    "layerIndex": layer_pos("conv2d"),
                    "shape": list(w.shape),
                    "wMean": round(float(w.mean()), 5),
                    "wStd": round(float(w.std()), 5),
                    "filterCount": int(w.shape[0]),
                    "filters": [_thumbnail(w[f][0]) for f in range(min(8, w.shape[0]))],
                }
                out.append(entry)
                per_type_seen["conv2d"] += 1
            elif isinstance(module, torch.nn.Linear):
                w = module.weight.detach().cpu().numpy()
                entry = {
                    "type": "dense",
                    "layerIndex": layer_pos("dense"),
                    "shape": list(w.shape),
                    "wMean": round(float(w.mean()), 5),
                    "wStd": round(float(w.std()), 5),
                    "wMin": round(float(w.min()), 5),
                    "wMax": round(float(w.max()), 5),
                    "hist": _hist(w.reshape(-1)),
                }
                out.append(entry)
                per_type_seen["dense"] += 1
            elif isinstance(module, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
                w = module.weight.detach().cpu().numpy()
                entry = {
                    "type": "batchnorm",
                    "layerIndex": layer_pos("batchnorm"),
                    "shape": list(w.shape),
                    "wMean": round(float(w.mean()), 5),
                    "wStd": round(float(w.std()), 5),
                }
                out.append(entry)
                per_type_seen["batchnorm"] += 1

    # layers not represented as modules (e.g. activation) keep no weights
    params = sum(p.numel() for p in model.parameters())
    out.sort(key=lambda e: e["layerIndex"])
    return {
        "trained": bool(trained),
        "params": int(params),
        "dataset": dataset,
        "layers": out,
    }

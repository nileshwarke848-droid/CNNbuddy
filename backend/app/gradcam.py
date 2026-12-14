"""Grad-CAM — highlight which pixels drove the CNN's decision.

Honest scope: works on image datasets only, needs trained weights on this PC,
and (for sample images) a custom dataset whose files exist locally. Uploading
your own image always works as long as weights match the canvas architecture.
"""
from __future__ import annotations

import base64
import io
import json
import os

import numpy as np
import torch
from PIL import Image

from .model import build_model
from .shapes import dataset_meta
from .datasets import scan_user_folder, _custom_dir, CUSTOM_ROOT
from . import image_formats

from .paths import data_path

MODEL_PATH = data_path("model.pt")

CIFAR10 = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]
FASHION = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


def class_names(dataset: str, num_classes: int):
    if dataset.startswith("custom:"):
        name = dataset.split(":", 1)[1]
        scanned = scan_user_folder(_custom_dir(name))
        if scanned["classes"]:
            return scanned["classes"]
    if dataset == "mnist":
        return [str(i) for i in range(10)]
    if dataset == "fashion":
        return FASHION
    if dataset == "cifar10":
        return CIFAR10
    return [f"class {i}" for i in range(num_classes)]


def _normalize(dataset: str):
    if dataset == "mnist":
        return (0.1307, 0.3081)
    if dataset == "fashion":
        return (0.2860, 0.3530)
    if dataset == "cifar10":
        return ((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    return ((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))  # custom RGB folders


def _sample_for(dataset: str):
    if not dataset.startswith("custom:"):
        return None
    root = _custom_dir(dataset.split(":", 1)[1])
    scanned = scan_user_folder(root)
    for cls in scanned["classes"]:
        cdir = os.path.join(root, cls)
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                return os.path.join(cdir, fn), cls
    return None


def _b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


def _heat_lut():
    # cream → warm sand → terracotta clay (matches the app's palette)
    stops = [(250, 246, 238), (232, 180, 128), (196, 99, 46)]
    lut = np.zeros((256, 3), dtype=np.float32)
    for v in range(256):
        t = v / 255 * (len(stops) - 1)
        i = min(int(t), len(stops) - 2)
        f = t - i
        a, b = stops[i], stops[i + 1]
        lut[v] = [a[c] + (b[c] - a[c]) * f for c in range(3)]
    return lut


_LUT = _heat_lut()


def gradcam(layers: list, dataset: str, file_bytes: bytes | None = None) -> dict:
    meta = dataset_meta(dataset)
    if dataset.startswith("csv:"):
        return {"error": "CSV datasets train a compact MLP — there are no feature maps to look at. Try an image dataset."}

    model = build_model(layers, num_classes=meta["num_classes"],
                        in_channels=meta["in_channels"], input_size=meta["input_size"])
    trained = False
    if os.path.isfile(MODEL_PATH):
        try:
            sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
            trained = True
        except Exception:
            return {"error": "Saved weights don't match this exact architecture — press Train again (or undo your last architecture change), then try Grad-CAM."}
    if not trained:
        return {"error": "No trained weights on this PC yet — press Train first, then Grad-CAM will show what the CNN learned to look at."}

    used_sample = False
    if file_bytes:
        try:
            img = image_formats.open_image(
                io.BytesIO(file_bytes), max_pixels=image_formats.MAX_SAFE_IMAGE_PIXELS
            )
        except image_formats.ImagePixelLimitError:
            return {"error": "That image exceeds Grad-CAM’s 40-megapixel limit. Resize it and try again."}
        except Exception:
            return {"error": "That file isn't a readable image. Use " + image_formats.format_note()}
    else:
        sample = _sample_for(dataset)
        if not sample:
            return {"error": "Grad-CAM needs an image to look at. Built-ins can't be sampled here (they download on first train) — upload any image instead, or use a custom image dataset."}
        try:
            img = image_formats.open_image(
                sample[0], max_pixels=image_formats.MAX_SAFE_IMAGE_PIXELS
            )
        except image_formats.ImagePixelLimitError:
            return {"error": "That dataset image exceeds Grad-CAM’s 40-megapixel limit. Resize it and try again."}
        except Exception:
            return {"error": "CNNbuddy could not safely read the sample image for Grad-CAM."}
        used_sample = True

    img = img.convert("RGB" if meta["in_channels"] == 3 else "L")
    size = meta["input_size"]
    base = img.resize((size, size))

    arr = np.asarray(base, dtype=np.float32) / 255.0
    mean, std = _normalize(dataset)
    if arr.ndim == 2:
        x = (arr - mean) / std
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    else:
        x = (arr - np.array(mean, dtype=np.float32)) / np.array(std, dtype=np.float32)
        x = torch.tensor(x.transpose(2, 0, 1), dtype=torch.float32).unsqueeze(0)

    # The last convolution is what Grad-CAM reads. Two blocks own a small Conv2d
    # that is a *gate*, not a feature map (Spatial Attention turns 2 maps into one
    # 0-1 mask), so those are skipped: explaining the mask would explain nothing.
    from .model import SpatialAttention
    gate_convs = {id(m.conv) for m in model.modules() if isinstance(m, SpatialAttention)}
    last_conv = None
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d) and id(m) not in gate_convs:
            last_conv = m
    if last_conv is None:
        return {"error": "This architecture has no convolution in it — Grad-CAM needs filters that look at a grid of pixels. "
                         "Conv2D, Residual, Bottleneck, Inverted Residual and Upsample Conv all count; Dense-only models do not."}

    store = {}
    h_fwd = last_conv.register_forward_hook(lambda m, i, o: store.__setitem__("act", o))
    h_bwd = last_conv.register_full_backward_hook(lambda m, gi, go: store.__setitem__("grad", go[0]))

    model.eval()
    model.zero_grad()
    out = model(x)
    pred = int(out.argmax(dim=1).item())
    out[0, pred].backward()
    h_fwd.remove()
    h_bwd.remove()

    act = store["act"][0]          # C×H×W
    grad = store["grad"][0]        # C×H×W
    weights = grad.mean(dim=(1, 2), keepdim=True)
    cam = torch.relu((weights * act).sum(dim=0))
    cam = cam - cam.min()
    cam = cam / (cam.max() + 1e-8)
    cam_np = cam.detach().cpu().numpy()

    cam_img = Image.fromarray((cam_np * 255).astype(np.uint8)).resize(base.size, Image.BILINEAR)
    heat = _LUT[np.asarray(cam_img)].astype(np.uint8)
    heat_rgb = Image.fromarray(heat, "RGB")
    overlay = Image.blend(base.convert("RGB"), heat_rgb, 0.45)

    probs = torch.softmax(out, dim=1)[0]
    conf = float(probs[pred].item())
    names = class_names(dataset, meta["num_classes"])
    pred_name = names[pred] if pred < len(names) else f"class {pred}"

    return {
        "trained": True,
        "usedSample": used_sample,
        "overlay": _b64(overlay),
        "heatmap": _b64(cam_img),
        "prediction": {"index": pred, "name": pred_name, "confidence": round(conf, 4)},
        "note": "Warm areas = what fired the " + pred_name + " decision. Grad-CAM shows attention, not causation — treat it as a hint, not a proof.",
    }

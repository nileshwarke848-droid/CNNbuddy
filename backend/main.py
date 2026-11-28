"""CNNbuddy backend — FastAPI + PyTorch. Runs 100% locally."""
import io
import json
import os
import shutil
import zipfile
from typing import List, Dict, Any

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from pydantic import BaseModel

from app.train import train_stream
from app.export import export_pytorch_code, export_keras_code
from app.datasets import list_custom, list_csv, safe_slug, safe_join, normalize_custom_root, scan_user_folder, CUSTOM_ROOT, CSV_ROOT, IMG_EXTS
from app.shapes import simulate_shapes, dataset_meta
from app.weights import inspect_model, MODEL_PATH
from app.content import GUIDE, FAQ, ABOUT
from app.rl.runner import RUNNER, LATEST as RL_LATEST
from app.rl.desktop_bridge import probe as desktop_probe

app = FastAPI(title="CNNbuddy Backend", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class TrainRequest(BaseModel):
    layers: List[Dict[str, Any]]
    settings: Dict[str, Any]


class ExportRequest(BaseModel):
    layers: List[Dict[str, Any]]
    kind: str = "pytorch"
    dataset: str = "mnist"


class LayersRequest(BaseModel):
    layers: List[Dict[str, Any]]
    dataset: str = "mnist"


class GameStartRequest(BaseModel):
    episodes: int = 50
    learningRate: float = 1e-3


@app.get("/api/health")
def health():
    return {"status": "ok", "app": "CNNbuddy", "version": ABOUT["version"]}


@app.get("/api/about")
def about():
    return ABOUT


@app.get("/api/guide")
def guide():
    return GUIDE


@app.get("/api/faq")
def faq():
    return {"items": FAQ}


@app.get("/api/datasets")
def list_datasets():
    return {
        "builtin": [
            {"id": "mnist", "name": "MNIST", "kind": "builtin", "desc": "Handwritten digits 0-9 (70k images)"},
            {"id": "fashion", "name": "Fashion-MNIST", "kind": "builtin", "desc": "Clothes — shirts, shoes, bags (70k)"},
            {"id": "cifar10", "name": "CIFAR-10", "kind": "builtin", "desc": "Animals & vehicles, color (60k)"},
        ],
        "custom": list_custom(),
        "csv": list_csv(),
    }


@app.post("/api/datasets/upload-zip")
async def upload_zip(file: UploadFile = File(...), name: str = Form(...)):
    try:
        slug = safe_slug(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    dest = os.path.join(CUSTOM_ROOT, slug)
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    total_bytes = 0
    MAX_BYTES = 512 * 1024 * 1024  # 512 MB
    try:
        raw = await file.read()
        total_bytes = len(raw)
        if total_bytes > MAX_BYTES:
            raise HTTPException(413, "ZIP is larger than 512 MB — please trim it first.")
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                if not info.filename.lower().endswith(IMG_EXTS):
                    continue
                target = safe_join(dest, info.filename)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(info) as src, open(target, "wb") as out:
                    shutil.copyfileobj(src, out)
        normalize_custom_root(dest)
        if scan_user_folder(dest)["total"] == 0:
            shutil.rmtree(dest, ignore_errors=True)
            raise HTTPException(400, "No usable images found. CNNbuddy needs one subfolder per class inside the ZIP (e.g. cats/1.jpg, dogs/2.jpg).")
    except zipfile.BadZipFile:
        raise HTTPException(400, "That file is not a valid ZIP archive.")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return next((d for d in list_custom() if d["name"] == slug), {"id": f"custom:{slug}", "name": slug})


@app.post("/api/datasets/upload-images")
async def upload_images(files: List[UploadFile] = File(...), paths: str = Form("[]"), name: str = Form(...)):
    try:
        slug = safe_slug(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    dest = os.path.join(CUSTOM_ROOT, slug)
    shutil.rmtree(dest, ignore_errors=True)
    os.makedirs(dest, exist_ok=True)
    try:
        rel_paths = json.loads(paths)
    except json.JSONDecodeError:
        rel_paths = []
    saved = 0
    for i, f in enumerate(files):
        rel = rel_paths[i] if i < len(rel_paths) else f.filename
        if not (rel or "").lower().endswith(IMG_EXTS):
            continue
        try:
            target = safe_join(dest, rel)
        except ValueError:
            continue
        os.makedirs(os.path.dirname(target), exist_ok=True)
        with open(target, "wb") as out:
            shutil.copyfileobj(f.file, out)
        saved += 1
    normalize_custom_root(dest)
    if saved == 0:
        shutil.rmtree(dest, ignore_errors=True)
        raise HTTPException(400, "No image files found. Expected .jpg/.png/.webp images in class subfolders.")
    if scan_user_folder(dest)["total"] == 0:
        shutil.rmtree(dest, ignore_errors=True)
        raise HTTPException(400, "No usable images found. CNNbuddy needs one subfolder per class (e.g. cats/1.jpg, dogs/2.jpg).")
    return next((d for d in list_custom() if d["name"] == slug), {"id": f"custom:{slug}", "name": slug, "total": saved})


@app.post("/api/datasets/upload-csv")
async def upload_csv(file: UploadFile = File(...), name: str = Form(...)):
    try:
        slug = safe_slug(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    os.makedirs(CSV_ROOT, exist_ok=True)
    raw = await file.read()
    text = raw.decode("utf-8", errors="ignore")
    lines = [l for l in text.splitlines() if l.strip()]
    if len(lines) < 3:
        raise HTTPException(400, "CSV needs a header row and at least 2 data rows.")
    dest = os.path.join(CSV_ROOT, f"{slug}.csv")
    with open(dest, "w", encoding="utf-8") as out:
        out.write(text)
    return next((d for d in list_csv() if d["name"] == slug), {"id": f"csv:{slug}", "name": slug})


@app.delete("/api/datasets/{kind}/{name}")
def delete_dataset(kind: str, name: str):
    try:
        slug = safe_slug(name)
    except ValueError:
        raise HTTPException(400, "Invalid dataset name.")
    if kind == "custom":
        shutil.rmtree(os.path.join(CUSTOM_ROOT, slug), ignore_errors=True)
    elif kind == "csv":
        try:
            os.remove(os.path.join(CSV_ROOT, f"{slug}.csv"))
        except FileNotFoundError:
            pass
    else:
        raise HTTPException(400, "kind must be 'custom' or 'csv'")
    return {"ok": True}


@app.post("/api/train")
def train(req: TrainRequest):
    return StreamingResponse(
        train_stream(req.layers, req.settings),
        media_type="application/x-ndjson"
    )


@app.post("/api/export")
def export(req: ExportRequest):
    if req.kind == "keras":
        return {"filename": "model_keras.py", "code": export_keras_code(req.layers, req.dataset)}
    return {"filename": "model_pytorch.py", "code": export_pytorch_code(req.layers, req.dataset)}


@app.post("/api/architecture")
def architecture(req: LayersRequest):
    meta = dataset_meta(req.dataset)
    return {
        "dataset": req.dataset,
        "meta": meta,
        "layers": simulate_shapes(req.layers, meta["in_channels"], meta["input_size"]),
    }


@app.post("/api/weights")
def weights(req: LayersRequest):
    return inspect_model(req.layers, req.dataset)


@app.get("/api/model.pt")
def download_model():
    if not os.path.isfile(MODEL_PATH):
        raise HTTPException(404, "No trained model yet — train first, then download.")
    return FileResponse(MODEL_PATH, filename="cnnbuddy_model.pt")


# ===== Game Lab (reinforcement learning) =====

@app.get("/api/game/envs")
def game_envs():
    return {
        "envs": [
            {
                "id": "catch",
                "name": "Star Catcher",
                "kind": "builtin",
                "input": "32×32 grayscale pixels",
                "actions": ["← left", "· stay", "→ right"],
                "desc": "A star falls; your CNN slides the paddle to catch it. Learns from pixels alone via deep Q-learning.",
            }
        ],
        "desktop": {
            "name": "Desktop app / game (experimental)",
            "desc": "Give the CNN eyes & hands on a real desktop window. Off by default — requires CNNbuddy_ALLOW_DESKTOP=1, mss + pyautogui, and a display.",
            "status": desktop_probe(),
        },
    }


@app.post("/api/game/start")
def game_start(req: GameStartRequest):
    episodes = max(1, min(int(req.episodes), 5000))
    lr = max(1e-5, min(float(req.learningRate), 1e-1))
    return RUNNER.start(episodes=episodes, lr=lr)


@app.post("/api/game/stop")
def game_stop():
    return RUNNER.stop()


@app.get("/api/game/status")
def game_status():
    return RUNNER.get_status()


@app.get("/api/game/model.pt")
def game_download_model():
    if not os.path.isfile(RL_LATEST):
        raise HTTPException(404, "No saved policy yet — start training first.")
    return FileResponse(RL_LATEST, filename="cnnbuddy_policy.pt")


@app.get("/api/game/export/{fmt}")
def game_export(fmt: str):
    """Export the trained policy as ready-to-run code."""
    if fmt == "keras":
        code = _policy_keras()
        return {"filename": "policy_keras.py", "code": code}
    if fmt == "pytorch":
        code = _policy_pytorch()
        return {"filename": "policy_pytorch.py", "code": code}
    raise HTTPException(400, "fmt must be 'keras' or 'pytorch'")


def _policy_pytorch() -> str:
    return """# Generated by CNNbuddy — trained Star Catcher policy (PyTorch)
import torch
import torch.nn as nn

class DQN(nn.Module):
    def __init__(self, in_channels: int = 1, num_actions: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 8, 3, stride=2), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2), nn.ReLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(16 * 7 * 7, 64), nn.ReLU(),
            nn.Linear(64, num_actions),
        )

    def forward(self, x):
        return self.head(self.conv(x).reshape(x.size(0), -1))

if __name__ == "__main__":
    model = DQN()
    model.load_state_dict(torch.load("cnnbuddy_policy.pt", weights_only=True))
    model.eval()
    frame = torch.zeros(1, 1, 32, 32)   # TODO: your game's 32x32 grayscale frame
    print("Q-values for [left, stay, right]:", model(frame).detach().numpy())
"""


def _policy_keras() -> str:
    return """# Generated by CNNbuddy — trained Star Catcher policy (Keras / TensorFlow)
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(32, 32, 1)),
    layers.Conv2D(8, 3, strides=2, activation="relu"),
    layers.Conv2D(16, 3, strides=2, activation="relu"),
    layers.Flatten(),
    layers.Dense(64, activation="relu"),
    layers.Dense(3, activation="linear"),  # Q-values: [left, stay, right]
])
model.summary()

# NOTE: weights are stored in PyTorch format (cnnbuddy_policy.pt).
# Load them with PyTorch and copy across, or retrain with TF — the architecture matches 1:1.
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

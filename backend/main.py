"""CNNbuddy backend — FastAPI + PyTorch. Runs 100% locally."""
import io
import json
import os
import shutil
import zipfile
from typing import List

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import Dict, Any

from app.train import train_stream
from app.export import export_pytorch_code, export_keras_code
from app.datasets import list_custom, list_csv, safe_slug, safe_join, normalize_custom_root, CUSTOM_ROOT, CSV_ROOT, IMG_EXTS
from app.content import GUIDE, FAQ, ABOUT

app = FastAPI(title="CNNbuddy Backend", version="1.0.0")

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
    slug = safe_slug(name)
    dest = os.path.join(CUSTOM_ROOT, slug)
    shutil.rmtree(dest, ignore_errors=True)  # re-upload replaces previous contents
    os.makedirs(dest, exist_ok=True)
    try:
        raw = await file.read()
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
    except zipfile.BadZipFile:
        raise HTTPException(400, "That file is not a valid ZIP archive.")
    except ValueError as e:
        raise HTTPException(400, str(e))
    return next((d for d in list_custom() if d["name"] == slug), {"id": f"custom:{slug}", "name": slug})


@app.post("/api/datasets/upload-images")
async def upload_images(files: List[UploadFile] = File(...), paths: str = Form("[]"), name: str = Form(...)):
    slug = safe_slug(name)
    dest = os.path.join(CUSTOM_ROOT, slug)
    shutil.rmtree(dest, ignore_errors=True)  # re-upload replaces previous contents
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
        raise HTTPException(400, "No image files found. Expected .jpg/.png/.webp images in class subfolders.")
    return next((d for d in list_custom() if d["name"] == slug), {"id": f"custom:{slug}", "name": slug, "total": saved})


@app.post("/api/datasets/upload-csv")
async def upload_csv(file: UploadFile = File(...), name: str = Form(...)):
    slug = safe_slug(name)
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
    slug = safe_slug(name)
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
        return {"filename": "model_keras.py", "code": export_keras_code(req.layers)}
    return {"filename": "model_pytorch.py", "code": export_pytorch_code(req.layers)}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)

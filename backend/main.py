"""Local-first CNNbuddy backend; provider chat and opt-in peer features may use the network."""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys
import tempfile
import zipfile
from threading import Lock
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, Header, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse, JSONResponse
from pydantic import BaseModel

from app.train import train_stream, _TRAIN_LOCK
from app.weights import inspect_model, MODEL_PATH
from app.gradcam import gradcam
from app.predict import STORE as PREDICT_STORE, MAX_PREVIEW_ROWS as PREDICT_PREVIEW_ROWS, MAX_UPLOAD_BYTES as PREDICT_MAX_UPLOAD_BYTES, MAX_IMAGES_PER_JOB as MAX_IMAGES_PER_PREDICT_JOB, MAX_STORED_JOBS as MAX_STORED_PREDICT_JOBS, MAX_TABLE_ROWS_PER_JOB as MAX_TABLE_ROWS_PER_PREDICT_JOB, MAX_TABLE_BYTES as MAX_TABLE_BYTES_PER_PREDICT_JOB, build_csv as build_prediction_csv, predict_stream, predict_table_stream
from app.datasets import dataset_health, list_custom, list_csv, safe_slug, safe_join, normalize_custom_root, scan_user_folder, CUSTOM_ROOT, CSV_ROOT, IMG_EXTS
from app import image_formats
from app.export import export_pytorch_code, export_keras_code, export_onnx_model, KerasUnsupportedError
from app.export_tables import export_table_code, TableExportError
from app.xlsx import convert_xlsx_to_csv, XlsxError
from app.content import GUIDE, FAQ, ABOUT
from app.shapes import simulate_shapes, dataset_meta
from app.model import build_model, build_table_model
from app.model_limits import estimate_model_parameters, memory_verdict, plan_table_model
from app import tables as table_specs
from app.rl.runner import RUNNER, LATEST as RL_LATEST
from app.rl.desktop_bridge import probe as desktop_probe
from app.lan_groups import (
    LOCAL_BROWSER_ORIGINS,
    MAX_REQUEST_BYTES,
    STORE as LAN_GROUPS,
    is_local_browser_request,
)
from app.lan_files import FILE_STORE as LAN_FILES, MAX_FILE_BYTES as LAN_GROUP_MAX_FILE_BYTES
from app.knowledge_pack import MAX_FILE_BYTES, STORE as KNOWLEDGE_PACK
from app.local_models import LocalModelCatalogError, list_local_ollama_models
from app.gguf_import import MAX_GGUF_REQUEST_BYTES
from app.provider_urls import validate_agent_provider_base_url
from app.request_limits import RequestBodySizeLimitMiddleware
from app.lan_training import TRAINING as LAN_TRAINING
from app.lan_model import MAX_BUNDLE_BYTES, inspect_bundle, install_bundle, parse_current_layers
from app.local_vault import LocalVault, VaultError
from app.paths import data_path

app = FastAPI(title="CNNbuddy Backend", version="1.10.0")
LOCAL_VAULT = LocalVault()
_GGUF_IMPORT_LOCK = Lock()

MAX_CSV_UPLOAD_BYTES = 64 * 1024 * 1024
MAX_CSV_REQUEST_BYTES = MAX_CSV_UPLOAD_BYTES + 1024 * 1024
MAX_LOCAL_IMAGE_UPLOAD_BYTES = 25 * 1024 * 1024
MAX_LOCAL_IMAGE_UPLOAD_PIXELS = image_formats.MAX_SAFE_IMAGE_PIXELS
MAX_LOCAL_IMAGE_REQUEST_BYTES = MAX_LOCAL_IMAGE_UPLOAD_BYTES + 1024 * 1024
LOCAL_UPLOAD_REQUEST_LIMITS = {
    ("POST", "/api/agent/gguf-import"): (
        MAX_GGUF_REQUEST_BYTES,
        "GGUF files are limited to 8 GiB for this bounded local import.",
    ),
    ("POST", "/api/datasets/upload-csv"): (
        MAX_CSV_REQUEST_BYTES,
        "Spreadsheet uploads are limited to 64 MiB per file.",
    ),
    ("POST", "/api/agent/cnn-predict"): (
        MAX_LOCAL_IMAGE_REQUEST_BYTES,
        "One local-prediction image is limited to 25 MiB.",
    ),
    ("POST", "/api/gradcam"): (
        MAX_LOCAL_IMAGE_REQUEST_BYTES,
        "Grad-CAM image uploads are limited to 25 MiB.",
    ),
}

app.add_middleware(
    CORSMiddleware,
    allow_origins=list(LOCAL_BROWSER_ORIGINS),
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["Content-Type", "X-CNNbuddy-Vault-Session"],
    allow_credentials=False,
)
app.add_middleware(
    RequestBodySizeLimitMiddleware,
    limits=LOCAL_UPLOAD_REQUEST_LIMITS,
)


def _is_authenticated_peer_route(method: str, path: str) -> bool:
    """Allow only the explicit encrypted peer endpoints through the LAN API gate."""
    if method != "POST":
        return False
    return bool(
        re.fullmatch(r"/api/lan-groups/[0-9a-fA-F-]{36}/(?:files/)?exchange", path)
        or re.fullmatch(r"/api/lan-training/(?:join|worker-consent|control|worker-status)/[0-9a-fA-F]{32}", path)
    )


def _backend_bind_host() -> str:
    """Keep the desktop API private unless a LAN feature or explicit host opts in."""
    configured = os.environ.get("CNNBUDDY_HOST", "").strip()
    if configured:
        return configured
    if (os.environ.get("CNNBUDDY_LAN_GROUPS") == "1"
            or os.environ.get("CNNBUDDY_LAN_TRAINING") == "1"):
        return "0.0.0.0"
    return "127.0.0.1"


@app.middleware("http")
async def protect_local_api_requests(request: Request, call_next):
    if request.url.path.startswith("/api/") and not _is_authenticated_peer_route(request.method, request.url.path):
        client_ip = request.client.host if request.client else ""
        origin = request.headers.get("origin")
        if not is_local_browser_request(client_ip, origin):
            return JSONResponse(
                {"detail": "This CNNbuddy action is available only from this computer."},
                status_code=403,
                headers={"Cache-Control": "no-store, private"},
            )
    return await call_next(request)


@app.middleware("http")
async def cap_local_upload_requests(request: Request, call_next):
    raw_length = request.headers.get("content-length")
    if raw_length and request.method in {"POST", "PUT", "PATCH"}:
        try:
            size = int(raw_length)
        except ValueError:
            return JSONResponse({"detail": "That request had an invalid size."}, status_code=400)
        if request.url.path.startswith("/api/lan-groups/") and size > MAX_REQUEST_BYTES:
            return JSONResponse({"detail": "That group sync is too large."}, status_code=413)
        if request.url.path.startswith("/api/lan-files/") and size > LAN_GROUP_MAX_FILE_BYTES + 1024 * 1024:
            return JSONResponse({"detail": "Group files are limited to 128 MB per file."}, status_code=413)
        if request.url.path == "/api/datasets/upload-csv" and size > MAX_CSV_REQUEST_BYTES:
            return JSONResponse({"detail": "Spreadsheet uploads are limited to 64 MiB per file."}, status_code=413)
        if request.url.path == "/api/gradcam" and size > MAX_LOCAL_IMAGE_REQUEST_BYTES:
            return JSONResponse({"detail": "Grad-CAM image uploads are limited to 25 MiB."}, status_code=413)
        if request.url.path == "/api/agent/knowledge/upload" and size > MAX_FILE_BYTES + 64 * 1024:
            return JSONResponse({"detail": "That upload is too large. Each file must be 8 MB or smaller."}, status_code=413)
        if request.url.path == "/api/agent/cnn-predict" and size > MAX_LOCAL_IMAGE_REQUEST_BYTES:
            return JSONResponse({"detail": "One local-prediction image is limited to 25 MiB."}, status_code=413)
        if request.url.path == "/api/agent/gguf-import" and size > MAX_GGUF_REQUEST_BYTES:
            return JSONResponse({"detail": "GGUF files are limited to 8 GiB for this bounded local import."}, status_code=413)
        if request.url.path == "/api/models/import-lan" and size > MAX_BUNDLE_BYTES + 1024 * 1024:
            return JSONResponse({"detail": "The model bundle is too large. The maximum upload is 64 MB."}, status_code=413)
        if request.url.path.startswith("/api/lan-training/") and size > 256 * 1024:
            return JSONResponse({"detail": "That training request is larger than expected."}, status_code=413)
        if request.url.path.startswith("/api/local-vault/") and size > 3 * 1024 * 1024:
            return JSONResponse({"detail": "Local project backup requests are limited to 3 MB."}, status_code=413)
        if request.url.path.startswith("/api/predict/jobs") and size > PREDICT_MAX_UPLOAD_BYTES + 1024 * 1024:
            return JSONResponse({"detail": "A batch prediction job is limited to 1 GB of pictures. Split the folder into smaller jobs."}, status_code=413)
        if request.url.path.startswith("/api/predict/tables") and size > MAX_TABLE_BYTES_PER_PREDICT_JOB + 1024 * 1024:
            return JSONResponse({"detail": "A spreadsheet is limited to 64 MB. Save only the columns you need and try again."}, status_code=413)
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store, private"
    return response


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


class LanCreateRequest(BaseModel):
    name: str


class LanJoinRequest(BaseModel):
    inviteCode: str


class LanMessageRequest(BaseModel):
    text: str


class LanSyncRequest(BaseModel):
    peerUrl: str


class LanRemoveMemberRequest(BaseModel):
    peerId: str


class LanExchangeRequest(BaseModel):
    envelope: Dict[str, Any]


class LanFileSyncRequest(BaseModel):
    peerUrl: str


class IdentityCreateRequest(BaseModel):
    username: str


class LanBlockRequest(BaseModel):
    peerId: str


class LanReportRequest(BaseModel):
    peerId: str
    reason: str = ""


class LanJobRequest(BaseModel):
    fileId: str
    taskCount: int


class LanClaimRequest(BaseModel):
    consent: bool = False
    maxTasks: int = 8


class LanExecuteRequest(BaseModel):
    tasks: List[Dict[str, Any]]


class LanArtifactRequest(BaseModel):
    parent: str
    rank: int
    alpha: float
    steps: int
    weightsHash: str
    metrics: Dict[str, float] = {}


class LanMergeRequest(BaseModel):
    round: int
    outputWeightsHash: str


class LanRunRequest(BaseModel):
    title: str
    spec: Dict[str, Any] = {}


class LanCheckpointRequest(BaseModel):
    round: int
    weightsHash: str
    metrics: Dict[str, float] = {}


class LanSpotCheckRequest(BaseModel):
    checkpointId: str
    measured: Dict[str, float] = {}


class LanCloseRequest(BaseModel):
    round: int


class LanDatasetFlagRequest(BaseModel):
    fileId: str
    reason: str


class LanDatasetResolveRequest(BaseModel):
    fileId: str
    action: str


class LanCapabilityRequest(BaseModel):
    gpu: bool = False
    compute: bool = False
    label: bool = False
    detail: str = ""


class LanRetentionRequest(BaseModel):
    seconds: int


class LanAutoSyncRequest(BaseModel):
    enabled: bool
    peerUrls: Optional[List[str]] = None
    intervalSeconds: int = 300


class LanTrainingCreateRequest(BaseModel):
    coordinatorUrl: str
    job: Dict[str, Any]
    worldSize: int = 2
    groupId: str = ""


class LanTrainingInviteRequest(BaseModel):
    inviteCode: str


class LanTrainingApproveRequest(BaseModel):
    peerId: str


class LanTrainingConsentRequest(BaseModel):
    allow: bool


class LanTrainingEnvelopeRequest(BaseModel):
    envelope: Dict[str, Any]


def _require_lan_training(request: Optional[Request] = None, local_ui: bool = False):
    if os.environ.get("CNNBUDDY_LAN_TRAINING") != "1":
        raise HTTPException(403, "LAN training is off. Set CNNBUDDY_LAN_TRAINING=1 and restart CNNbuddy on each computer to turn it on.")
    if local_ui:
        client_ip = request.client.host if request and request.client else ""
        origin = request.headers.get("origin") if request else None
        if not is_local_browser_request(client_ip, origin):
            raise HTTPException(403, "LAN training setup is only available in CNNbuddy on this computer.")


def _require_lan_groups(request: Optional[Request] = None, local_ui: bool = False):
    if os.environ.get("CNNBUDDY_LAN_GROUPS") != "1":
        raise HTTPException(403, "LAN groups are off. Set CNNBUDDY_LAN_GROUPS=1 and restart CNNbuddy on each computer to turn them on.")
    if local_ui:
        client_ip = request.client.host if request and request.client else ""
        origin = request.headers.get("origin") if request else None
        if not is_local_browser_request(client_ip, origin):
            raise HTTPException(403, "This screen only accepts requests from CNNbuddy running on this computer.")


@app.on_event("startup")
def start_lan_discovery():
    if os.environ.get("CNNBUDDY_LAN_GROUPS") == "1":
        LAN_GROUPS.start_discovery()
        LAN_GROUPS.start_retention_worker(interval_seconds=10.0)


@app.on_event("shutdown")
def stop_lan_discovery():
    LAN_GROUPS.stop_discovery()
    LAN_GROUPS.stop_retention_worker()
    LAN_TRAINING.shutdown()
    LOCAL_VAULT.shutdown()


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
    MAX_BYTES = 512 * 1024 * 1024  # 512 MB
    tmp_zip = None
    staging = None
    try:
        # Stream to a temp file — never hold a 512 MB upload in memory — and
        # stage extraction next to `dest` so a failed upload can't wipe an
        # existing dataset of the same name.
        total_bytes = 0
        with tempfile.NamedTemporaryFile(delete=False, suffix=".zip") as tmp:
            tmp_zip = tmp.name
            while True:
                chunk = await file.read(8 * 1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_BYTES:
                    raise HTTPException(413, "ZIP is larger than 512 MB — please trim it first.")
                tmp.write(chunk)
        staging = tempfile.mkdtemp(prefix=f".upload_{slug}_", dir=CUSTOM_ROOT)
        skipped_heic = 0
        try:
            with zipfile.ZipFile(tmp_zip) as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    if not info.filename.lower().endswith(IMG_EXTS):
                        if image_formats.looks_like_heic(info.filename) and not image_formats.heic_available():
                            skipped_heic += 1
                        continue
                    target = safe_join(staging, info.filename)
                    os.makedirs(os.path.dirname(target), exist_ok=True)
                    with zf.open(info) as src, open(target, "wb") as out:
                        shutil.copyfileobj(src, out)
        except zipfile.BadZipFile:
            raise HTTPException(400, "That file is not a valid ZIP archive.")
        normalize_custom_root(staging)
        if scan_user_folder(staging)["total"] == 0:
            detail = (" " + image_formats.refusal_for("photo.heic")) if skipped_heic else ""
            raise HTTPException(400, "No usable images found. CNNbuddy needs one subfolder per class inside the ZIP (e.g. cats/1.jpg, dogs/2.jpg). "
                                     f"Accepted: {image_formats.format_note()}" + detail)
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(staging, dest)
        staging = None
    except ValueError as e:
        raise HTTPException(400, str(e))
    finally:
        if tmp_zip and os.path.isfile(tmp_zip):
            try: os.unlink(tmp_zip)
            except OSError: pass
        if staging and os.path.isdir(staging):
            shutil.rmtree(staging, ignore_errors=True)
    return next((d for d in list_custom() if d["name"] == slug), {"id": f"custom:{slug}", "name": slug})


@app.post("/api/datasets/upload-images")
async def upload_images(files: List[UploadFile] = File(...), paths: str = Form("[]"), name: str = Form(...)):
    try:
        slug = safe_slug(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    dest = os.path.join(CUSTOM_ROOT, slug)
    staging = None
    try:
        try:
            rel_paths = json.loads(paths)
        except json.JSONDecodeError:
            rel_paths = []
        staging = tempfile.mkdtemp(prefix=f".upload_{slug}_", dir=CUSTOM_ROOT)
        saved = 0
        skipped_heic = 0
        total_bytes = 0
        max_bytes = 512 * 1024 * 1024
        if len(files) > 100_000:
            raise HTTPException(413, "A folder import is limited to 100,000 files.")
        for i, f in enumerate(files):
            rel = rel_paths[i] if i < len(rel_paths) else f.filename
            if not (rel or "").lower().endswith(IMG_EXTS):
                if image_formats.looks_like_heic(rel or "") and not image_formats.heic_available():
                    skipped_heic += 1
                continue
            try:
                target = safe_join(staging, rel)
            except ValueError:
                continue
            os.makedirs(os.path.dirname(target), exist_ok=True)
            with open(target, "wb") as out:
                while True:
                    chunk = f.file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > max_bytes:
                        raise HTTPException(413, "Folder import is larger than 512 MB — please choose a smaller dataset.")
                    out.write(chunk)
            saved += 1
        normalize_custom_root(staging)
        if saved == 0:
            detail = (" " + image_formats.refusal_for("photo.heic")) if skipped_heic else ""
            raise HTTPException(400, f"No image files found. Accepted: {image_formats.format_note()}" + detail)
        if scan_user_folder(staging)["total"] == 0:
            raise HTTPException(400, "No usable images found. CNNbuddy needs one subfolder per class (e.g. cats/1.jpg, dogs/2.jpg).")
        shutil.rmtree(dest, ignore_errors=True)
        os.replace(staging, dest)
        staging = None
    finally:
        if staging and os.path.isdir(staging):
            shutil.rmtree(staging, ignore_errors=True)
    return next((d for d in list_custom() if d["name"] == slug), {"id": f"custom:{slug}", "name": slug, "total": saved})


@app.post("/api/datasets/upload-csv")
async def upload_csv(file: UploadFile = File(...), name: str = Form(...)):
    try:
        slug = safe_slug(name)
    except ValueError as e:
        raise HTTPException(400, str(e))
    os.makedirs(CSV_ROOT, exist_ok=True)
    try:
        raw = await file.read(MAX_CSV_UPLOAD_BYTES + 1)
    finally:
        await file.close()
    if len(raw) > MAX_CSV_UPLOAD_BYTES:
        raise HTTPException(413, "Spreadsheet is larger than 64 MiB — please trim it first.")
    filename = (file.filename or "").lower()
    if filename.endswith(".xls") and not filename.endswith(".xlsx"):
        raise HTTPException(400, "Old-style .xls files cannot be read — open the file and use Save As → 'Excel Workbook (.xlsx)' or 'CSV (comma delimited)'.")

    dest = os.path.join(CSV_ROOT, f"{slug}.csv")
    staged_csv = None
    staged_xlsx = None
    try:
        if filename.endswith(".xlsx") or raw[:4] == b"PK\x03\x04":
            # Convert the first sheet off to the side so a bad workbook never
            # truncates or removes an existing CSV with the same name.
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".xlsx", dir=CSV_ROOT, prefix=f".{slug}."
            ) as source:
                staged_xlsx = source.name
                source.write(raw)
            with tempfile.NamedTemporaryFile(
                delete=False, suffix=".upload", dir=CSV_ROOT, prefix=f".{slug}."
            ) as output:
                staged_csv = output.name
            try:
                convert_xlsx_to_csv(staged_xlsx, staged_csv)
            except XlsxError as exc:
                raise HTTPException(400, str(exc)) from exc
        else:
            text = raw.decode("utf-8", errors="ignore")
            nonempty_lines = 0
            for line in io.StringIO(text):
                if line.strip():
                    nonempty_lines += 1
                    if nonempty_lines >= 3:
                        break
            if nonempty_lines < 3:
                raise HTTPException(400, "CSV needs a header row and at least 2 data rows.")
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", delete=False, suffix=".upload",
                dir=CSV_ROOT, prefix=f".{slug}."
            ) as output:
                staged_csv = output.name
                output.write(text)
        os.replace(staged_csv, dest)
        staged_csv = None
    finally:
        for path in (staged_xlsx, staged_csv):
            if path:
                try:
                    os.remove(path)
                except OSError:
                    pass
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
def export(req: ExportRequest, request: Request):
    if str(req.dataset).lower().startswith("csv:"):
        # Spreadsheet models export as one standalone PyTorch script (stage 2c).
        if req.kind == "onnx":
            raise HTTPException(400, "ONNX export covers picture models — a spreadsheet model is a small dense network, so export it as a PyTorch script instead.")
        if req.kind != "pytorch":
            raise HTTPException(400, "Spreadsheet models export as a standalone PyTorch script — use Export PyTorch.")
        name = req.dataset.split(":", 1)[1]
        spec = None
        if table_specs.spec_exists(name):
            try:
                spec = table_specs.load_spec(name)
            except table_specs.TableError:
                spec = None
        if spec is None:
            spec = _table_spec_for(name)  # raises 404/400 with a beginner-readable sentence
        try:
            code = export_table_code(spec, req.layers)
        except TableExportError as exc:
            raise HTTPException(400, str(exc)) from exc
        return {"filename": "table_model.py", "code": code}
    try:
        if req.kind == "keras":
            return {"filename": "model_keras.py", "code": export_keras_code(req.layers, req.dataset)}
        if req.kind == "onnx":
            _require_local_browser(request)
            if not _TRAIN_LOCK.acquire(blocking=False):
                raise HTTPException(409, "Training is using the saved weights. Wait for it to finish before exporting ONNX.")
            try:
                payload = export_onnx_model(req.layers, req.dataset)
            finally:
                _TRAIN_LOCK.release()
            return StreamingResponse(
                io.BytesIO(payload), media_type="application/onnx",
                headers={"Content-Disposition": 'attachment; filename="cnnbuddy_model.onnx"'},
            )
        if req.kind != "pytorch":
            raise HTTPException(400, "Export kind must be pytorch, keras, or onnx.")
        return {"filename": "model_pytorch.py", "code": export_pytorch_code(req.layers, req.dataset)}
    except KerasUnsupportedError as e:
        raise HTTPException(400, str(e))
    except ImportError as e:
        raise HTTPException(503, "ONNX export dependencies are missing. Reinstall the backend requirements and retry.") from e
    except ValueError as e:
        raise HTTPException(400, str(e))


class CheckRequest(BaseModel):
    layers: List[Dict[str, Any]]
    dataset: str = "mnist"


def _memory_payload(size: Dict[str, Any], warnings: List[str]) -> Dict[str, Any]:
    """What a model of this size costs in memory, in words the canvas can show."""
    return {
        "weights": size["weights"],
        "training": size["training"],
        "ram": size["ram"],
        "shareOfRam": size["shareOfRam"],
        "warnings": list(warnings),
    }


@app.post("/api/check-model")
def check_model(req: CheckRequest):
    """Pre-flight: build the model and run one dummy forward pass.
    Returns {ok, params?, outputShape?, error?} — always 200, the error is data."""
    ds = (req.dataset or "mnist").lower()
    if ds.startswith("csv:"):
        return _check_table_model(req, ds.split(":", 1)[1])
    try:
        import torch
        if not any(layer.get("type") not in {"start", "end", "note"} for layer in req.layers):
            return {"ok": False, "error": "Add at least one trainable block to the empty canvas before checking the model."}
        meta = dataset_meta(req.dataset)
        estimated = estimate_model_parameters(req.layers, num_classes=meta["num_classes"],
                                              in_channels=meta["in_channels"], input_size=meta["input_size"])
        # Refuse before building: a model that cannot fit in memory would hang the
        # backend while it tried to allocate the weights, not fail politely.
        _warnings, refusal, pre_size = memory_verdict(estimated)
        if refusal:
            return {"ok": False, "error": refusal, "memory": _memory_payload(pre_size, _warnings)}
        model = build_model(req.layers, num_classes=meta["num_classes"],
                            in_channels=meta["in_channels"], input_size=meta["input_size"])
        model.eval()
        size = meta["input_size"] or 64
        x = torch.zeros(2, meta["in_channels"], size, size)
        with torch.no_grad():
            out = model(x)
        params = sum(p.numel() for p in model.parameters())
        warnings, _refusal, post_size = memory_verdict(params)
        return {"ok": True, "params": params, "outputShape": list(out.shape),
                "memory": _memory_payload(post_size, warnings)}
    except Exception as e:
        return {"ok": False, "error": str(e)}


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


MAX_AGENT_CNN_PARAMETERS = 50_000_000
MAX_AGENT_CNN_IMAGE_BYTES = MAX_LOCAL_IMAGE_UPLOAD_BYTES
MAX_AGENT_CNN_IMAGE_PIXELS = MAX_LOCAL_IMAGE_UPLOAD_PIXELS
MAX_AGENT_CNN_MODEL_BYTES = 512 * 1024 * 1024


@app.post("/api/agent/cnn-status")
def agent_cnn_status(req: LayersRequest, request: Request):
    """Verify the local app-owned weights match this exact canvas and dataset."""
    _require_local_browser(request)
    from app.training_validation import validate_training_dataset
    from app.model_metadata import matching_model_metadata
    from app.model_limits import available_ram_bytes

    try:
        dataset = validate_training_dataset(req.dataset)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if dataset.startswith("csv:"):
        return {"trained": False, "reason": "Spreadsheet models cannot predict images."}
    if len(req.layers) > 128:
        raise HTTPException(400, "The CNN canvas is limited to 128 layers.")
    if not os.path.isfile(MODEL_PATH):
        return {"trained": False, "reason": "No CNNbuddy model weights are saved on this computer."}
    if os.path.getsize(MODEL_PATH) > MAX_AGENT_CNN_MODEL_BYTES:
        return {"trained": False, "reason": "The saved model is larger than My Agent’s 512 MB local inference limit."}
    if not _TRAIN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Training is using the saved model right now. Try again when it finishes.")
    try:
        meta = dataset_meta(dataset)
        from app.gradcam import class_names
        metadata = matching_model_metadata(
            MODEL_PATH, dataset, req.layers,
            class_names(dataset, meta["num_classes"]),
        )
        if metadata is None:
            return {"trained": False, "reason": "No saved weights have valid CNNbuddy provenance for this exact canvas, dataset, and class-label order. Train this canvas again if you changed the dataset labels; arbitrary checkpoints are not accepted."}
        try:
            parameters = estimate_model_parameters(
                req.layers, num_classes=meta["num_classes"],
                in_channels=meta["in_channels"], input_size=meta["input_size"],
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(400, str(exc)) from exc
        if parameters > MAX_AGENT_CNN_PARAMETERS:
            return {"trained": False, "reason": "This model exceeds My Agent’s 50-million-parameter local inference limit."}
        required = os.path.getsize(MODEL_PATH) + parameters * 4 + 128 * 1024 * 1024
        available = available_ram_bytes()
        if available is not None and required > available:
            return {"trained": False, "reason": "The model is not available for agent inference because it does not fit in currently free memory."}
        import torch
        model = build_model(req.layers, num_classes=meta["num_classes"],
                            in_channels=meta["in_channels"], input_size=meta["input_size"])
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        return {"trained": True, "dataset": dataset,
                "parameters": parameters, "provenance": metadata["provenance"]}
    except HTTPException:
        raise
    except Exception as exc:
        return {"trained": False,
                "reason": "CNNbuddy could not validate the saved model safely. Train this exact canvas again before using My Agent prediction."}
    finally:
        _TRAIN_LOCK.release()


@app.post("/api/agent/cnn-predict")
def agent_cnn_predict(
    request: Request,
    layers: str = Form(...),
    dataset: str = Form(...),
    file: UploadFile = File(...),
):
    """Run one bounded image prediction locally, using no caller-supplied weights."""
    _require_local_browser(request)
    from app.training_validation import validate_training_dataset
    from app.model_metadata import matching_model_metadata
    from app.model_limits import available_ram_bytes

    try:
        dataset = validate_training_dataset(dataset)
        if len(layers) > 64 * 1024:
            raise ValueError("The CNN canvas description is too large.")
        model_layers = json.loads(layers)
        if not isinstance(model_layers, list) or not 1 <= len(model_layers) <= 128:
            raise ValueError("The current canvas must contain between 1 and 128 layers.")
        if any(not isinstance(layer, dict) for layer in model_layers):
            raise ValueError("The current canvas contains an invalid layer entry.")
        if not any(layer.get("type") not in {"start", "end", "note"} for layer in model_layers):
            raise ValueError("Add a trainable layer to the current canvas first.")
    except (ValueError, TypeError, json.JSONDecodeError) as exc:
        raise HTTPException(400, str(exc)) from exc
    if dataset.startswith("csv:"):
        raise HTTPException(400, "Spreadsheet models are not image predictors.")
    if not file.filename or len(file.filename) > 255:
        raise HTTPException(400, "Choose one image with a short filename.")
    try:
        raw = file.file.read(MAX_AGENT_CNN_IMAGE_BYTES + 1)
        if len(raw) > MAX_AGENT_CNN_IMAGE_BYTES:
            raise HTTPException(413, detail="That image is over the 25 MB local-prediction limit.")
        if not raw:
            raise HTTPException(400, detail="The selected image is empty.")
    finally:
        try:
            file.file.close()
        except Exception:
            pass

    if not os.path.isfile(MODEL_PATH):
        raise HTTPException(404, "No CNNbuddy model weights are saved on this computer.")
    if os.path.getsize(MODEL_PATH) > MAX_AGENT_CNN_MODEL_BYTES:
        raise HTTPException(413, "The saved model is larger than My Agent’s 512 MB local inference limit.")
    if not _TRAIN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "Training is using the saved model right now. Try again when it finishes.")
    try:
        meta = dataset_meta(dataset)
        from app.gradcam import class_names
        metadata = matching_model_metadata(
            MODEL_PATH, dataset, model_layers,
            class_names(dataset, meta["num_classes"]),
        )
        if metadata is None:
            raise HTTPException(409, "Saved weights do not have CNNbuddy provenance for this exact canvas, dataset, and class-label order. Train this canvas again if you changed the dataset labels; arbitrary checkpoints are not accepted.")
        try:
            parameters = estimate_model_parameters(
                model_layers, num_classes=meta["num_classes"],
                in_channels=meta["in_channels"], input_size=meta["input_size"],
            )
        except (ValueError, TypeError, OverflowError) as exc:
            raise HTTPException(400, str(exc)) from exc
        if parameters > MAX_AGENT_CNN_PARAMETERS:
            raise HTTPException(413, "This model exceeds My Agent’s 50-million-parameter local inference limit.")
        required = os.path.getsize(MODEL_PATH) + parameters * 4 + 128 * 1024 * 1024
        available = available_ram_bytes()
        if available is not None and required > available:
            raise HTTPException(503, "CNNbuddy is not running this prediction because the model and safety margin do not fit in currently free memory.")

        import numpy as np
        import torch
        from PIL import Image, UnidentifiedImageError
        from app.gradcam import _normalize, class_names
        from app.model import build_model
        from app.image_formats import register_heif
        register_heif()
        try:
            with Image.open(io.BytesIO(raw)) as source:
                source.seek(0)
                width, height = source.size
                if width < 1 or height < 1 or width * height > MAX_AGENT_CNN_IMAGE_PIXELS:
                    raise HTTPException(413, "That image is larger than the 40-megapixel local-prediction limit.")
                source.load()
                image = source.copy()
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
            raise HTTPException(400, "CNNbuddy could not safely read that picture. Try a JPG or PNG image.") from exc

        if not meta["input_size"] or meta["input_size"] > 1024:
            raise HTTPException(400, "This dataset does not have a supported image input size.")
        model = build_model(model_layers, num_classes=meta["num_classes"],
                            in_channels=meta["in_channels"], input_size=meta["input_size"])
        state = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        picture = image.convert("RGB" if meta["in_channels"] == 3 else "L").resize(
            (meta["input_size"], meta["input_size"]), Image.Resampling.BILINEAR)
        array = np.asarray(picture, dtype=np.float32) / 255.0
        mean, std = _normalize(dataset)
        if array.ndim == 2:
            tensor = torch.tensor((array - mean) / std, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        else:
            tensor = torch.tensor(
                ((array - np.asarray(mean, dtype=np.float32)) /
                 np.asarray(std, dtype=np.float32)).transpose(2, 0, 1),
                dtype=torch.float32,
            ).unsqueeze(0)
        cpu_threads = min(max(int(os.environ.get("CNNBUDDY_INFERENCE_THREADS", "2") or "2"), 1), 4)
        torch.set_num_threads(cpu_threads)
        with torch.inference_mode():
            logits = model(tensor)
            if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != meta["num_classes"]:
                raise HTTPException(500, "The saved CNN returned an unexpected prediction shape.")
            probabilities = torch.softmax(logits, dim=1)[0]
            indexes = torch.topk(probabilities, min(3, probabilities.shape[0])).indices.tolist()
        names = class_names(dataset, meta["num_classes"])
        return {"predictions": [
            {"name": names[index] if index < len(names) else f"class {index}",
             "percent": round(float(probabilities[index].item()) * 100, 2)}
            for index in indexes
        ], "note": "Computed locally by CNNbuddy. Confidence is the model’s score, not a guarantee."}
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(500, "Local CNN prediction failed. Check the selected model and image, then try again.") from exc
    finally:
        _TRAIN_LOCK.release()


@app.post("/api/models/inspect-lan")
async def inspect_lan_model(request: Request, file: UploadFile = File(...)):
    _require_local_browser(request)
    if not file.filename or os.path.splitext(file.filename)[1].lower() not in {".pt", ".pth"}:
        raise HTTPException(400, "Choose a CNNbuddy LAN model bundle (.pt or .pth file).")
    raw = await file.read(MAX_BUNDLE_BYTES + 1)
    await file.close()
    if len(raw) > MAX_BUNDLE_BYTES:
        raise HTTPException(413, "The model bundle is too large. The maximum upload is 64 MB.")
    try:
        import torch
        bundle = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise HTTPException(400, "CNNbuddy could not safely read this model file. Use a new LAN model bundle, not an arbitrary PyTorch checkpoint.") from exc
    if not _TRAIN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "A training run is using the local model file. Wait for it to finish before checking a bundle.")
    try:
        return inspect_bundle(bundle)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    finally:
        _TRAIN_LOCK.release()


@app.post("/api/models/import-lan")
async def import_lan_model(
    request: Request,
    file: UploadFile = File(...),
    mode: str = Form("replace"),
    currentDataset: str = Form(""),
    currentLayers: str = Form("[]"),
):
    _require_local_browser(request)
    if not file.filename or os.path.splitext(file.filename)[1].lower() not in {".pt", ".pth"}:
        raise HTTPException(400, "Choose a CNNbuddy LAN model bundle (.pt or .pth file).")
    raw = await file.read(MAX_BUNDLE_BYTES + 1)
    await file.close()
    if len(raw) > MAX_BUNDLE_BYTES:
        raise HTTPException(413, "The model bundle is too large. The maximum upload is 64 MB.")
    try:
        import torch
        bundle = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise HTTPException(400, "CNNbuddy could not safely read this model file. Use a new LAN model bundle, not an arbitrary PyTorch checkpoint.") from exc
    if not _TRAIN_LOCK.acquire(blocking=False):
        raise HTTPException(409, "A training run is using the local model file. Wait for it to finish before importing weights.")
    try:
        current_layers = parse_current_layers(currentLayers) if mode == "match" else None
        return install_bundle(bundle, MODEL_PATH, mode, currentDataset, current_layers)
    except ValueError as exc:
        raise HTTPException(409 if mode == "match" else 400, str(exc)) from exc
    finally:
        _TRAIN_LOCK.release()


class AgentChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    base_url: str = "https://api.openai.com"
    api_key: str = ""
    temperature: float = 0.7
    tools: Optional[List[Dict[str, Any]]] = None


class KnowledgeSearchRequest(BaseModel):
    query: str
    limit: int = 4


class LocalVaultSetupRequest(BaseModel):
    username: str
    password: str


class LocalVaultUnlockRequest(BaseModel):
    password: str


class LocalVaultProjectRequest(BaseModel):
    project: Dict[str, Any]


def _require_local_browser(request: Request):
    client_ip = request.client.host if request.client else ""
    origin = request.headers.get("origin")
    if not is_local_browser_request(client_ip, origin):
        raise HTTPException(403, "This local-only action can only be used from CNNbuddy running on this computer.")


def _vault_call(fn, *args):
    try:
        return fn(*args)
    except VaultError as exc:
        raise HTTPException(exc.status, str(exc)) from exc


@app.get("/api/local-vault/status")
def local_vault_status(request: Request):
    _require_local_browser(request)
    return LOCAL_VAULT.status()


@app.post("/api/local-vault/setup")
def local_vault_setup(req: LocalVaultSetupRequest, request: Request):
    _require_local_browser(request)
    return _vault_call(LOCAL_VAULT.setup, req.username, req.password)


@app.post("/api/local-vault/unlock")
def local_vault_unlock(req: LocalVaultUnlockRequest, request: Request):
    _require_local_browser(request)
    return _vault_call(LOCAL_VAULT.unlock, req.password)


@app.post("/api/local-vault/lock")
def local_vault_lock(request: Request, session: str = Header(default="", alias="X-CNNbuddy-Vault-Session")):
    _require_local_browser(request)
    _vault_call(LOCAL_VAULT.lock, session)
    return {"ok": True}


@app.get("/api/local-vault/projects")
def local_vault_projects(request: Request, session: str = Header(default="", alias="X-CNNbuddy-Vault-Session")):
    _require_local_browser(request)
    return {"projects": _vault_call(LOCAL_VAULT.list_projects, session)}


@app.get("/api/local-vault/projects/{project_id}")
def local_vault_project_get(project_id: str, request: Request, session: str = Header(default="", alias="X-CNNbuddy-Vault-Session")):
    _require_local_browser(request)
    return _vault_call(LOCAL_VAULT.get_project, session, project_id)


@app.put("/api/local-vault/projects/{project_id}")
def local_vault_project_save(project_id: str, req: LocalVaultProjectRequest, request: Request,
                             session: str = Header(default="", alias="X-CNNbuddy-Vault-Session")):
    _require_local_browser(request)
    return _vault_call(LOCAL_VAULT.save_project, session, project_id, req.project)


@app.delete("/api/local-vault/projects/{project_id}")
def local_vault_project_delete(project_id: str, request: Request,
                               session: str = Header(default="", alias="X-CNNbuddy-Vault-Session")):
    _require_local_browser(request)
    _vault_call(LOCAL_VAULT.delete_project, session, project_id)
    return {"ok": True}


@app.get("/api/agent/local-models")
def agent_local_models(request: Request, base_url: str = "http://localhost:11434"):
    """List models installed in a loopback Ollama server; never proxy arbitrary URLs."""
    _require_local_browser(request)
    try:
        from app.gguf_import import read_gguf_import_records
        models = list_local_ollama_models(base_url)
        records = read_gguf_import_records(data_path("gguf-imports"))
        for model in models:
            receipt = records.get(model["name"])
            model["provenance"] = receipt["source"] if receipt else "Existing Ollama model"
            if receipt:
                model["sourceSha256"] = receipt["sha256"]
                model["importedAt"] = receipt["importedAt"]
        return {"models": models}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except LocalModelCatalogError as exc:
        raise HTTPException(502, str(exc)) from exc


@app.get("/api/agent/gguf-preflight")
def agent_gguf_preflight(request: Request, size_bytes: int,
                         base_url: str = "http://localhost:11434"):
    """Bounded disk/RAM estimate before a user confirms local GGUF import."""
    _require_local_browser(request)
    from app.gguf_import import MAX_GGUF_BYTES, local_ollama_base, memory_estimate, disk_estimate
    from app.model_limits import available_ram_bytes
    if type(size_bytes) is not int or size_bytes < 24 or size_bytes > MAX_GGUF_BYTES:
        raise HTTPException(400, "GGUF files must be between 24 bytes and 8 GiB for this bounded local import.")
    try:
        base = local_ollama_base(base_url)
        models = list_local_ollama_models(base)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except LocalModelCatalogError as exc:
        raise HTTPException(502, str(exc)) from exc
    root = data_path("gguf-imports")
    os.makedirs(root, mode=0o700, exist_ok=True)
    free_disk = shutil.disk_usage(root).free
    available = available_ram_bytes()
    required_ram = memory_estimate(size_bytes)
    required_disk = disk_estimate(size_bytes)
    return {
        "ollamaReachable": True,
        "installedModelCount": len(models),
        "sizeBytes": size_bytes,
        "estimatedRamBytes": required_ram,
        "availableRamBytes": available,
        "fitsRamEstimate": None if available is None else required_ram <= available,
        "requiredDiskBytes": required_disk,
        "freeDiskBytes": free_disk,
        "fitsDiskEstimate": required_disk <= free_disk,
        "estimateNote": "Rough estimate: RAM is GGUF file size × 1.25 plus 512 MiB. Disk allowance is 3× file size plus 512 MiB for the upload spool, CNNbuddy staging, Ollama's blob, and a margin; free space is measured beside CNNbuddy's staging folder. Ollama may store models on another volume, which is not measured. GPU/VRAM, context length, other Ollama overhead, and other apps are not fully measured; leave additional room.",
    }


@app.post("/api/agent/gguf-import")
def agent_gguf_import(request: Request, file: UploadFile = File(...),
                      base_url: str = Form("http://localhost:11434")):
    """Import one user-selected, header-checked GGUF into local Ollama only."""
    _require_local_browser(request)
    from app.gguf_import import (
        GGUFImportError, local_ollama_base, record_gguf_import,
        read_gguf_import_records,
        stage_gguf_upload, import_gguf_to_ollama,
    )
    from app.model_limits import available_ram_bytes

    filename = str(file.filename or "")
    if len(filename) > 255 or os.path.splitext(filename)[1].casefold() != ".gguf":
        raise HTTPException(400, "Choose a GGUF model file (.gguf). Other model/checkpoint formats are not imported into Ollama here.")
    try:
        base = local_ollama_base(base_url)
        list_local_ollama_models(base)  # fail before copying a multi-gigabyte upload if Ollama is offline
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    except LocalModelCatalogError as exc:
        raise HTTPException(502, str(exc)) from exc

    root = data_path("gguf-imports")
    os.makedirs(root, mode=0o700, exist_ok=True)
    available = available_ram_bytes()
    free_disk = shutil.disk_usage(root).free
    if not _GGUF_IMPORT_LOCK.acquire(blocking=False):
        try:
            file.file.close()
        except Exception:
            pass
        raise HTTPException(409, "Another local GGUF import is already running. Wait for it to finish before starting another import.")
    staged = None
    try:
        staged = stage_gguf_upload(file, root, available_bytes=available,
                                   disk_free_bytes=free_disk)
        model_name = f"cnnbuddy-gguf-{staged['sha256']}"
        records = read_gguf_import_records(root)
        installed_names = {item["name"] for item in list_local_ollama_models(base)}
        if model_name in installed_names:
            receipt = records.get(model_name)
            if not receipt or receipt.get("sha256") != staged["sha256"]:
                raise HTTPException(409, "A model with this content-derived name already exists in Ollama but has no matching CNNbuddy import receipt. CNNbuddy will not overwrite it.")
            return {"modelName": model_name, "sha256": staged["sha256"],
                    "sizeBytes": staged["sizeBytes"], "alreadyInstalled": True,
                    "provenance": receipt["source"],
                    "memoryEstimateBytes": staged["memoryEstimateBytes"],
                    "availableRamBytes": available,
                    "ggufVersion": staged["header"]["version"]}
        result = import_gguf_to_ollama(base, staged["path"], staged["sha256"],
                                       model_name, staged["sizeBytes"])
        try:
            record_gguf_import(root, model_name, staged["sha256"],
                               staged["sizeBytes"], staged["header"])
            provenance_saved = True
        except Exception:
            provenance_saved = False
        return {**result, "alreadyInstalled": False,
                "provenance": "CNNbuddy local GGUF import" if provenance_saved else "Imported into local Ollama; CNNbuddy could not save the local provenance receipt",
                "provenanceSaved": provenance_saved,
                "memoryEstimateBytes": staged["memoryEstimateBytes"],
                "availableRamBytes": available,
                "ggufVersion": staged["header"]["version"],
                "note": "Model bytes went only to the configured loopback Ollama server. Ollama parses and runs this model locally; the GGUF may remain in Ollama's own model store after this request."}
    except HTTPException:
        raise
    except LocalModelCatalogError as exc:
        raise HTTPException(502, str(exc)) from exc
    except (ValueError, OSError) as exc:
        raise HTTPException(400, str(exc)) from exc
    except GGUFImportError as exc:
        raise HTTPException(502, str(exc)) from exc
    finally:
        try:
            file.file.close()
        except Exception:
            pass
        try:
            if staged and os.path.isfile(staged.get("path", "")):
                os.unlink(staged["path"])
        except OSError:
            pass
        finally:
            _GGUF_IMPORT_LOCK.release()


@app.get("/api/agent/knowledge")
def agent_knowledge_list(request: Request):
    _require_local_browser(request)
    return {"documents": KNOWLEDGE_PACK.list_documents()}


@app.post("/api/agent/knowledge/upload")
async def agent_knowledge_upload(request: Request, file: UploadFile = File(...)):
    _require_local_browser(request)
    try:
        raw = await file.read(MAX_FILE_BYTES + 1)
        document = KNOWLEDGE_PACK.add_document(file.filename or "", raw)
        return {"document": document, "documents": KNOWLEDGE_PACK.list_documents()}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/agent/knowledge/{document_id}")
def agent_knowledge_remove(document_id: str, request: Request):
    _require_local_browser(request)
    if not KNOWLEDGE_PACK.remove_document(document_id):
        raise HTTPException(404, "That document is not in your knowledge pack.")
    return {"documents": KNOWLEDGE_PACK.list_documents()}


@app.post("/api/agent/knowledge/search")
def agent_knowledge_search(req: KnowledgeSearchRequest, request: Request):
    _require_local_browser(request)
    return {"hits": KNOWLEDGE_PACK.search(req.query, req.limit)}


class HealthRequest(BaseModel):
    name: str = ""


@app.post("/api/datasets/health")
def datasets_health(req: HealthRequest):
    return dataset_health(req.name)


@app.post("/api/gradcam")
async def gradcam_endpoint(layers: str = Form(...), dataset: str = Form("mnist"), file: Optional[UploadFile] = File(None)):
    try:
        ls = json.loads(layers)
        if not isinstance(ls, list):
            raise ValueError
    except Exception:
        raise HTTPException(400, "layers must be a JSON array.")
    file_bytes = None
    if file is not None:
        try:
            file_bytes = await file.read(MAX_LOCAL_IMAGE_UPLOAD_BYTES + 1)
        finally:
            await file.close()
        if len(file_bytes) > MAX_LOCAL_IMAGE_UPLOAD_BYTES:
            raise HTTPException(413, "Grad-CAM images are limited to 25 MiB.")
        if not file_bytes:
            raise HTTPException(400, "The selected image is empty.")
    result = gradcam(ls, dataset, file_bytes)
    if "error" in result:
        raise HTTPException(400, result["error"])
    return result


def _table_spec_for(name: str) -> dict:
    """Read a spreadsheet and work out how it would be learned from.

    Used by the pre-flight check and the Train panel's answer-column picker.
    Raises HTTPException with a sentence a beginner can act on.
    """
    try:
        slug = safe_slug(name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    path = os.path.join(CSV_ROOT, f"{slug}.csv")
    if not os.path.isfile(path):
        raise HTTPException(404, f"Spreadsheet '{slug}' is not on this computer any more — upload it again.")
    try:
        return table_specs.build_spec(path, max_rows=20_000)
    except table_specs.TableError as exc:
        raise HTTPException(400, f"Spreadsheet problem: {exc}") from exc


def _table_outputs(spec: dict) -> int:
    return 1 if spec.get("task") == "number" else max(2, len(spec.get("labels") or []))


def _check_table_model(req: "CheckRequest", name: str) -> dict:
    """Pre-flight for a spreadsheet model: same idea as the picture check."""
    spec = _table_spec_for(name)
    outputs = _table_outputs(spec)
    features = int(spec.get("featureCount") or 0)
    try:
        plan = plan_table_model(req.layers, features, outputs, task=spec.get("task") or "category")
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "table": _table_plan_payload(spec, plan=None)}
    warnings, refusal, size = memory_verdict(plan["parameters"])
    if refusal:
        return {"ok": False, "error": refusal, "memory": _memory_payload(size, warnings),
                "table": _table_plan_payload(spec, plan)}
    try:
        import torch
        model, _ = build_table_model(req.layers, features, outputs, task=spec.get("task") or "category")
        model.eval()
        with torch.no_grad():
            out = model(torch.zeros(2, features))
        return {"ok": True, "params": plan["parameters"], "outputShape": list(out.shape),
                "memory": _memory_payload(size, warnings), "table": _table_plan_payload(spec, plan)}
    except Exception as exc:                       # noqa: BLE001 — the error is the answer
        return {"ok": False, "error": str(exc), "table": _table_plan_payload(spec, plan)}


def _table_plan_payload(spec: dict, plan: Optional[dict]) -> dict:
    payload = {
        "task": spec.get("task"),
        "taskWhy": spec.get("taskWhy"),
        "labelColumn": (spec.get("labelColumn") or {}).get("name"),
        "labels": spec.get("labels") or [],
        "featureCount": spec.get("featureCount"),
        "rows": spec.get("rows") or {},
        "columns": [{"name": c["name"], "kind": c["kind"], "reason": c.get("reason", ""), "width": c.get("width", 0)}
                    for c in spec.get("columns") or []],
        "notes": spec.get("notes") or [],
    }
    if plan is not None:
        payload.update({"used": plan["used"], "skipped": plan["skipped"],
                        "fallback": plan["fallback"], "parameters": plan["parameters"]})
    return payload


@app.get("/api/datasets/csv/{name}/columns")
def csv_columns(request: Request, name: str):
    """What CNNbuddy makes of a spreadsheet: which columns it can learn from,
    which it will ignore and why, and whether the answer is a category or a number."""
    _require_local_browser(request)
    spec = _table_spec_for(name)
    return {"name": safe_slug(name), **_table_plan_payload(spec, None)}


@app.get("/api/tables")
def tables_list(request: Request):
    """Saved spreadsheet models — the ones 🔎 Use my model can label new rows with."""
    _require_local_browser(request)
    return {"tables": table_specs.list_tables(), "limits": {
        "maxRows": table_specs.MAX_ROWS,
        "maxFeatures": table_specs.MAX_FEATURES,
        "maxCategories": table_specs.MAX_CATEGORIES,
        "maxFileBytes": table_specs.MAX_FILE_BYTES,
    }}


@app.delete("/api/tables/{name}")
def tables_delete(request: Request, name: str):
    _require_local_browser(request)
    try:
        slug = safe_slug(name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not table_specs.delete_table(slug):
        raise HTTPException(404, f"No saved spreadsheet model called '{slug}'.")
    return {"deleted": slug}


class PredictRunRequest(BaseModel):
    layers: List[Dict[str, Any]]
    settings: Dict[str, Any] = {}


@app.get("/api/predict/jobs")
def predict_jobs_list(request: Request):
    _require_local_browser(request)
    return {"jobs": PREDICT_STORE.list_jobs(), "limits": {
        "maxImagesPerJob": MAX_IMAGES_PER_PREDICT_JOB,
        "maxUploadBytes": PREDICT_MAX_UPLOAD_BYTES,
        "maxStoredJobs": MAX_STORED_PREDICT_JOBS,
        "maxTableRowsPerJob": MAX_TABLE_ROWS_PER_PREDICT_JOB,
        "maxTableBytes": MAX_TABLE_BYTES_PER_PREDICT_JOB,
    }, "tables": table_specs.list_tables()}


@app.post("/api/predict/jobs")
async def predict_jobs_create(request: Request, files: List[UploadFile] = File(...), name: str = Form("")):
    """Stage the user's own pictures for batch prediction. Nothing is uploaded anywhere else."""
    _require_local_browser(request)
    job = None
    try:
        job = PREDICT_STORE.create_job(name)
        for upload in files:
            job = PREDICT_STORE.add_upload(job["id"], upload.filename or "", upload.file)
        if job["images"] == 0:
            raise ValueError("No usable pictures found. Add JPG, PNG, BMP or WEBP files — or a ZIP of them.")
        return {"job": job}
    except ValueError as exc:
        if job is not None:
            try:
                PREDICT_STORE.delete_job(job["id"])
            except ValueError:
                pass
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/predict/tables")
async def predict_table_create(request: Request, file: UploadFile = File(...),
                               tableModel: str = Form(...), name: str = Form("")):
    """Stage a spreadsheet to be labelled by a model the user trained on this PC."""
    _require_local_browser(request)
    job = None
    try:
        job = PREDICT_STORE.create_job(name or (file.filename or ""), kind="table")
        job = PREDICT_STORE.add_table_upload(job["id"], file.filename or "", file.file, tableModel)
        return {"job": job}
    except (ValueError, table_specs.TableError) as exc:
        if job is not None:
            try:
                PREDICT_STORE.delete_job(job["id"])
            except ValueError:
                pass
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/predict/jobs/{job_id}")
def predict_job_detail(job_id: str, request: Request):
    _require_local_browser(request)
    try:
        meta = PREDICT_STORE.get_meta(job_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    preview: List[Dict[str, Any]] = []
    try:
        preview = PREDICT_STORE.load_rows(job_id)[:PREDICT_PREVIEW_ROWS]
    except ValueError:
        preview = []
    return {"job": meta, "preview": preview,
            "csvUrl": f"/api/predict/jobs/{meta['id']}/results.csv" if meta.get("summary") else ""}


@app.post("/api/predict/jobs/{job_id}/run")
def predict_job_run(job_id: str, req: PredictRunRequest, request: Request):
    _require_local_browser(request)
    try:
        kind = PREDICT_STORE.get_meta(job_id).get("kind", "images")
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    stream = (predict_table_stream(PREDICT_STORE, job_id, req.settings) if kind == "table"
              else predict_stream(PREDICT_STORE, job_id, req.layers, req.settings))
    return StreamingResponse(stream, media_type="application/x-ndjson")


@app.get("/api/predict/jobs/{job_id}/results.csv")
def predict_job_csv(job_id: str, request: Request):
    _require_local_browser(request)
    try:
        meta = PREDICT_STORE.get_meta(job_id)
        if meta.get("kind") == "table":
            # The user's own columns plus CNNbuddy's answers, written during the run.
            path = os.path.join(PREDICT_STORE.job_dir(job_id), "results.csv")
            if not os.path.isfile(path):
                raise ValueError("This spreadsheet run has no results yet. Run it first.")
            return FileResponse(path, media_type="text/csv",
                                headers={"Content-Disposition": f'attachment; filename="cnnbuddy-labelled-{meta["id"]}.csv"'})
        text = build_prediction_csv(PREDICT_STORE.load_rows(job_id), meta.get("thresholdPercent", 70))
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    # utf-8-sig so Excel/LibreOffice open the labels correctly instead of guessing an encoding.
    return StreamingResponse(
        io.BytesIO(text.encode("utf-8-sig")), media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="cnnbuddy-predictions-{meta["id"]}.csv"'},
    )


@app.post("/api/predict/jobs/{job_id}/sort")
def predict_job_sort(job_id: str, request: Request, thresholdPercent: float = Form(70)):
    """Copy (never move) the pictures into one folder per guessed label."""
    _require_local_browser(request)
    try:
        return PREDICT_STORE.sort_results(job_id, thresholdPercent)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.delete("/api/predict/jobs/{job_id}")
def predict_job_delete(job_id: str, request: Request):
    _require_local_browser(request)
    try:
        PREDICT_STORE.delete_job(job_id)
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc
    return {"deleted": job_id}


@app.post("/api/agent/chat")
def agent_chat(req: AgentChatRequest):
    """Forward My Agent chat only to OpenAI HTTPS or an explicit loopback Ollama URL.

    This is not a generic provider proxy: refusing arbitrary URLs protects the
    OpenAI key and prevents SSRF into LAN services. Nothing is logged or stored.
    """
    import urllib.error
    import urllib.request

    key = (req.api_key or "").strip()
    local_provider = key == "ollama"
    try:
        base = validate_agent_provider_base_url(req.base_url, local_provider=local_provider)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not local_provider and not key:
        raise HTTPException(400, "Missing API key — paste your OpenAI key (stored only in your browser) or switch to a local model like Ollama.")
    if not req.messages:
        raise HTTPException(400, "messages must not be empty.")
    import math
    if len(req.messages) > 64:
        raise HTTPException(413, "My Agent chat is limited to 64 messages per request.")
    if not isinstance(req.model, str) or not req.model.strip() or len(req.model) > 120:
        raise HTTPException(400, "Choose a model name up to 120 characters long.")
    if not math.isfinite(req.temperature) or not 0 <= req.temperature <= 2:
        raise HTTPException(400, "Choose a finite temperature from 0 to 2.")
    if len(key) > 4096:
        raise HTTPException(400, "The API key value is too long.")
    if req.tools is not None and len(req.tools) > 8:
        raise HTTPException(400, "CNNbuddy supports at most eight approved agent tools at once.")
    body = {"model": req.model.strip(), "messages": req.messages, "temperature": req.temperature}
    if req.tools:
        body["tools"] = req.tools
        body["tool_choice"] = "auto"
    try:
        data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise HTTPException(400, "The chat request contains values CNNbuddy cannot send safely.") from exc
    if len(data) > 1024 * 1024:
        raise HTTPException(413, "The My Agent request is over the 1 MB limit. Shorten the chat or shared context.")
    headers = {"Content-Type": "application/json"}
    if key and not local_provider:
        headers["Authorization"] = f"Bearer {key}"
    request = urllib.request.Request(f"{base}/v1/chat/completions", data=data, headers=headers, method="POST")

    class _NoProviderRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    try:
        opener_handlers = [_NoProviderRedirect()]
        if local_provider:
            opener_handlers.insert(0, urllib.request.ProxyHandler({}))
        opener = urllib.request.build_opener(*opener_handlers)
        with opener.open(request, timeout=90) as resp:
            response_bytes = resp.read(2 * 1024 * 1024 + 1)
        if len(response_bytes) > 2 * 1024 * 1024:
            raise HTTPException(502, "The AI provider response exceeded CNNbuddy’s 2 MB safety limit.")
        try:
            return json.loads(response_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise HTTPException(502, "The AI provider returned a response CNNbuddy could not read safely.") from exc
    except HTTPException:
        raise
    except urllib.error.HTTPError as e:
        detail = e.read(400).decode("utf-8", errors="ignore")
        raise HTTPException(e.code, f"AI provider error {e.code}: {detail}")
    except Exception as e:
        raise HTTPException(502, f"Couldn't reach the AI provider ({e}). Check your internet/base URL — or run a local model like Ollama and point base_url at http://localhost:11434.")


@app.get("/api/presets/results")
def preset_results():
    """Real benchmark output of scripts/benchmark_presets.py, if it has been run."""
    path = data_path("preset_results.json")
    if not os.path.isfile(path):
        return {"results": [], "note": "No benchmark run yet — python scripts/benchmark_presets.py"}
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {"results": [], "note": "preset_results.json is unreadable — re-run the benchmark script."}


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


# ===== Opt-in LAN groups =====

@app.get("/api/identity")
def identity_status(request: Request):
    _require_lan_groups(request, local_ui=True)
    return LAN_GROUPS.identity_status()


@app.post("/api/identity")
def identity_create(req: IdentityCreateRequest, request: Request):
    """Choose this computer's username (first run only).

    The identity becomes the group account key, so it must exist before any
    group does — existing groups refuse the adoption rather than half-apply it.
    """
    _require_lan_groups(request, local_ui=True)
    try:
        if LAN_GROUPS.list_groups():
            raise ValueError(
                "This computer already has groups signed with its current key. "
                "Choose a username before creating or joining groups.")
        from app.identity import DEFAULT_PATH as identity_path
        from app.identity import Identity
        Identity.create(identity_path, req.username)
        result = LAN_GROUPS.adopt_identity()
        return {**result, "created": True}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/lan-groups/status")
def lan_group_status():
    enabled = os.environ.get("CNNBUDDY_LAN_GROUPS") == "1"
    listening = LAN_GROUPS.discovery_listening
    return {
        "enabled": enabled,
        "peerId": LAN_GROUPS.peer_id,
        "discoveryListening": listening,
        "needsRestart": enabled and not listening,
    }


@app.get("/api/lan-groups")
def lan_group_list(request: Request):
    _require_lan_groups(request, local_ui=True)
    return {"groups": LAN_GROUPS.list_groups()}


@app.post("/api/lan-groups/discover")
def lan_group_discover(request: Request):
    _require_lan_groups(request, local_ui=True)
    return {"peers": LAN_GROUPS.discover_peers()}


@app.post("/api/lan-groups/create")
def lan_group_create(req: LanCreateRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.create_group(req.name)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/join")
def lan_group_join(req: LanJoinRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.join_group(req.inviteCode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/rotate-invite")
def lan_group_rotate_invite(group_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.rotate_invite(group_id)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/remove-member")
def lan_group_remove_member(group_id: str, req: LanRemoveMemberRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.remove_member(group_id, req.peerId)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/auto-sync")
def lan_group_auto_sync(group_id: str, req: LanAutoSyncRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.configure_auto_sync(group_id, req.enabled, req.peerUrls or [], req.intervalSeconds)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/retention")
def lan_group_retention(group_id: str, req: LanRetentionRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.set_retention(group_id, req.seconds)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/lan-groups/{group_id}/messages")
def lan_group_messages(group_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return {"messages": LAN_GROUPS.messages(group_id)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/messages")
def lan_group_post(group_id: str, req: LanMessageRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        message = LAN_GROUPS.post_message(group_id, req.text)
        return {"message": message}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/block")
def lan_group_block(group_id: str, req: LanBlockRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.block_member(group_id, req.peerId)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/unblock")
def lan_group_unblock(group_id: str, req: LanBlockRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.unblock_member(group_id, req.peerId)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/lan-groups/{group_id}/blocked")
def lan_group_blocked(group_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return {"blocked": LAN_GROUPS.list_blocked(group_id)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/report")
def lan_group_report(group_id: str, req: LanReportRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.report_member(group_id, req.peerId, req.reason)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/capabilities")
def lan_group_announce(group_id: str, req: LanCapabilityRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.announce_capabilities(group_id, gpu=req.gpu,
                                                compute=req.compute,
                                                label=req.label,
                                                detail=req.detail)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/lan-groups/{group_id}/capabilities")
def lan_group_capabilities(group_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return {"capabilities": LAN_GROUPS.capabilities(group_id)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/lan-groups/{group_id}/reports")
def lan_group_reports(group_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return {"reports": LAN_GROUPS.reports(group_id)}
    except ValueError as exc:
        message = str(exc)
        if "moderator" in message:
            raise HTTPException(403, message) from exc
        raise HTTPException(404, message) from exc


@app.get("/api/lan-files/{group_id}")
def lan_group_files_list(group_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return {"files": LAN_FILES.list_files(LAN_GROUPS, group_id)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/lan-files/{group_id}")
def lan_group_file_upload(group_id: str, request: Request, file: UploadFile = File(...)):
    _require_lan_groups(request, local_ui=True)
    try:
        return {"file": LAN_FILES.share_file(LAN_GROUPS, group_id, file.filename or "shared-file", file.file)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/lan-files/{group_id}/{file_id}")
def lan_group_file_download(group_id: str, file_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        encoded_name, size = LAN_FILES.download_headers(LAN_GROUPS, group_id, file_id)
        return StreamingResponse(
            LAN_FILES.iter_file(LAN_GROUPS, group_id, file_id),
            media_type="application/octet-stream",
            headers={"Content-Disposition": f"attachment; filename*=UTF-8''{encoded_name}",
                     "Content-Length": str(size)},
        )
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/files/sync")
def lan_group_files_sync(group_id: str, req: LanFileSyncRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_FILES.sync_with_peer(LAN_GROUPS, group_id, req.peerUrl)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/files/exchange")
def lan_group_files_exchange(
    group_id: str,
    req: LanExchangeRequest,
    request: Request,
    auth_time: str = Header(default="", alias="X-CNNbuddy-Time"),
    auth_nonce: str = Header(default="", alias="X-CNNbuddy-Nonce"),
):
    _require_lan_groups()
    try:
        source = request.client.host if request.client else "unknown"
        return LAN_FILES.receive_exchange(LAN_GROUPS, group_id, req.envelope, auth_time, auth_nonce, source)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/dataset/contribute")
def lan_group_contribute(
    group_id: str,
    request: Request,
    file: UploadFile = File(...),
    license: str = Form(...),
    purpose: str = Form(...),
):
    """Share a file into the group together with its signed consent —
    the only way a file ever enters the dataset manifest."""
    _require_lan_groups(request, local_ui=True)
    from app.group_data import contribute
    try:
        return {"contribution": contribute(
            LAN_GROUPS, LAN_FILES, group_id,
            file.filename or "shared-file", file.file, license, purpose)}
    except ValueError as exc:
        message = str(exc)
        if "moderator" in message:
            raise HTTPException(403, message) from exc
        raise HTTPException(400, message) from exc


@app.get("/api/lan-groups/{group_id}/dataset")
def lan_group_dataset(group_id: str, request: Request):
    """Everything the dataset panel shows in one honest call: the pin
    (re-verified on every fetch), member scores, label coverage, and the
    dispute queue for moderators only."""
    _require_lan_groups(request, local_ui=True)
    from app import group_data
    try:
        health = group_data.group_dataset_health(LAN_GROUPS, LAN_FILES, group_id)
        scores = group_data.contribution_scores(LAN_GROUPS, group_id)
        try:
            open_flags = group_data.flags(LAN_GROUPS, group_id)
        except ValueError:
            open_flags = []          # not a moderator: queue is mod-only
        return {"dataset": health, "scores": scores, "flags": open_flags}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/dataset/flag")
def lan_group_dataset_flag(group_id: str, req: LanDatasetFlagRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    from app.group_data import raise_flag
    try:
        return {"flag": raise_flag(LAN_GROUPS, group_id, req.fileId, req.reason)}
    except ValueError as exc:
        message = str(exc)
        if "not shared" in message:
            raise HTTPException(404, message) from exc
        raise HTTPException(400, message) from exc


@app.post("/api/lan-groups/{group_id}/dataset/resolve")
def lan_group_dataset_resolve(group_id: str, req: LanDatasetResolveRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    from app.group_data import resolve_flag
    try:
        return {"resolved": resolve_flag(LAN_GROUPS, group_id, req.fileId, req.action)}
    except ValueError as exc:
        message = str(exc)
        if "moderator" in message:
            raise HTTPException(403, message) from exc
        raise HTTPException(400, message) from exc


@app.post("/api/lan-groups/{group_id}/dataset/materialize")
def lan_group_dataset_materialize(group_id: str, request: Request):
    """Write hash-verified local copies of the manifest (CSVs also land
    in the app's csv root so the existing dataset tooling reads them)."""
    _require_lan_groups(request, local_ui=True)
    from app.group_data import materialize
    try:
        return {"materialized": materialize(LAN_GROUPS, LAN_FILES, group_id)}
    except ValueError as exc:
        message = str(exc)
        if "does not exist" in message:
            raise HTTPException(404, message) from exc
        raise HTTPException(400, message) from exc


def _training_error(exc: ValueError) -> HTTPException:
    message = str(exc)
    if "banned" in message or "removed" in message:
        return HTTPException(403, message)
    if "does not exist" in message or "not found" in message:
        return HTTPException(404, message)
    return HTTPException(400, message)


@app.post("/api/lan-groups/{group_id}/training-runs")
def lan_group_run_start(group_id: str, req: LanRunRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    from app.wan_training import start_run
    try:
        return {"run": start_run(LAN_GROUPS, group_id, req.title, req.spec)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.get("/api/lan-groups/{group_id}/training-runs")
def lan_group_run_list(group_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    from app.wan_training import runs
    try:
        return {"runs": runs(LAN_GROUPS, group_id)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.get("/api/lan-groups/{group_id}/training-runs/{run_id}")
def lan_group_run_detail(group_id: str, run_id: str, request: Request):
    """Chain state + verdicts + closes for one run — recomputed from the
    signed feed on every fetch."""
    _require_lan_groups(request, local_ui=True)
    from app.wan_training import chain_state, round_closes, verdicts
    try:
        return {"state": chain_state(LAN_GROUPS, group_id, run_id),
                "verdicts": verdicts(LAN_GROUPS, group_id, run_id),
                "closes": round_closes(LAN_GROUPS, group_id, run_id)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.post("/api/lan-groups/{group_id}/training-runs/{run_id}/checkpoint")
def lan_group_run_checkpoint(group_id: str, run_id: str,
                             req: LanCheckpointRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    from app.wan_training import post_checkpoint
    try:
        return {"checkpoint": post_checkpoint(
            LAN_GROUPS, group_id, run_id, req.round, req.weightsHash,
            req.metrics)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.post("/api/lan-groups/{group_id}/training-runs/{run_id}/spot-check")
def lan_group_run_spot_check(group_id: str, run_id: str,
                             req: LanSpotCheckRequest, request: Request):
    """Re-evaluate the checkpoint's declared metrics against your held-out
    measurement and post the signed verdict."""
    _require_lan_groups(request, local_ui=True)
    from app.wan_training import spot_check
    try:
        return {"verdict": spot_check(LAN_GROUPS, group_id, run_id,
                                      req.checkpointId,
                                      measured=req.measured)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.post("/api/lan-groups/{group_id}/training-runs/{run_id}/close")
def lan_group_run_close(group_id: str, run_id: str,
                        req: LanCloseRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    from app.wan_training import close_round
    try:
        return {"closed": close_round(LAN_GROUPS, group_id, run_id,
                                      req.round)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.post("/api/lan-groups/{group_id}/adapters")
def lan_group_adapter_post(group_id: str, req: LanArtifactRequest,
                           request: Request):
    """Post a signed adapter artifact (parent must already be in this
    group's feed — lineage is refused by name otherwise)."""
    _require_lan_groups(request, local_ui=True)
    from app.lora_gossip import post_artifact
    try:
        return {"artifact": post_artifact(
            LAN_GROUPS, group_id, parent=req.parent, rank=req.rank,
            alpha=req.alpha, steps=req.steps, weights_hash=req.weightsHash,
            metrics=req.metrics)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.get("/api/lan-groups/{group_id}/adapters")
def lan_group_adapter_list(group_id: str, request: Request):
    """Artifacts in feed order, the deterministic pending merge plan, and
    every merge — all recomputed from the chain on each fetch."""
    _require_lan_groups(request, local_ui=True)
    from app.lora_gossip import artifacts, merges, plan_merge
    try:
        return {"artifacts": artifacts(LAN_GROUPS, group_id),
                "plan": plan_merge(LAN_GROUPS, group_id),
                "merges": merges(LAN_GROUPS, group_id)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.post("/api/lan-groups/{group_id}/adapters/merge")
def lan_group_adapter_merge(group_id: str, req: LanMergeRequest,
                            request: Request):
    """Pin a merge over the current plan (the torch-side merge produces
    the output hash; this refuses empty plans, consumed inputs and
    duplicate rounds by name)."""
    _require_lan_groups(request, local_ui=True)
    from app.lora_gossip import post_merge
    try:
        return {"merge": post_merge(LAN_GROUPS, group_id, req.round,
                                    req.outputWeightsHash)}
    except ValueError as exc:
        raise _training_error(exc) from exc


@app.post("/api/lan-groups/{group_id}/compute/jobs")
def lan_group_job_submit(group_id: str, req: LanJobRequest, request: Request):
    """Post a signed compute job over a file this group has shared."""
    _require_lan_groups(request, local_ui=True)
    from app.group_jobs import submit_job
    try:
        return {"job": submit_job(LAN_GROUPS, group_id, req.fileId,
                                  req.taskCount)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/lan-groups/{group_id}/compute/jobs")
def lan_group_jobs(group_id: str, request: Request):
    """Every job with claim counts plus the effort table — both recomputed
    from the chain on every fetch."""
    _require_lan_groups(request, local_ui=True)
    from app.group_jobs import effort, jobs as list_jobs
    try:
        return {"jobs": list_jobs(LAN_GROUPS, group_id),
                "effort": effort(LAN_GROUPS, group_id)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/lan-groups/{group_id}/compute/effort")
def lan_group_compute_effort(group_id: str, request: Request):
    """Per-worker effort: unique task wins, claims, jobs touched — honest
    arithmetic over the feed, not a payment (nothing is earned here)."""
    _require_lan_groups(request, local_ui=True)
    from app.group_jobs import effort
    try:
        return {"effort": effort(LAN_GROUPS, group_id)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/lan-groups/{group_id}/compute/jobs/{job_id}")
def lan_group_job_status(group_id: str, job_id: str, request: Request):
    _require_lan_groups(request, local_ui=True)
    from app.group_jobs import job_status
    try:
        return {"job": job_status(LAN_GROUPS, group_id, job_id)}
    except ValueError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/compute/claim")
def lan_group_compute_claim(group_id: str, req: LanClaimRequest,
                            request: Request):
    """Ask for work: consent + idle gate, then only tasks over files this
    computer holds a complete verified copy of."""
    _require_lan_groups(request, local_ui=True)
    from app.group_jobs import claim_tasks
    try:
        return {"claim": claim_tasks(LAN_GROUPS, LAN_FILES, group_id,
                                     consent=req.consent,
                                     max_tasks=req.maxTasks)}
    except ValueError as exc:
        message = str(exc)
        if "banned" in message or "removed" in message:
            raise HTTPException(403, message) from exc
        raise HTTPException(400, message) from exc


@app.post("/api/lan-groups/{group_id}/compute/execute")
def lan_group_compute_execute(group_id: str, req: LanExecuteRequest,
                              request: Request):
    """Hash the claimed byte-ranges against this computer's verified copy
    and post the signed result batches."""
    _require_lan_groups(request, local_ui=True)
    from app.group_jobs import execute_tasks
    try:
        return {"result": execute_tasks(LAN_GROUPS, LAN_FILES, group_id,
                                        req.tasks)}
    except ValueError as exc:
        message = str(exc)
        if "banned" in message or "removed" in message:
            raise HTTPException(403, message) from exc
        if "does not have a complete verified copy" in message:
            raise HTTPException(409, message) from exc
        raise HTTPException(400, message) from exc


@app.post("/api/lan-groups/{group_id}/sync")
def lan_group_sync(group_id: str, req: LanSyncRequest, request: Request):
    _require_lan_groups(request, local_ui=True)
    try:
        return LAN_GROUPS.sync_with_peer(group_id, req.peerUrl)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-groups/{group_id}/exchange")
def lan_group_exchange(
    group_id: str,
    req: LanExchangeRequest,
    request: Request,
    auth_time: str = Header(default="", alias="X-CNNbuddy-Time"),
    auth_nonce: str = Header(default="", alias="X-CNNbuddy-Nonce"),
):
    _require_lan_groups()
    try:
        source = request.client.host if request.client else "unknown"
        return LAN_GROUPS.receive_exchange(group_id, req.envelope, auth_time, auth_nonce, source)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.get("/api/lan-training/status")
def lan_training_status(request: Request):
    _require_lan_training(request, local_ui=True)
    return LAN_TRAINING.status()


@app.post("/api/lan-training/sessions")
def lan_training_create(req: LanTrainingCreateRequest, request: Request):
    _require_lan_training(request, local_ui=True)
    try:
        return LAN_TRAINING.create_session(req.coordinatorUrl, req.job,
                                           req.worldSize, req.groupId)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/join")
def lan_training_join(req: LanTrainingInviteRequest, request: Request):
    _require_lan_training(request, local_ui=True)
    try:
        return LAN_TRAINING.join_session(req.inviteCode)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


class LanTrainingMeasureRequest(BaseModel):
    sessionId: str


@app.post("/api/lan-training/measure")
def lan_training_measure(req: LanTrainingMeasureRequest, request: Request):
    """Re-evaluate a finished session's saved weights on the held-out
    split — the numbers a spot-check must compare against. Refuses by
    name when PyTorch, the dataset or the weights file is missing, so an
    unmeasurable checkpoint can only become 'spot-check incomplete'."""
    _require_lan_training(request, local_ui=True)
    try:
        return {"measured": LAN_TRAINING.measure_session(req.sessionId)}
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/consent")
def lan_training_consent(req: LanTrainingConsentRequest, request: Request):
    _require_lan_training(request, local_ui=True)
    try:
        return LAN_TRAINING.worker_consent(req.allow)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/sessions/approve")
def lan_training_approve(req: LanTrainingApproveRequest, request: Request):
    _require_lan_training(request, local_ui=True)
    try:
        return LAN_TRAINING.approve_peer(req.peerId)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/sessions/start")
def lan_training_start(request: Request):
    _require_lan_training(request, local_ui=True)
    try:
        return LAN_TRAINING.start_session()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/sessions/cancel")
def lan_training_cancel(request: Request):
    _require_lan_training(request, local_ui=True)
    LAN_TRAINING.cancel_owner()
    return LAN_TRAINING.status()


@app.post("/api/lan-training/sessions/leave")
def lan_training_leave(request: Request):
    _require_lan_training(request, local_ui=True)
    try:
        return LAN_TRAINING.leave_session()
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/sessions/clear")
def lan_training_clear(request: Request):
    _require_lan_training(request, local_ui=True)
    LAN_TRAINING.clear_finished()
    return LAN_TRAINING.status()


@app.get("/api/lan-training/sessions/{session_id}/model")
def lan_training_download(session_id: str, request: Request):
    _require_lan_training(request, local_ui=True)
    session = LAN_TRAINING._owner
    if not session or session["id"] != session_id or not session.get("model_path") or not os.path.isfile(session["model_path"]):
        raise HTTPException(404, "The shared-training model is not ready on this computer.")
    return FileResponse(session["model_path"], filename=f"cnnbuddy_lan_{session_id[:8]}.pt")


@app.post("/api/lan-training/join/{session_id}")
def lan_training_remote_join(session_id: str, req: LanTrainingEnvelopeRequest, request: Request):
    _require_lan_training()
    try:
        source_ip = request.client.host if request.client else ""
        return LAN_TRAINING.receive_join(session_id, req.envelope, source_ip)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/worker-consent/{session_id}")
def lan_training_remote_consent(session_id: str, req: LanTrainingEnvelopeRequest):
    _require_lan_training()
    try:
        return LAN_TRAINING.receive_worker_consent(session_id, req.envelope)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/control/{session_id}")
def lan_training_remote_control(session_id: str, req: LanTrainingEnvelopeRequest):
    _require_lan_training()
    try:
        return LAN_TRAINING.receive_control(session_id, req.envelope)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/lan-training/worker-status/{session_id}")
def lan_training_remote_status(session_id: str, req: LanTrainingEnvelopeRequest):
    _require_lan_training()
    try:
        return LAN_TRAINING.receive_worker_event(session_id, req.envelope)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc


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


# ── Serve the built frontend (production / easy-install mode) ─────────────────
# When frontend/dist exists (after ./install.sh), the whole app is served by
# this one process on :8000 — no second server, no proxy, no CORS involved.
# In dev mode (vite on :5173) the dist folder may not exist or be stale — the
# vite dev server proxies /api here instead, so nothing conflicts.
_DIST = (
    os.path.join(sys._MEIPASS, "frontend", "dist")
    if getattr(sys, "frozen", False)
    else os.path.normpath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
)
if os.path.isdir(_DIST):
    from fastapi.staticfiles import StaticFiles
    from fastapi.responses import Response as _Response

    class _AppStatic(StaticFiles):
        async def get_response(self, path, scope):  # type: ignore[override]
            # Unknown /api/* must 404 as JSON — never leak the SPA shell for APIs.
            if path == "api" or path.startswith("api/"):
                return _Response('{"detail": "Not Found"}', status_code=404, media_type="application/json")
            return await super().get_response(path, scope)

    app.mount("/", _AppStatic(directory=_DIST, html=True), name="frontend")


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--lan-worker":
        from app.lan_train_worker import run as run_lan_worker
        with open(sys.argv[2], encoding="utf-8") as worker_file:
            worker_config = json.load(worker_file)
        raise SystemExit(run_lan_worker(worker_config))

    import uvicorn
    host = _backend_bind_host()
    port = int(os.environ.get("CNNbuddy_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)

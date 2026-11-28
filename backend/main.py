"""CNNbuddy backend — FastAPI + PyTorch."""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Dict, Any

from app.train import train_stream
from app.export import export_pytorch_code, export_keras_code

app = FastAPI(title="CNNbuddy Backend", version="0.1.0")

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
    return {"status": "ok", "app": "CNNbuddy", "version": "0.1.0"}


@app.get("/api/datasets")
def list_datasets():
    return {
        "datasets": [
            {"id": "mnist", "name": "MNIST", "desc": "Handwritten digits 0-9 (70k images)"},
            {"id": "fashion", "name": "Fashion-MNIST", "desc": "Clothes — shirts, shoes, bags (70k)"},
            {"id": "cifar10", "name": "CIFAR-10", "desc": "Animals & vehicles, color (60k)"},
        ]
    }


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

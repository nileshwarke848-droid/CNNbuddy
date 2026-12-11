"""HTTP wiring for Wave 4's newest routes (adapter gossip, measure,
training groupId). The functions are tested elsewhere — this file pins
the JSON contract: shapes, status codes, and the named refusals the UI
turns into messages.
"""
import os
import sys
import tempfile
from unittest.mock import MagicMock

os.environ.setdefault("CNNBUDDY_DATA_DIR",
                      tempfile.mkdtemp(prefix="cnnbuddy-route-tests-"))
os.environ["CNNBUDDY_LAN_GROUPS"] = "1"
os.environ["CNNBUDDY_LAN_TRAINING"] = "1"


class _NNModule:
    pass


# app.train imports torch at module level; this venv has no torch, so a
# minimal package-shaped stub lets `import main` succeed. The stub is
# PURGED right after the import so every other test (and the measure
# hook's honest "PyTorch is not installed" refusal) still sees the real,
# torch-less environment.
def _stub_torch():
    torch_pkg = MagicMock()
    torch_pkg.__path__ = []
    torch_nn = MagicMock()
    torch_nn.Module = _NNModule
    torch_nn.functional = MagicMock()
    torch_utils = MagicMock()
    torch_utils.__path__ = []
    torch_data = MagicMock()
    torch_data.Dataset = type("Dataset", (), {})
    torch_data.DataLoader = type("DataLoader", (), {})
    torch_utils.data = torch_data
    torch_pkg.nn = torch_nn
    torch_pkg.utils = torch_utils
    torch_pkg.__version__ = "2.5.1"
    sys.modules["torch"] = torch_pkg
    sys.modules["torch.nn"] = torch_nn
    sys.modules["torch.utils"] = torch_utils
    sys.modules["torch.utils.data"] = torch_data
    tv = MagicMock()
    tv.__path__ = []
    tv.datasets = MagicMock()
    tv.transforms = MagicMock()
    sys.modules["torchvision"] = tv
    sys.modules["torchvision.datasets"] = tv.datasets
    sys.modules["torchvision.transforms"] = tv.transforms


_stub_torch()
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from app.lora_gossip import GENESIS  # noqa: E402

for _name in [k for k in sys.modules if k == "torch" or k.startswith("torch.")]:
    del sys.modules[_name]

# loopback client so the local-UI guard accepts requests, exactly like
# the browser served by the app on this machine
client = TestClient(main.app, client=("127.0.0.1", 5173))

ARTIFACT = "a" * 64
MERGED = "1" * 64


def _group(name="Routeland"):
    response = client.post("/api/lan-groups/create", json={"name": name})
    assert response.status_code == 200, response.text
    return response.json()["id"]


def test_adapter_routes_roundtrip_and_refusals():
    gid = _group()
    response = client.post(f"/api/lan-groups/{gid}/adapters", json={
        "parent": GENESIS, "rank": 16, "alpha": 8.0, "steps": 500,
        "weightsHash": ARTIFACT, "metrics": {"loss": 1.2}})
    assert response.status_code == 200, response.text
    assert response.json()["artifact"]["artifactId"]

    response = client.get(f"/api/lan-groups/{gid}/adapters")
    body = response.json()
    assert response.status_code == 200
    assert len(body["artifacts"]) == 1 and len(body["plan"]) == 1

    response = client.post(f"/api/lan-groups/{gid}/adapters", json={
        "parent": ARTIFACT, "rank": 0, "alpha": 8.0, "steps": 1,
        "weightsHash": MERGED})
    assert response.status_code == 400, response.text
    assert "Rank" in response.json()["detail"]

    response = client.post(f"/api/lan-groups/{gid}/adapters/merge", json={
        "round": 0, "outputWeightsHash": MERGED})
    assert response.status_code == 200, response.text
    assert response.json()["merge"]["coverage"] == 1

    body = client.get(f"/api/lan-groups/{gid}/adapters").json()
    assert body["plan"] == [], "consumed plan empties"
    assert len(body["merges"]) == 1

    response = client.post(f"/api/lan-groups/{gid}/adapters/merge", json={
        "round": 0, "outputWeightsHash": MERGED})
    assert response.status_code == 400
    assert "next" in response.json()["detail"], "duplicate names the next round"

    # adapter/merge records never render as chat
    texts = [m["text"] for m in
             client.get(f"/api/lan-groups/{gid}/messages").json()["messages"]]
    assert texts == [], texts

    # unknown group is a 404, not a crash
    response = client.get("/api/lan-groups/" + "f" * 64 + "/adapters")
    assert response.status_code == 404, response.text


def test_training_measure_route_refuses_by_name():
    response = client.post("/api/lan-training/measure",
                           json={"sessionId": "nope"})
    assert response.status_code == 400, response.text
    assert "not found" in response.json()["detail"]


def test_training_session_accepts_group_id(monkeypatch):
    monkeypatch.setattr(main.LAN_TRAINING, "_torch_version",
                        staticmethod(lambda: "2.5.1"))
    response = client.post("/api/lan-training/sessions", json={
        "coordinatorUrl": "http://192.168.7.4:8000",
        "worldSize": 2,
        "groupId": "g" * 64,
        "job": {"dataset": "mnist", "epochs": 1, "batchSize": 32,
                "learningRate": 0.001, "optimizer": "adam",
                "layers": [{"type": "flatten"},
                           {"type": "dense", "params": {"units": 10}}]}})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["groupId"] == "g" * 64, "group id accepted and echoed"
    assert "inviteCode" in body
    # clean up so the manager is not left holding an active session
    client.post("/api/lan-training/sessions/clear")

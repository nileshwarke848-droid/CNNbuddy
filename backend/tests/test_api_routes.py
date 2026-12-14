"""HTTP wiring for Wave 4's newest routes (adapter gossip, measure,
training groupId). The functions are tested elsewhere — this file pins
the JSON contract: shapes, status codes, and the named refusals the UI
turns into messages.
"""
import asyncio
import os
import sys
import tempfile
import urllib.request
from unittest.mock import MagicMock

import pytest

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
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

import main  # noqa: E402
from app.lora_gossip import GENESIS  # noqa: E402

for _name in [k for k in sys.modules if k == "torch" or k.startswith("torch.")]:
    del sys.modules[_name]

# loopback client so the local-UI guard accepts requests, exactly like
# the browser served by the app on this machine
client = TestClient(main.app, client=("127.0.0.1", 5173))
remote_client = TestClient(main.app, client=("192.0.2.23", 5173))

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


def test_agent_local_model_catalog_returns_only_local_ollama_models(monkeypatch):
    monkeypatch.setattr(main, "list_local_ollama_models", lambda base_url: [
        {"name": "tiny:latest", "sizeBytes": 10, "family": "llama",
         "parameterSize": "1B", "quantizationLevel": "Q4_0"}
    ])
    response = client.get("/api/agent/local-models", params={"base_url": "http://localhost:11434"})
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store, private"
    assert response.json()["models"][0]["name"] == "tiny:latest"


def test_agent_local_model_catalog_refuses_remote_servers():
    response = client.get("/api/agent/local-models", params={"base_url": "https://example.com"})
    assert response.status_code == 400, response.text
    assert "localhost" in response.json()["detail"]


def test_agent_cnn_status_requires_current_app_model_provenance(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", str(tmp_path / "model.pt"))
    layers = [{"type": "flatten", "params": {}}, {"type": "dense", "params": {"units": 10}}]

    missing = client.post("/api/agent/cnn-status", json={"dataset": "mnist", "layers": layers})
    assert missing.status_code == 200, missing.text
    assert missing.json()["trained"] is False
    assert "No CNNbuddy model weights" in missing.json()["reason"]

    (tmp_path / "model.pt").write_bytes(b"an arbitrary checkpoint is not accepted")
    arbitrary = client.post("/api/agent/cnn-status", json={"dataset": "mnist", "layers": layers})
    assert arbitrary.status_code == 200, arbitrary.text
    assert arbitrary.json()["trained"] is False
    assert "provenance" in arbitrary.json()["reason"]


def test_agent_cnn_tools_require_local_browser_origin():
    response = remote_client.post("/api/agent/cnn-status", json={
        "dataset": "mnist", "layers": [{"type": "flatten", "params": {}}]
    })
    assert response.status_code == 403, response.text


def test_gguf_preflight_is_local_loopback_only_and_returns_bounded_estimates(monkeypatch):
    monkeypatch.setattr(main, "list_local_ollama_models", lambda base_url: [])
    response = client.get("/api/agent/gguf-preflight", params={
        "size_bytes": 1024, "base_url": "http://localhost:11434"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["ollamaReachable"] is True
    assert body["sizeBytes"] == 1024
    assert body["estimatedRamBytes"] > body["sizeBytes"]
    assert body["requiredDiskBytes"] == body["sizeBytes"] * 3 + 512 * 1024 * 1024
    assert body["freeDiskBytes"] > 0
    assert "GPU/VRAM" in body["estimateNote"]

    remote = remote_client.get("/api/agent/gguf-preflight", params={"size_bytes": 1024})
    assert remote.status_code == 403, remote.text


def test_gguf_import_is_header_checked_and_only_registered_in_local_ollama(monkeypatch):
    from app import gguf_import, model_limits

    monkeypatch.setattr(main, "list_local_ollama_models", lambda base_url: [])
    monkeypatch.setattr(model_limits, "available_ram_bytes", lambda: 8 * 1024 * 1024 * 1024)
    seen = {}

    def fake_import(base_url, file_path, digest, model_name, size_bytes):
        seen["base"] = base_url
        seen["path"] = file_path
        seen["digest"] = digest
        seen["name"] = model_name
        seen["size"] = size_bytes
        return {"modelName": model_name, "sha256": digest,
                "sizeBytes": size_bytes, "status": "success"}

    monkeypatch.setattr(gguf_import, "import_gguf_to_ollama", fake_import)
    raw = (b"GGUF" + (3).to_bytes(4, "little") + (2).to_bytes(8, "little")
           + (3).to_bytes(8, "little") + b"weights")
    response = client.post("/api/agent/gguf-import",
                           data={"base_url": "http://localhost:11434"},
                           files={"file": ("model.gguf", raw, "application/octet-stream")})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["modelName"] == "cnnbuddy-gguf-" + body["sha256"]
    assert body["ggufVersion"] == 3
    assert body["provenance"] == "CNNbuddy local GGUF import"
    assert seen["base"] == "http://localhost:11434"
    assert seen["size"] == len(raw)
    assert not os.path.exists(seen["path"]), "the temporary model copy is removed after Ollama accepts it"

    bad = client.post("/api/agent/gguf-import",
                      data={"base_url": "http://localhost:11434"},
                      files={"file": ("wrong.gguf", b"not a gguf file" * 4, "application/octet-stream")})
    assert bad.status_code == 400, bad.text
    assert "GGUF header" in bad.json()["detail"]

    remote = client.post("/api/agent/gguf-import",
                         data={"base_url": "http://localhost:11434"},
                         files={"file": ("model.gguf", raw, "application/octet-stream")},
                         headers={"Origin": "http://remote.example"})
    assert remote.status_code == 403, remote.text


def test_gguf_import_reports_ollama_disconnection_after_staging_and_cleans_up(monkeypatch, tmp_path):
    from app import model_limits
    from app.local_models import LocalModelCatalogError

    calls = 0

    def models(base_url):
        nonlocal calls
        calls += 1
        if calls == 1:
            return []
        raise LocalModelCatalogError("Ollama stopped during the import.")

    monkeypatch.setattr(main, "list_local_ollama_models", models)
    monkeypatch.setattr(model_limits, "available_ram_bytes", lambda: 8 * 1024 * 1024 * 1024)
    monkeypatch.setattr(main, "data_path", lambda *parts: str(tmp_path.joinpath(*parts)))
    raw = (b"GGUF" + (3).to_bytes(4, "little") + (2).to_bytes(8, "little")
           + (3).to_bytes(8, "little") + b"weights")

    response = client.post("/api/agent/gguf-import",
                           data={"base_url": "http://localhost:11434"},
                           files={"file": ("model.gguf", raw, "application/octet-stream")})

    assert response.status_code == 502, response.text
    assert "Ollama stopped during the import" in response.json()["detail"]
    assert not list(tmp_path.rglob("*.gguf")), "the staged model copy is removed after the Ollama check fails"
    assert not main._GGUF_IMPORT_LOCK.locked()


def test_gguf_import_rejects_a_second_concurrent_import(monkeypatch):
    monkeypatch.setattr(main, "list_local_ollama_models", lambda base_url: [])
    assert main._GGUF_IMPORT_LOCK.acquire(blocking=False)
    try:
        raw = (b"GGUF" + (3).to_bytes(4, "little") + (2).to_bytes(8, "little")
               + (3).to_bytes(8, "little") + b"weights")
        response = client.post("/api/agent/gguf-import",
                               data={"base_url": "http://localhost:11434"},
                               files={"file": ("model.gguf", raw, "application/octet-stream")})
    finally:
        main._GGUF_IMPORT_LOCK.release()
    assert response.status_code == 409, response.text
    assert "already running" in response.json()["detail"]


def test_local_agent_chat_never_falls_back_to_or_accepts_a_remote_server():
    empty_url = client.post("/api/agent/chat", json={
        "model": "llama3.1:8b", "base_url": "", "api_key": "ollama",
        "messages": [{"role": "user", "content": "private"}],
    })
    assert empty_url.status_code == 400, empty_url.text
    assert "will not guess a cloud destination" in empty_url.json()["detail"]

    remote_url = client.post("/api/agent/chat", json={
        "model": "llama3.1:8b", "base_url": "https://models.example.com", "api_key": "ollama",
        "messages": [{"role": "user", "content": "private"}],
    })
    assert remote_url.status_code == 400, remote_url.text
    assert "loopback URL" in remote_url.json()["detail"]


def test_local_agent_chat_uses_direct_loopback_transport(monkeypatch):
    captured = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, limit=-1):
            raw = b'{"choices":[{"message":{"content":"ok"}}]}'
            return raw if limit < 0 else raw[:limit]

    class _Opener:
        def open(self, request, timeout):
            captured["url"] = request.full_url
            captured["timeout"] = timeout
            captured["authorization"] = request.get_header("Authorization")
            return _Response()

    def fake_build_opener(*handlers):
        captured["handlers"] = handlers
        return _Opener()

    monkeypatch.setattr(urllib.request, "build_opener", fake_build_opener)
    response = client.post("/api/agent/chat", json={
        "model": "llama3.1:8b", "base_url": "http://localhost:11434", "api_key": "ollama",
        "messages": [{"role": "user", "content": "private"}],
    })
    assert response.status_code == 200, response.text
    assert response.json()["choices"][0]["message"]["content"] == "ok"
    assert captured["url"] == "http://localhost:11434/v1/chat/completions"
    assert captured["timeout"] == 90
    assert captured["authorization"] is None, "the internal Ollama marker is not a provider API key"
    assert any(isinstance(handler, urllib.request.ProxyHandler) and handler.proxies == {}
               for handler in captured["handlers"]), "loopback prompts must not go through an ambient proxy"


def test_agent_chat_only_forwards_api_keys_to_the_canonical_openai_origin(monkeypatch):
    captured = {}

    class _Response:
        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def read(self, limit=-1):
            raw = b'{"choices":[{"message":{"content":"ok"}}]}'
            return raw if limit < 0 else raw[:limit]

    class _Opener:
        def open(self, request, timeout):
            captured["url"] = request.full_url
            captured["authorization"] = request.get_header("Authorization")
            return _Response()

    monkeypatch.setattr(urllib.request, "build_opener", lambda *_handlers: _Opener())
    response = client.post("/api/agent/chat", json={
        "model": "gpt-4o-mini", "base_url": "HTTPS://API.OPENAI.COM:443/", "api_key": "sk-test",
        "messages": [{"role": "user", "content": "hello"}],
    })
    assert response.status_code == 200, response.text
    assert captured["url"] == "https://api.openai.com/v1/chat/completions"
    assert captured["authorization"] == "Bearer sk-test"


def test_agent_chat_refuses_arbitrary_cloud_and_private_provider_urls(monkeypatch):
    def forbidden_network(*_args, **_kwargs):
        raise AssertionError("an unsupported destination must be refused before any network request")

    monkeypatch.setattr(urllib.request, "build_opener", forbidden_network)
    unsafe_urls = [
        "http://api.openai.com",
        "https://api.openai.com.evil.example",
        "https://api.openai.com:8443",
        "https://api.openai.com/v1",
        "https://user@api.openai.com",
        "https://api.openai.com?target=localhost",
        "https://example.com",
        "http://localhost:8000",
        "http://192.168.1.1",
        "http://169.254.169.254",
        "http://metadata.google.internal",
        "http://[::1]",
    ]
    for base_url in unsafe_urls:
        response = client.post("/api/agent/chat", json={
            "model": "gpt-4o-mini", "base_url": base_url, "api_key": "sk-test",
            "messages": [{"role": "user", "content": "private"}],
        })
        assert response.status_code == 400, f"{base_url}: {response.text}"


def test_cors_allows_only_local_cnn_buddy_ui_origins_and_required_headers():
    local_origin = "http://localhost:5173"
    allowed = client.options("/api/local-vault/projects", headers={
        "Origin": local_origin,
        "Access-Control-Request-Method": "GET",
        "Access-Control-Request-Headers": "x-cnnbuddy-vault-session",
    })
    assert allowed.status_code == 200, allowed.text
    assert allowed.headers.get("access-control-allow-origin") == local_origin
    assert "x-cnnbuddy-vault-session" in allowed.headers.get("access-control-allow-headers", "").lower()
    assert "*" not in allowed.headers.get("access-control-allow-methods", "")
    assert "access-control-allow-credentials" not in allowed.headers

    for origin in ("https://attacker.example", "http://localhost:9000"):
        denied = client.options("/api/local-vault/projects", headers={
            "Origin": origin,
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "x-cnnbuddy-vault-session",
        })
        assert denied.headers.get("access-control-allow-origin") != "*"
        assert denied.headers.get("access-control-allow-origin") != origin


def test_training_route_refuses_path_like_dataset_names():
    response = client.post("/api/train", json={
        "layers": [{"type": "dense", "params": {"units": 2}}],
        "settings": {"dataset": "custom:../../private"},
    })
    assert response.status_code == 200, response.text
    assert "not a safe CNNbuddy dataset ID" in response.text


def test_backend_binds_only_to_loopback_unless_lan_is_opted_in(monkeypatch):
    monkeypatch.delenv("CNNBUDDY_HOST", raising=False)
    monkeypatch.delenv("CNNBUDDY_LAN_GROUPS", raising=False)
    monkeypatch.delenv("CNNBUDDY_LAN_TRAINING", raising=False)
    assert main._backend_bind_host() == "127.0.0.1"

    monkeypatch.setenv("CNNBUDDY_LAN_GROUPS", "1")
    assert main._backend_bind_host() == "0.0.0.0"
    monkeypatch.delenv("CNNBUDDY_LAN_GROUPS")
    monkeypatch.setenv("CNNBUDDY_LAN_TRAINING", "1")
    assert main._backend_bind_host() == "0.0.0.0"

    monkeypatch.setenv("CNNBUDDY_HOST", "127.0.0.2")
    assert main._backend_bind_host() == "127.0.0.2"


def test_local_api_responses_are_never_cached():
    response = client.get("/api/datasets")
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store, private"


def test_nonlocal_clients_cannot_use_local_api_but_authenticated_peer_routes_remain_open():
    for method, path, kwargs in [
        (remote_client.get, "/api/datasets", {}),
        (remote_client.post, "/api/train", {"json": {"layers": [], "settings": {}}}),
        (remote_client.post, "/api/agent/chat", {"json": {"model": "x", "messages": []}}),
    ]:
        response = method(path, **kwargs)
        assert response.status_code == 403, response.text

    # A loopback client does not get to spoof an allowed Origin from a remote site.
    spoofed_origin = TestClient(main.app, client=("127.0.0.1", 5173))
    response = spoofed_origin.post(
        "/api/agent/chat",
        headers={"Origin": "https://attacker.example"},
        json={"model": "x", "messages": []},
    )
    assert response.status_code == 403, response.text

    # Peer endpoints bypass the browser-only gate only so their own crypto/session
    # checks can authenticate a remote computer; malformed payloads still fail.
    group_id = _group("Peer boundary")
    response = remote_client.post(
        f"/api/lan-groups/{group_id}/exchange",
        headers={"X-CNNbuddy-Time": "0", "X-CNNbuddy-Nonce": "nonce-012345678901"},
        json={"envelope": {}},
    )
    assert response.status_code == 400, response.text
    assert response.status_code != 403

    response = remote_client.post(
        f"/api/lan-training/control/{'0' * 32}",
        json={"envelope": {}},
    )
    assert response.status_code == 400, response.text
    assert response.status_code != 403


def test_csv_and_gradcam_have_actual_request_body_caps():
    configured_limits = next(
        middleware.kwargs["limits"]
        for middleware in main.app.user_middleware
        if middleware.cls is main.RequestBodySizeLimitMiddleware
    )
    assert configured_limits[("POST", "/api/datasets/upload-csv")][0] == main.MAX_CSV_REQUEST_BYTES
    assert configured_limits[("POST", "/api/agent/cnn-predict")][0] == main.MAX_LOCAL_IMAGE_REQUEST_BYTES
    assert configured_limits[("POST", "/api/gradcam")][0] == main.MAX_LOCAL_IMAGE_REQUEST_BYTES
    assert main.MAX_CSV_REQUEST_BYTES > main.MAX_CSV_UPLOAD_BYTES
    assert main.MAX_LOCAL_IMAGE_REQUEST_BYTES > main.MAX_LOCAL_IMAGE_UPLOAD_BYTES


def test_csv_upload_reads_only_one_byte_past_its_file_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "CSV_ROOT", str(tmp_path))
    monkeypatch.setattr(main, "MAX_CSV_UPLOAD_BYTES", 4)

    class _Upload:
        filename = "large.csv"

        def __init__(self):
            self.read_sizes = []

        async def read(self, size=-1):
            self.read_sizes.append(size)
            return b"x" * size

        async def close(self):
            return None

    upload = _Upload()
    with pytest.raises(HTTPException) as error:
        asyncio.run(main.upload_csv(upload, "large"))
    assert error.value.status_code == 413
    assert upload.read_sizes == [5]


def test_gradcam_upload_reads_only_one_byte_past_its_file_limit(monkeypatch):
    monkeypatch.setattr(main, "MAX_LOCAL_IMAGE_UPLOAD_BYTES", 4)
    called = []
    monkeypatch.setattr(main, "gradcam", lambda *_args: called.append(True))

    class _Upload:
        def __init__(self):
            self.read_sizes = []
            self.closed = False

        async def read(self, size=-1):
            self.read_sizes.append(size)
            return b"x" * size

        async def close(self):
            self.closed = True

    upload = _Upload()
    with pytest.raises(HTTPException) as error:
        asyncio.run(main.gradcam_endpoint("[]", "mnist", upload))
    assert error.value.status_code == 413
    assert upload.read_sizes == [5]
    assert upload.closed
    assert called == []


def test_invalid_xlsx_upload_preserves_existing_csv(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "CSV_ROOT", str(tmp_path))
    existing = tmp_path / "sales.csv"
    original = "answer,value\nA,1\nB,2\n"
    existing.write_text(original, encoding="utf-8")

    class _Upload:
        filename = "sales.xlsx"

        async def read(self, size=-1):
            return b"not a workbook"

        async def close(self):
            return None

    with pytest.raises(HTTPException) as error:
        asyncio.run(main.upload_csv(_Upload(), "sales"))
    assert error.value.status_code == 400
    assert existing.read_text(encoding="utf-8") == original
    assert sorted(path.name for path in tmp_path.iterdir()) == ["sales.csv"]

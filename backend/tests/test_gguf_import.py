import hashlib
import io
import json
import os
from urllib.request import Request

import pytest

from app.gguf_import import (
    GGUFImportError,
    import_gguf_to_ollama,
    inspect_gguf_header,
    memory_estimate,
    disk_estimate,
    read_gguf_import_records,
    record_gguf_import,
    stage_gguf_upload,
)


def make_gguf(version=3, tensors=2, metadata=3, tail=b"weights"):
    return (b"GGUF" + int(version).to_bytes(4, "little")
            + int(tensors).to_bytes(8, "little")
            + int(metadata).to_bytes(8, "little") + tail)


class _Upload:
    def __init__(self, raw):
        self.file = io.BytesIO(raw)
        self.size = len(raw)


class _Response:
    def __init__(self, raw):
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, limit):
        return self.raw[:limit]


class _OllamaOpener:
    def __init__(self, digest):
        self.digest = digest
        self.requests = []

    def open(self, request, timeout):
        assert timeout == 30 * 60
        assert isinstance(request, Request)
        self.requests.append(request)
        if request.full_url.endswith("/api/blobs/sha256:" + self.digest):
            assert request.get_method() == "POST"
            assert request.get_header("Content-length") == "31"
            assert request.data.read() == b"x" * 31
            return _Response(b"")
        assert request.full_url == "http://localhost:11434/api/create"
        assert request.get_method() == "POST"
        body = json.loads(request.data.decode())
        assert body["model"] == "cnnbuddy-gguf-" + self.digest
        assert body["files"] == {"model.gguf": "sha256:" + self.digest}
        assert body["modelfile"] == "FROM model.gguf"
        assert body["stream"] is False
        return _Response(b'{"status":"success"}')


def test_gguf_header_support_and_preflight_are_bounded():
    info = inspect_gguf_header(make_gguf(), len(make_gguf()))
    assert info == {"version": 3, "tensors": 2, "metadataItems": 3}
    assert memory_estimate(1024 * 1024) == int(1024 * 1024 * 1.25) + 512 * 1024 * 1024
    assert disk_estimate(1024 * 1024) == 3 * 1024 * 1024 + 512 * 1024 * 1024
    for raw, size, message in [
        (b"NOPE" + b"\0" * 20, 24, "not a GGUF"),
        (make_gguf(version=4), len(make_gguf(version=4)), "version 4"),
        (make_gguf(tensors=0), len(make_gguf(tensors=0)), "tensor/metadata"),
    ]:
        with pytest.raises(ValueError, match=message):
            inspect_gguf_header(raw[:24], size)


def test_staging_hashes_and_keeps_only_a_verified_private_file(tmp_path):
    raw = make_gguf()
    staged = stage_gguf_upload(
        _Upload(raw), str(tmp_path), available_bytes=memory_estimate(len(raw)) + 1,
        disk_free_bytes=len(raw) * 2 + 256 * 1024 * 1024,
    )
    assert staged["sizeBytes"] == len(raw)
    assert staged["sha256"]
    assert staged["header"]["version"] == 3
    assert os.path.basename(staged["path"]) == staged["sha256"] + ".gguf"
    assert open(staged["path"], "rb").read() == raw
    if os.name != "nt":
        assert os.stat(tmp_path).st_mode & 0o777 == 0o700


def test_staging_refuses_non_gguf_low_memory_and_low_disk(tmp_path):
    with pytest.raises(ValueError, match="not a GGUF"):
        stage_gguf_upload(_Upload(b"x" * 32), str(tmp_path),
                          available_bytes=10**10, disk_free_bytes=10**10)
    raw = make_gguf()
    with pytest.raises(ValueError, match="memory preflight"):
        stage_gguf_upload(_Upload(raw), str(tmp_path), available_bytes=1,
                          disk_free_bytes=10**10)
    with pytest.raises(ValueError, match="disk space"):
        stage_gguf_upload(_Upload(raw), str(tmp_path), available_bytes=10**10,
                          disk_free_bytes=1)


def test_ollama_import_uses_only_loopback_blob_and_create_apis(tmp_path):
    payload = b"x" * 31
    path = tmp_path / "model.gguf"
    path.write_bytes(payload)
    digest = hashlib.sha256(payload).hexdigest()
    opener = _OllamaOpener(digest)
    result = import_gguf_to_ollama(
        "http://localhost:11434", str(path), digest,
        "cnnbuddy-gguf-" + digest, len(payload), opener=opener,
    )
    assert result == {
        "modelName": "cnnbuddy-gguf-" + digest,
        "sha256": digest, "sizeBytes": len(payload), "status": "success",
    }
    assert len(opener.requests) == 2
    assert all(request.full_url.startswith("http://localhost:11434/") for request in opener.requests)


def test_ollama_import_refuses_remote_servers_before_networking(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"x" * 24)

    class NeverOpen:
        def open(self, *_args, **_kwargs):
            raise AssertionError("unsafe network request attempted")

    with pytest.raises(ValueError, match="localhost"):
        import_gguf_to_ollama("https://example.com", str(path), "a" * 64,
                              "cnnbuddy-gguf-" + "a" * 64, 24,
                              opener=NeverOpen())


def test_import_receipt_is_small_and_does_not_store_filename(tmp_path):
    model_name = "cnnbuddy-gguf-" + "a" * 64
    record_gguf_import(str(tmp_path), model_name, "a" * 64, 100,
                       {"version": 3})
    records = read_gguf_import_records(str(tmp_path))
    assert records[model_name]["source"] == "CNNbuddy local GGUF import"
    assert records[model_name]["sha256"] == "a" * 64
    assert "filename" not in records[model_name]
    assert "path" not in records[model_name]
    assert len(records[model_name]["importedAt"]) > 10
    assert not read_gguf_import_records(str(tmp_path / "missing"))


def test_import_refuses_ollama_unconfirmed_result(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"x" * 31)

    class BadResult:
        def __init__(self):
            self.n = 0

        def open(self, request, timeout):
            self.n += 1
            if self.n == 1:
                return _Response(b"")
            return _Response(b'{"status":"failed"}')

    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(GGUFImportError, match="did not confirm"):
        import_gguf_to_ollama("http://localhost:11434", str(path), digest,
                              "cnnbuddy-gguf-" + digest, 31,
                              opener=BadResult())


def test_ollama_import_refuses_staged_digest_mismatch_before_networking(tmp_path):
    path = tmp_path / "model.gguf"
    path.write_bytes(b"a" * 31)
    digest = hashlib.sha256(b"b" * 31).hexdigest()

    class NeverOpen:
        def open(self, *_args, **_kwargs):
            raise AssertionError("network request must not run for tampered staged bytes")

    with pytest.raises(ValueError, match="SHA-256 integrity check"):
        import_gguf_to_ollama("http://localhost:11434", str(path), digest,
                              "cnnbuddy-gguf-" + digest, 31,
                              opener=NeverOpen())

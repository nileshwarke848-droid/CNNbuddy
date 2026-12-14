"""Bounded local GGUF import into an explicitly selected loopback Ollama server.

No shell command is run. CNNbuddy checks a narrow GGUF header, stages the file
privately, uploads it to Ollama's local content-addressed blob API, and asks
Ollama to create a hash-named model. The GGUF parser/runtime remains Ollama's;
this is not a claim that arbitrary model files are harmless.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

from .local_models import _local_ollama_base

MAX_GGUF_BYTES = 8 * 1024 * 1024 * 1024
# Allow multipart framing and the small base_url form field around one bounded file.
MAX_GGUF_REQUEST_BYTES = MAX_GGUF_BYTES + 1024 * 1024
MAX_GGUF_TENSORS = 10_000_000
MAX_GGUF_METADATA_ITEMS = 100_000
MAX_OLLAMA_CREATE_RESPONSE = 64 * 1024
IMPORT_TIMEOUT_SECONDS = 30 * 60
_CHUNK_BYTES = 1024 * 1024
_HEX_256 = re.compile(r"^[0-9a-f]{64}$")
_MODEL_NAME = re.compile(r"^cnnbuddy-gguf-[0-9a-f]{64}$")


class GGUFImportError(RuntimeError):
    """A local GGUF file could not be imported safely into Ollama."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def inspect_gguf_header(header: bytes, size_bytes: int) -> dict[str, int]:
    """Accept only GGUF v2/v3 with a plausible bounded header and file size."""
    if not isinstance(header, (bytes, bytearray)) or len(header) < 24:
        raise ValueError("This file is too short to be a supported GGUF model.")
    if header[:4] != b"GGUF":
        raise ValueError("This is not a GGUF model file (the required GGUF header is missing).")
    version = int.from_bytes(header[4:8], "little", signed=False)
    tensors = int.from_bytes(header[8:16], "little", signed=False)
    metadata = int.from_bytes(header[16:24], "little", signed=False)
    if version not in {2, 3}:
        raise ValueError(f"GGUF version {version} is unsupported here. CNNbuddy accepts GGUF version 2 or 3; update Ollama/model tooling for newer formats.")
    if not 0 < tensors <= MAX_GGUF_TENSORS or not 0 < metadata <= MAX_GGUF_METADATA_ITEMS:
        raise ValueError("The GGUF header has an empty or out-of-range tensor/metadata count.")
    if type(size_bytes) is not int or size_bytes < 24 or size_bytes > MAX_GGUF_BYTES:
        raise ValueError("GGUF files must be between 24 bytes and 8 GiB for this bounded local import.")
    return {"version": version, "tensors": tensors, "metadataItems": metadata}


def memory_estimate(size_bytes: int) -> int:
    """Rough RAM preflight; does not include a reliable GPU/VRAM estimate."""
    return int(size_bytes * 1.25) + 512 * 1024 * 1024


def disk_estimate(size_bytes: int) -> int:
    """Conservative allowance for upload spool, staged file, Ollama blob and margin."""
    return int(size_bytes) * 3 + 512 * 1024 * 1024


def _response_bytes(response, limit: int = MAX_OLLAMA_CREATE_RESPONSE) -> bytes:
    raw = response.read(limit + 1)
    if len(raw) > limit:
        raise GGUFImportError("Ollama returned an unexpectedly large response; CNNbuddy stopped reading it.")
    return raw


def import_gguf_to_ollama(base_url: str, file_path: str, digest: str,
                          model_name: str, size_bytes: int, *, opener=None) -> dict[str, Any]:
    """Upload one validated GGUF blob and ask loopback Ollama to create a model."""
    if not _HEX_256.fullmatch(str(digest or "")):
        raise ValueError("A verified SHA-256 digest is required for this model import.")
    if not _MODEL_NAME.fullmatch(str(model_name or "")) or model_name != f"cnnbuddy-gguf-{digest}":
        raise ValueError("CNNbuddy model names are generated from the full file digest.")
    base = _local_ollama_base(base_url)
    if not os.path.isfile(file_path) or os.path.getsize(file_path) != size_bytes:
        raise ValueError("The staged GGUF file changed before Ollama received it.")
    if _sha256_path(file_path) != digest:
        raise ValueError("The staged GGUF file failed its SHA-256 integrity check before Ollama received it.")
    client = opener or build_opener(ProxyHandler({}), _NoRedirect())
    blob_url = f"{base}/api/blobs/sha256:{digest}"
    try:
        with open(file_path, "rb") as source:
            request = Request(blob_url, data=source, method="POST", headers={
                "Content-Type": "application/octet-stream",
                "Content-Length": str(size_bytes),
            })
            with client.open(request, timeout=IMPORT_TIMEOUT_SECONDS) as response:
                _response_bytes(response)
    except HTTPError as exc:
        detail = exc.read(400).decode("utf-8", errors="replace")
        raise GGUFImportError(f"Ollama could not accept this GGUF blob (HTTP {exc.code}). Confirm Ollama is current and supports the local blob API. {detail[:240]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise GGUFImportError("CNNbuddy could not upload the GGUF to local Ollama. Check that Ollama is running and has enough disk space.") from exc

    # The model name is content-derived, never user text or a path. Modelfile
    # refers only to the blob supplied in this request; no arbitrary path is
    # interpreted by Ollama.
    body = json.dumps({
        "model": model_name,
        "files": {"model.gguf": f"sha256:{digest}"},
        "modelfile": "FROM model.gguf",
        "stream": False,
    }, separators=(",", ":")).encode("utf-8")
    request = Request(f"{base}/api/create", data=body, method="POST", headers={
        "Content-Type": "application/json", "Accept": "application/json",
    })
    try:
        with client.open(request, timeout=IMPORT_TIMEOUT_SECONDS) as response:
            raw = _response_bytes(response)
    except HTTPError as exc:
        detail = exc.read(400).decode("utf-8", errors="replace")
        raise GGUFImportError(f"Ollama rejected this GGUF model (HTTP {exc.code}). No chat model was selected. {detail[:240]}") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise GGUFImportError("CNNbuddy uploaded the model data, but could not finish the local Ollama import. The blob may remain in Ollama's local cache; no model was selected.") from exc
    try:
        result = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GGUFImportError("Ollama returned an unreadable result after the GGUF upload; confirm its model list before retrying.") from exc
    if not isinstance(result, dict) or str(result.get("status", "")).casefold() not in {"success", "successfully created model"}:
        raise GGUFImportError("Ollama did not confirm that the GGUF model was created. Check Ollama's local model list before retrying.")
    return {"modelName": model_name, "sha256": digest,
            "sizeBytes": size_bytes, "status": "success"}


def stage_gguf_upload(upload, root: str, *, available_bytes: int | None,
                      disk_free_bytes: int | None) -> dict[str, Any]:
    """Copy a browser upload to a private, content-addressed local file."""
    os.makedirs(root, mode=0o700, exist_ok=True)
    size_hint = getattr(upload, "size", None)
    if type(size_hint) is int and (size_hint < 24 or size_hint > MAX_GGUF_BYTES):
        raise ValueError("GGUF files must be between 24 bytes and 8 GiB for this bounded local import.")
    if type(size_hint) is int and disk_free_bytes is not None and disk_free_bytes < size_hint * 2 + 256 * 1024 * 1024:
        raise ValueError("There is not enough free disk space for CNNbuddy's staging copy, Ollama's model blob, and a safety margin.")

    fd, temporary = tempfile.mkstemp(prefix="gguf-incoming-", suffix=".tmp", dir=root)
    digest = hashlib.sha256()
    total = 0
    header = bytearray()
    try:
        with os.fdopen(fd, "wb") as output:
            while True:
                chunk = upload.file.read(_CHUNK_BYTES)
                if not chunk:
                    break
                if len(header) < 24:
                    header.extend(chunk[:24 - len(header)])
                total += len(chunk)
                if total > MAX_GGUF_BYTES:
                    raise ValueError("GGUF files are limited to 8 GiB for this bounded local import.")
                digest.update(chunk)
                output.write(chunk)
            output.flush()
            os.fsync(output.fileno())
        header_info = inspect_gguf_header(bytes(header), total)
        if disk_free_bytes is not None and disk_free_bytes < total * 2 + 256 * 1024 * 1024:
            raise ValueError("There is not enough free disk space for CNNbuddy's staging copy, Ollama's model blob, and a safety margin.")
        required = memory_estimate(total)
        if available_bytes is not None and required > available_bytes:
            raise ValueError("This GGUF model does not fit CNNbuddy's conservative local-memory preflight. The estimate is approximate and does not count usable GPU memory.")
        digest_hex = digest.hexdigest()
        destination = os.path.join(root, f"{digest_hex}.gguf")
        if os.path.exists(destination):
            if os.path.getsize(destination) != total or _sha256_path(destination) != digest_hex:
                raise ValueError("A staged file with this digest failed its integrity check.")
            os.unlink(temporary)
        else:
            os.replace(temporary, destination)
        return {"path": destination, "sha256": digest_hex,
                "sizeBytes": total, "memoryEstimateBytes": required,
                "header": header_info}
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _sha256_path(path: str) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_ollama_base(raw: str | None) -> str:
    """Public wrapper for the strict loopback-only Ollama destination check."""
    return _local_ollama_base(raw)


def record_gguf_import(root: str, model_name: str, digest: str,
                       size_bytes: int, header: dict[str, int]) -> None:
    """Persist a small, local-only import receipt; never stores original filename."""
    if not _MODEL_NAME.fullmatch(model_name) or model_name != f"cnnbuddy-gguf-{digest}":
        raise ValueError("Invalid local GGUF model provenance.")
    os.makedirs(root, mode=0o700, exist_ok=True)
    path = os.path.join(root, "imports.json")
    records: dict[str, Any] = {}
    try:
        if os.path.getsize(path) <= 256 * 1024:
            with open(path, "r", encoding="utf-8") as source:
                loaded = json.load(source)
            if isinstance(loaded, dict):
                records = {key: value for key, value in loaded.items()
                           if isinstance(key, str) and isinstance(value, dict)}
    except (OSError, ValueError, json.JSONDecodeError):
        records = {}
    records[model_name] = {
        "modelName": model_name, "sha256": digest,
        "sizeBytes": int(size_bytes), "ggufVersion": int(header["version"]),
        "importedAt": datetime.now(timezone.utc).isoformat(),
        "source": "CNNbuddy local GGUF import",
    }
    records = dict(list(records.items())[-500:])
    fd, temporary = tempfile.mkstemp(prefix="gguf-imports-", suffix=".tmp", dir=root)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            json.dump(records, out, sort_keys=True, separators=(",", ":"))
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def read_gguf_import_records(root: str) -> dict[str, dict[str, Any]]:
    path = os.path.join(root, "imports.json")
    try:
        if os.path.getsize(path) > 256 * 1024:
            return {}
        with open(path, "r", encoding="utf-8") as source:
            records = json.load(source)
        if not isinstance(records, dict):
            return {}
        result = {}
        for name, value in records.items():
            if (isinstance(value, dict) and _MODEL_NAME.fullmatch(str(name))
                    and value.get("modelName") == name
                    and value.get("sha256") == str(name).removeprefix("cnnbuddy-gguf-")
                    and isinstance(value.get("sizeBytes"), int)
                    and isinstance(value.get("ggufVersion"), int)):
                result[name] = value
        return result
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return {}

"""Read-only discovery for Ollama models on this computer.

The browser UI must never turn this into a generic URL-fetch endpoint. Only
loopback addresses are accepted, redirects are refused, and the response size
and model count are bounded. A model being listed does not imply it has been
reviewed or that it will fit in the available RAM/VRAM.
"""
from __future__ import annotations

import json
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener

MAX_RESPONSE_BYTES = 1_048_576
MAX_MODELS = 500
REQUEST_TIMEOUT_SECONDS = 3
_ALLOWED_HOSTS = {"localhost", "127.0.0.1", "::1"}


class LocalModelCatalogError(RuntimeError):
    """A local Ollama endpoint could not provide a safe model list."""


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Do not route a loopback model-list request through an ambient HTTP(S) proxy.
_OPENER = build_opener(ProxyHandler({}), _NoRedirect())


def _local_ollama_base(base_url: str | None) -> str:
    raw = "http://localhost:11434" if base_url is None else str(base_url).strip()
    if not raw:
        raise ValueError("Enter a local Ollama address, such as http://localhost:11434.")
    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").casefold()
        # Accessing .port validates the port syntax and range.
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Enter a valid local Ollama address, such as http://localhost:11434.") from exc
    if (parsed.scheme not in {"http", "https"} or host not in _ALLOWED_HOSTS
            or parsed.username is not None or parsed.password is not None
            or parsed.path not in {"", "/"} or parsed.query or parsed.fragment):
        raise ValueError("Model discovery is limited to Ollama running on this computer (localhost, 127.0.0.1, or ::1).")
    authority = parsed.netloc
    if port is not None and not authority:
        raise ValueError("Enter a valid local Ollama address.")
    return f"{parsed.scheme}://{authority}"


def _clean_model(item: Any) -> dict[str, Any] | None:
    if not isinstance(item, dict):
        return None
    name = item.get("name")
    if not isinstance(name, str) or not name.strip() or len(name) > 200:
        return None
    details = item.get("details") if isinstance(item.get("details"), dict) else {}
    size = item.get("size")
    if type(size) is not int or size < 0:
        size = None
    return {
        "name": name.strip(),
        "sizeBytes": size,
        "family": str(details.get("family", ""))[:80],
        "parameterSize": str(details.get("parameter_size", ""))[:40],
        "quantizationLevel": str(details.get("quantization_level", ""))[:40],
    }


def list_local_ollama_models(base_url: str | None = None, *, opener=None) -> list[dict[str, Any]]:
    """Return Ollama's installed model names/metadata from a loopback server only."""
    base = _local_ollama_base(base_url)
    request = Request(f"{base}/api/tags", headers={"Accept": "application/json"}, method="GET")
    try:
        with (opener or _OPENER).open(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except HTTPError as exc:
        raise LocalModelCatalogError(f"The local Ollama server returned HTTP {exc.code} for its model list.") from exc
    except (URLError, TimeoutError, OSError) as exc:
        raise LocalModelCatalogError("Could not reach Ollama at that local address. Start Ollama, then refresh the model list.") from exc
    if len(raw) > MAX_RESPONSE_BYTES:
        raise LocalModelCatalogError("Ollama returned an unexpectedly large model list; refusing to load it.")
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LocalModelCatalogError("Ollama returned a model list that was not valid JSON.") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("models"), list):
        raise LocalModelCatalogError("That local server did not return an Ollama model list.")
    models = []
    for item in payload["models"][:MAX_MODELS]:
        cleaned = _clean_model(item)
        if cleaned:
            models.append(cleaned)
    models.sort(key=lambda model: model["name"].casefold())
    return models

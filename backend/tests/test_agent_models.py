import json
from urllib.error import URLError

import pytest

from app.local_models import LocalModelCatalogError, list_local_ollama_models


class _Response:
    def __init__(self, raw):
        self.raw = raw

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _limit):
        return self.raw


class _Opener:
    def __init__(self, raw=None, error=None):
        self.raw = raw
        self.error = error
        self.url = None

    def open(self, request, timeout):
        self.url = request.full_url
        assert timeout == 3
        if self.error:
            raise self.error
        return _Response(self.raw)


def test_lists_and_sorts_only_safe_ollama_model_metadata():
    opener = _Opener(json.dumps({"models": [
        {"name": "zeta:latest", "size": 10, "details": {"family": "llama", "parameter_size": "8B", "quantization_level": "Q4_K_M"}},
        {"name": "alpha:latest", "size": 20, "details": {"family": "qwen"}},
        {"name": "", "size": 0},
    ]}).encode())

    result = list_local_ollama_models("http://localhost:11434/", opener=opener)

    assert opener.url == "http://localhost:11434/api/tags"
    assert [model["name"] for model in result] == ["alpha:latest", "zeta:latest"]
    assert result[1] == {
        "name": "zeta:latest", "sizeBytes": 10, "family": "llama",
        "parameterSize": "8B", "quantizationLevel": "Q4_K_M",
    }


@pytest.mark.parametrize("address", [
    "https://example.com",
    "http://192.168.1.4:11434",
    "http://localhost.evil.example:11434",
    "http://user:password@localhost:11434",
    "http://localhost:11434/api/tags?override=1",
    "file:///tmp/model",
    "",
])
def test_rejects_non_loopback_or_ambiguous_model_servers(address):
    opener = _Opener()
    with pytest.raises(ValueError, match="localhost"):
        list_local_ollama_models(address, opener=opener)
    assert opener.url is None, "unsafe addresses must be refused before any request"


def test_ollama_network_error_is_plain_and_actionable():
    with pytest.raises(LocalModelCatalogError, match="Start Ollama"):
        list_local_ollama_models(opener=_Opener(error=URLError("connection refused")))


def test_ollama_response_size_is_bounded():
    raw = b" " * (1_048_577)
    with pytest.raises(LocalModelCatalogError, match="large model list"):
        list_local_ollama_models(opener=_Opener(raw=raw))

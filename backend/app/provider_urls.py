"""Strict URL policy for My Agent's outbound provider requests.

Only the providers the desktop currently exposes are accepted: OpenAI over
HTTPS, and an Ollama server on loopback. In particular, this is not a generic
HTTP proxy and cannot be pointed at a LAN host, cloud metadata service, or
arbitrary OpenAI-compatible endpoint.
"""
from __future__ import annotations

from urllib.parse import urlsplit


_LOCAL_OLLAMA_HOSTS = {"localhost", "127.0.0.1", "::1"}
_OPENAI_BASE_URL = "https://api.openai.com"


def validate_agent_provider_base_url(raw_base_url: str | None, *, local_provider: bool) -> str:
    """Validate and normalize a My Agent chat destination before networking."""
    raw = (raw_base_url or "").strip()
    if not raw:
        raise ValueError("Enter an AI server URL. CNNbuddy will not guess a cloud destination for a local model.")
    if any(character.isspace() or ord(character) < 0x20 or ord(character) == 0x7F for character in raw):
        raise ValueError("Enter a valid http:// or https:// AI server URL without whitespace.")

    try:
        parsed = urlsplit(raw)
        host = (parsed.hostname or "").casefold()
        port = parsed.port  # Access validates the port syntax and range.
    except ValueError as exc:
        raise ValueError("Enter a valid http:// or https:// AI server URL.") from exc

    if (parsed.scheme.casefold() not in {"http", "https"} or not host or not parsed.netloc
            or parsed.username is not None or parsed.password is not None
            or parsed.query or parsed.fragment):
        raise ValueError("Enter a valid http:// or https:// AI server URL without credentials, query, or fragment.")

    if local_provider:
        if host not in _LOCAL_OLLAMA_HOSTS or parsed.path not in {"", "/"}:
            raise ValueError("The local Ollama provider must use a loopback URL such as http://localhost:11434.")
        # Keep the explicitly chosen local port, but discard harmless casing or
        # trailing-slash variations. Requests to this URL bypass ambient proxies.
        return f"{parsed.scheme.casefold()}://{parsed.netloc}"

    # The UI currently offers OpenAI as its only remote provider. Requiring its
    # exact HTTPS origin protects the user's API key and avoids turning this
    # local endpoint into a general-purpose SSRF proxy.
    if (parsed.scheme.casefold() != "https" or host != "api.openai.com"
            or port not in {None, 443} or parsed.path not in {"", "/"}):
        raise ValueError(
            "Only OpenAI (https://api.openai.com) is supported as a cloud provider. "
            "Custom provider URLs are disabled to protect your key and local network."
        )
    return _OPENAI_BASE_URL

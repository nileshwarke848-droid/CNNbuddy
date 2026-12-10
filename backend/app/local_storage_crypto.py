"""Small authenticated local-file encryption helper for CNNbuddy state files.

Windows stores the random data key with the current Windows user's DPAPI. Other
platforms use a separate owner-only (0600) key file and require OS account security.
This protects saved state at rest, but is not a substitute for a protected account,
full-disk encryption, or a separately managed recovery key.
"""
from __future__ import annotations

import ctypes
import json
import os
import secrets
import tempfile
from ctypes import wintypes
from typing import Any

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_MAGIC = "cnnbuddy.encrypted-local-state.v1"


class _DataBlob(ctypes.Structure):
    _fields_ = [("cbData", wintypes.DWORD), ("pbData", ctypes.POINTER(ctypes.c_ubyte))]


def _dpapi(data: bytes, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise RuntimeError("Windows DPAPI was requested outside Windows.")
    source_buf = (ctypes.c_ubyte * len(data)).from_buffer_copy(data)
    source = _DataBlob(len(data), ctypes.cast(source_buf, ctypes.POINTER(ctypes.c_ubyte)))
    result = _DataBlob()
    crypt32 = ctypes.windll.crypt32
    if decrypt:
        ok = crypt32.CryptUnprotectData(ctypes.byref(source), None, None, None, None, 0, ctypes.byref(result))
    else:
        description = ctypes.c_wchar_p("CNNbuddy local state key")
        ok = crypt32.CryptProtectData(ctypes.byref(source), description, None, None, None, 0x1, ctypes.byref(result))
    if not ok:
        raise OSError("Windows could not protect or unlock CNNbuddy's local state key.")
    try:
        return ctypes.string_at(result.pbData, result.cbData)
    finally:
        ctypes.windll.kernel32.LocalFree(result.pbData)


def _atomic_write(path: str, value: bytes) -> None:
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".cnnbuddy-state-", suffix=".tmp", dir=folder)
    try:
        if os.name != "nt":
            os.chmod(temp, 0o600)
        with os.fdopen(fd, "wb") as stream:
            stream.write(value)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        if os.name != "nt":
            os.chmod(path, 0o600)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


def load_or_create_key(state_path: str) -> bytes:
    key_path = state_path + ".key"
    if os.path.isfile(key_path):
        with open(key_path, "rb") as stream:
            stored = stream.read(16_384)
        key = _dpapi(stored, decrypt=True) if os.name == "nt" else stored
        if len(key) != 32:
            raise ValueError("CNNbuddy's local encryption key is damaged. Keep a backup of the state file and key file before repair.")
        return key
    if os.path.isfile(state_path):
        try:
            with open(state_path, "r", encoding="utf-8") as stream:
                existing = json.load(stream)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            existing = None
        if isinstance(existing, dict) and existing.get("format") == _MAGIC:
            raise ValueError("CNNbuddy's encrypted local-state key is missing. The app will not overwrite this file.")
    key = secrets.token_bytes(32)
    _atomic_write(key_path, _dpapi(key, decrypt=False) if os.name == "nt" else key)
    return key


def is_envelope(value: Any) -> bool:
    """True when a parsed JSON object is an envelope written by save_json."""
    return isinstance(value, dict) and value.get("format") == _MAGIC


def save_json(path: str, value: Any, key: bytes, *, purpose: str) -> None:
    nonce = secrets.token_bytes(12)
    aad = f"CNNbuddy:{purpose}:v1".encode()
    ciphertext = AESGCM(key).encrypt(nonce, json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(), aad)
    envelope = json.dumps({"format": _MAGIC, "purpose": purpose,
                           "data": (nonce + ciphertext).hex()}, separators=(",", ":")).encode()
    _atomic_write(path, envelope)


def load_json(path: str, key: bytes, *, purpose: str) -> dict[str, Any]:
    try:
        with open(path, "r", encoding="utf-8") as stream:
            envelope = json.load(stream)
        if not isinstance(envelope, dict) or envelope.get("format") != _MAGIC or envelope.get("purpose") != purpose:
            raise ValueError("CNNbuddy's local encrypted file has an unsupported format.")
        raw = bytes.fromhex(str(envelope.get("data", "")))
        clear = AESGCM(key).decrypt(raw[:12], raw[12:], f"CNNbuddy:{purpose}:v1".encode())
        result = json.loads(clear.decode("utf-8"))
        if not isinstance(result, dict):
            raise ValueError("CNNbuddy's local encrypted state is not a valid object.")
        return result
    except InvalidTag as exc:
        raise ValueError("CNNbuddy could not decrypt this saved local state. The file may be damaged or the key may not match; it was left unchanged.") from exc

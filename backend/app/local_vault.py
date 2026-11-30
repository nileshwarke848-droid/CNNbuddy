"""Password-unlocked, locally encrypted project vault. No network/cloud dependency."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import secrets
import tempfile
import threading
import time
from datetime import datetime, timezone
from typing import Any

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

FORMAT_VERSION = 1
MAX_VAULT_BYTES = 25 * 1024 * 1024
MAX_PROJECT_BYTES = 2 * 1024 * 1024
MAX_PROJECTS = 100
SESSION_TTL_SECONDS = 15 * 60
_AAD = b"CNNbuddy local project vault v1"
_PROJECT_ID = re.compile(r"^[A-Za-z0-9_-]{1,80}$")


class VaultError(Exception):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_vault_path() -> str:
    """Use the per-user app-data directory; allow an explicit path for portable installs/tests."""
    override = os.environ.get("CNNBUDDY_LOCAL_VAULT_PATH")
    if override:
        return os.path.abspath(os.path.expanduser(override))
    if os.name == "nt":
        root = os.environ.get("APPDATA") or os.path.join(os.path.expanduser("~"), "AppData", "Roaming")
        return os.path.join(root, "CNNbuddy", ".local-vault.json")
    if __import__("sys").platform == "darwin":
        root = os.path.join(os.path.expanduser("~"), "Library", "Application Support", "CNNbuddy")
    else:
        root = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
        root = os.path.join(root, "CNNbuddy")
    return os.path.join(root, ".local-vault.json")


def _derive_key(password: str, salt: bytes) -> bytes:
    return Scrypt(salt=salt, length=32, n=2**15, r=8, p=1).derive(password.encode("utf-8"))


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii")


def _unb64(value: Any, expected: int | None = None, max_bytes: int = MAX_VAULT_BYTES) -> bytes:
    if not isinstance(value, str) or len(value) > (max_bytes * 2):
        raise ValueError("invalid encrypted vault")
    decoded = base64.urlsafe_b64decode(value.encode("ascii"))
    if (expected is not None and len(decoded) != expected) or len(decoded) > max_bytes:
        raise ValueError("invalid encrypted vault")
    return decoded


def _validate_project(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise VaultError("Project backup must be a JSON object.")
    name = value.get("projectName")
    layers = value.get("layers")
    settings = value.get("settings")
    if not isinstance(name, str) or not name.strip() or len(name) > 120:
        raise VaultError("Project name must contain 1–120 characters.")
    if not isinstance(layers, list) or len(layers) > 500:
        raise VaultError("Project layers must be a list of at most 500 entries.")
    if not isinstance(settings, dict):
        raise VaultError("Project settings must be an object.")
    try:
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
    except (TypeError, ValueError, OverflowError) as exc:
        raise VaultError("Project backup contains unsupported JSON values.") from exc
    if len(raw) > MAX_PROJECT_BYTES:
        raise VaultError("Each project backup must be 2 MB or smaller.", 413)
    # Round-trip to detach caller-owned mutable structures and enforce JSON-only data.
    return json.loads(raw.decode("utf-8"))


class LocalVault:
    """Single local profile and encrypted project snapshots, with an in-memory unlock session."""

    def __init__(self, path: str | None = None, clock=time.monotonic):
        self.path = path or default_vault_path()
        self._clock = clock
        self._lock = threading.RLock()
        self._key: bytes | None = None
        self._salt: bytes | None = None
        self._session_hash: bytes | None = None
        self._expires = 0.0
        self._profile: dict[str, Any] | None = None
        self._unlock_failures = 0
        self._blocked_until = 0.0

    def status(self) -> dict[str, Any]:
        with self._lock:
            self._expire_if_needed()
            return {"initialized": os.path.isfile(self.path), "unlocked": self._key is not None, "vaultFile": self.path}

    def shutdown(self) -> None:
        with self._lock:
            self._clear_session()

    def setup(self, username: str, password: str) -> dict[str, Any]:
        with self._lock:
            if os.path.lexists(self.path):
                raise VaultError("A local vault already exists on this computer.", 409)
            name = str(username or "").strip()
            if not name or len(name) > 64:
                raise VaultError("Choose a local profile name from 1–64 characters.")
            self._check_password(password)
            salt = secrets.token_bytes(16)
            key = _derive_key(password, salt)
            profile = {"username": name, "createdAt": _now(), "projects": {}}
            self._write_envelope(profile, key, salt)
            return self._begin_session(key, salt, profile)

    def unlock(self, password: str) -> dict[str, Any]:
        with self._lock:
            if self._clock() < self._blocked_until:
                raise VaultError("Too many unlock attempts. Wait one minute before trying again.", 429)
            self._check_password(password)
            envelope = self._read_envelope()
            try:
                salt = _unb64(envelope.get("salt"), 16)
                nonce = _unb64(envelope.get("nonce"), 12)
                ciphertext = _unb64(envelope.get("ciphertext"), max_bytes=MAX_VAULT_BYTES)
                key = _derive_key(password, salt)
                clear = AESGCM(key).decrypt(nonce, ciphertext, _AAD)
                profile = json.loads(clear.decode("utf-8"))
                self._validate_profile(profile)
            except Exception as exc:
                # Wrong password and damaged ciphertext intentionally have the same response.
                self._unlock_failures += 1
                if self._unlock_failures >= 5:
                    self._unlock_failures = 0
                    self._blocked_until = self._clock() + 60
                raise VaultError("Could not unlock this local vault. Check the password or restore a known-good encrypted backup.", 401) from exc
            self._unlock_failures = 0
            self._blocked_until = 0.0
            return self._begin_session(key, salt, profile)

    def lock(self, token: str | None = None) -> None:
        with self._lock:
            self._authorize(token)
            self._clear_session()

    def list_projects(self, token: str | None) -> list[dict[str, Any]]:
        with self._lock:
            profile = self._authorize(token)
            projects = profile["projects"]
            return sorted((self._summary(key, item) for key, item in projects.items()), key=lambda item: item["updatedAt"], reverse=True)

    def get_project(self, token: str | None, project_id: str) -> dict[str, Any]:
        with self._lock:
            profile = self._authorize(token)
            item = profile["projects"].get(self._valid_id(project_id))
            if not item:
                raise VaultError("That project backup was not found.", 404)
            return {"id": project_id, **item}

    def save_project(self, token: str | None, project_id: str, project: Any) -> dict[str, Any]:
        with self._lock:
            profile = self._authorize(token)
            project_id = self._valid_id(project_id)
            clean = _validate_project(project)
            projects = profile["projects"]
            if project_id not in projects and len(projects) >= MAX_PROJECTS:
                raise VaultError(f"This local vault can hold at most {MAX_PROJECTS} projects.", 413)
            previous = projects.get(project_id)
            projects[project_id] = {
                "project": clean,
                "createdAt": previous["createdAt"] if previous else _now(),
                "updatedAt": _now(),
            }
            try:
                self._persist()
            except Exception:
                if previous is None:
                    projects.pop(project_id, None)
                else:
                    projects[project_id] = previous
                raise
            return self._summary(project_id, projects[project_id])

    def delete_project(self, token: str | None, project_id: str) -> None:
        with self._lock:
            profile = self._authorize(token)
            project_id = self._valid_id(project_id)
            if project_id not in profile["projects"]:
                raise VaultError("That project backup was not found.", 404)
            removed = profile["projects"].pop(project_id)
            try:
                self._persist()
            except Exception:
                profile["projects"][project_id] = removed
                raise

    @staticmethod
    def _summary(project_id: str, item: dict[str, Any]) -> dict[str, Any]:
        project = item["project"]
        return {"id": project_id, "projectName": project["projectName"], "createdAt": item["createdAt"], "updatedAt": item["updatedAt"]}

    @staticmethod
    def _valid_id(project_id: str) -> str:
        if not isinstance(project_id, str) or not _PROJECT_ID.fullmatch(project_id):
            raise VaultError("Project ID has an invalid format.")
        return project_id

    @staticmethod
    def _check_password(password: str) -> None:
        if not isinstance(password, str) or len(password) < 12 or len(password) > 1024:
            raise VaultError("Use a local vault password or passphrase with at least 12 characters.")

    def _begin_session(self, key: bytes, salt: bytes, profile: dict[str, Any]) -> dict[str, Any]:
        token = secrets.token_urlsafe(32)
        self._key = key
        self._salt = salt
        self._profile = profile
        self._session_hash = hashlib.sha256(token.encode("ascii")).digest()
        self._expires = self._clock() + SESSION_TTL_SECONDS
        return {"sessionToken": token, "username": profile["username"], "expiresIn": SESSION_TTL_SECONDS}

    def _authorize(self, token: str | None) -> dict[str, Any]:
        self._expire_if_needed()
        if self._key is None or self._session_hash is None or not isinstance(token, str) or len(token) > 256:
            raise VaultError("Unlock the local vault first.", 401)
        actual = hashlib.sha256(token.encode("utf-8")).digest()
        import hmac
        if not hmac.compare_digest(actual, self._session_hash):
            raise VaultError("Unlock the local vault first.", 401)
        self._expires = self._clock() + SESSION_TTL_SECONDS
        assert self._profile is not None
        return self._profile

    def _expire_if_needed(self) -> None:
        if self._key is not None and self._clock() >= self._expires:
            self._clear_session()

    def _clear_session(self) -> None:
        self._key = None
        self._salt = None
        self._profile = None
        self._session_hash = None
        self._expires = 0.0

    def _read_envelope(self) -> dict[str, Any]:
        try:
            if os.path.islink(self.path):
                raise ValueError("vault path is a symlink")
            if os.path.getsize(self.path) > MAX_VAULT_BYTES:
                raise ValueError("vault too large")
            with open(self.path, "r", encoding="utf-8") as stream:
                envelope = json.load(stream)
            if not isinstance(envelope, dict) or envelope.get("version") != FORMAT_VERSION:
                raise ValueError("unsupported vault version")
            return envelope
        except Exception as exc:
            raise VaultError("The local vault file is missing or damaged.", 400) from exc

    def _validate_profile(self, profile: Any) -> None:
        if (not isinstance(profile, dict) or not isinstance(profile.get("username"), str)
                or not isinstance(profile.get("createdAt"), str) or not isinstance(profile.get("projects"), dict)
                or len(profile["projects"]) > MAX_PROJECTS):
            raise ValueError("invalid profile")
        for project_id, item in profile["projects"].items():
            self._valid_id(project_id)
            if not isinstance(item, dict) or not isinstance(item.get("createdAt"), str) or not isinstance(item.get("updatedAt"), str):
                raise ValueError("invalid project record")
            item["project"] = _validate_project(item.get("project"))

    def _persist(self) -> None:
        assert self._key is not None and self._profile is not None
        assert self._salt is not None
        envelope = self._encrypt(self._profile, self._key, self._salt)
        raw = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_VAULT_BYTES:
            raise VaultError("The encrypted local vault reached its 25 MB limit. Delete older project backups.", 413)
        self._atomic_write(raw)

    def _write_envelope(self, profile: dict[str, Any], key: bytes, salt: bytes) -> None:
        envelope = self._encrypt(profile, key, salt)
        raw = json.dumps(envelope, separators=(",", ":")).encode("utf-8")
        if len(raw) > MAX_VAULT_BYTES:
            raise VaultError("The local vault is too large.", 413)
        self._atomic_write(raw)

    @staticmethod
    def _encrypt(profile: dict[str, Any], key: bytes, salt: bytes) -> dict[str, Any]:
        # Salt stays stable for this profile; every write gets a fresh AES-GCM nonce.
        nonce = secrets.token_bytes(12)
        clear = json.dumps(profile, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode("utf-8")
        ciphertext = AESGCM(key).encrypt(nonce, clear, _AAD)
        return {"version": FORMAT_VERSION, "salt": _b64(salt), "nonce": _b64(nonce), "ciphertext": _b64(ciphertext)}

    def _atomic_write(self, raw: bytes) -> None:
        directory = os.path.dirname(self.path)
        os.makedirs(directory, mode=0o700, exist_ok=True)
        try:
            os.chmod(directory, 0o700)
        except OSError:
            pass
        if os.path.lexists(self.path) and os.path.islink(self.path):
            raise VaultError("Refusing to overwrite a vault symlink.", 400)
        fd, temporary = tempfile.mkstemp(prefix=".vault-", suffix=".tmp", dir=directory)
        try:
            try:
                os.fchmod(fd, 0o600)
            except OSError:
                pass
            with os.fdopen(fd, "wb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        finally:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass

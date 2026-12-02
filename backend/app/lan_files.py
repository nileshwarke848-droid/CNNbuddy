"""Bounded, content-addressed file attachments for signed CNNbuddy LAN feeds.

The group feed signs the attachment manifest; file bytes are chunked, encrypted at
rest with the local node identity, and encrypted in transit by the group exchange.
This is a LAN prototype, not internet-scale storage or a public blockchain.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import tempfile
import uuid
import secrets
import time
import shutil
import urllib.error
import urllib.request
from typing import Any, BinaryIO, Iterator
from urllib.parse import quote

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

FILE_PREFIX = "[[CNNBUDDY_FILE_V1]]"
# 1 MiB keeps base64+AES-GCM chunk envelopes comfortably under the 2 MiB peer-request cap.
CHUNK_SIZE = 1024 * 1024
MAX_FILE_BYTES = 128 * 1024 * 1024
MAX_FILE_CHUNKS = MAX_FILE_BYTES // CHUNK_SIZE
MAX_GROUP_FILES = 100
MAX_GROUP_FILE_BYTES = 512 * 1024 * 1024
MAX_FILENAME_CHARS = 160


def _manifest_body(value: dict[str, Any]) -> str:
    return FILE_PREFIX + json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def parse_manifest_body(body: str) -> dict[str, Any] | None:
    if not isinstance(body, str) or not body.startswith(FILE_PREFIX):
        return None
    try:
        value = json.loads(body[len(FILE_PREFIX):])
        if not isinstance(value, dict) or set(value) != {"fileId", "name", "size", "chunkSize", "chunks"}:
            return None
        file_id = value["fileId"]
        name = value["name"]
        size, chunk_size, chunks = int(value["size"]), int(value["chunkSize"]), int(value["chunks"])
        if (not isinstance(file_id, str) or not re.fullmatch(r"[0-9a-f]{64}", file_id)
                or not isinstance(name, str) or not name or len(name) > MAX_FILENAME_CHARS
                or name in {".", ".."} or "/" in name or "\\" in name
                or not 0 <= size <= MAX_FILE_BYTES or chunk_size != CHUNK_SIZE
                or chunks != (size + CHUNK_SIZE - 1) // CHUNK_SIZE or chunks > MAX_FILE_CHUNKS):
            return None
        return {"fileId": file_id, "name": name, "size": size, "chunkSize": chunk_size, "chunks": chunks}
    except (TypeError, ValueError, OverflowError, json.JSONDecodeError):
        return None


class LanFileStore:
    def __init__(self, root: str):
        self.root = os.path.abspath(root)
        os.makedirs(self.root, exist_ok=True)

    @staticmethod
    def _group_path(group_id: str) -> str:
        return str(uuid.UUID(str(group_id)))

    def _manifest_map(self, groups, group_id: str) -> dict[str, dict[str, Any]]:
        group = groups._get_group(group_id)
        found: dict[str, dict[str, Any]] = {}
        for chain in group["feed"].chains.values():
            for entry in chain:
                manifest = parse_manifest_body(entry.body)
                if manifest:
                    found.setdefault(manifest["fileId"], {**manifest, "author": entry.author_id(), "timestamp": entry.timestamp})
        return found

    def _file_dir(self, group_id: str, file_id: str) -> str:
        if not re.fullmatch(r"[0-9a-f]{64}", file_id):
            raise ValueError("That file identifier is not valid.")
        return os.path.join(self.root, self._group_path(group_id), file_id)

    @staticmethod
    def _local_key(groups, group_id: str) -> bytes:
        raw = groups._private_key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
                                               serialization.NoEncryption())
        return HKDF(algorithm=hashes.SHA256(), length=32, salt=uuid.UUID(str(group_id)).bytes,
                    info=b"CNNbuddy local LAN attachment at-rest key v1").derive(raw)

    @staticmethod
    def _aad(group_id: str, file_id: str, index: int, count: int) -> bytes:
        return json.dumps([str(uuid.UUID(str(group_id))), file_id, index, count], separators=(",", ":")).encode()

    def _write_chunk(self, groups, group_id: str, manifest: dict[str, Any], index: int, data: bytes) -> None:
        count = manifest["chunks"]
        if not 0 <= index < count:
            raise ValueError("The attachment chunk number is outside this file.")
        expected = min(CHUNK_SIZE, manifest["size"] - index * CHUNK_SIZE)
        if len(data) != expected:
            raise ValueError("The attachment chunk size does not match its signed manifest.")
        directory = self._file_dir(group_id, manifest["fileId"])
        os.makedirs(directory, exist_ok=True)
        nonce = os.urandom(12)
        encrypted = nonce + AESGCM(self._local_key(groups, group_id)).encrypt(
            nonce, data, self._aad(group_id, manifest["fileId"], index, count))
        final_path = os.path.join(directory, f"{index:06d}.chunk")
        fd, temp_path = tempfile.mkstemp(prefix="chunk-", suffix=".tmp", dir=directory)
        try:
            with os.fdopen(fd, "wb") as out:
                out.write(encrypted); out.flush(); os.fsync(out.fileno())
            os.replace(temp_path, final_path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def _read_chunk(self, groups, group_id: str, manifest: dict[str, Any], index: int) -> bytes:
        if not 0 <= index < manifest["chunks"]:
            raise ValueError("The attachment chunk number is outside this file.")
        path = os.path.join(self._file_dir(group_id, manifest["fileId"]), f"{index:06d}.chunk")
        try:
            with open(path, "rb") as source:
                value = source.read(CHUNK_SIZE + 64)
            if len(value) < 28:
                raise ValueError
            raw = AESGCM(self._local_key(groups, group_id)).decrypt(
                value[:12], value[12:], self._aad(group_id, manifest["fileId"], index, manifest["chunks"]))
            expected = min(CHUNK_SIZE, manifest["size"] - index * CHUNK_SIZE)
            if len(raw) != expected:
                raise ValueError
            return raw
        except (OSError, ValueError, InvalidTag) as exc:
            raise ValueError("This computer does not have a valid copy of that file chunk.") from exc

    def _complete(self, groups, group_id: str, manifest: dict[str, Any]) -> bool:
        digest = hashlib.sha256()
        size = 0
        try:
            for index in range(manifest["chunks"]):
                data = self._read_chunk(groups, group_id, manifest, index)
                digest.update(data); size += len(data)
            return size == manifest["size"] and digest.hexdigest() == manifest["fileId"]
        except ValueError:
            return manifest["size"] == 0 and manifest["fileId"] == hashlib.sha256(b"").hexdigest()

    def list_files(self, groups, group_id: str) -> list[dict[str, Any]]:
        with groups._lock:
            manifests = self._manifest_map(groups, group_id)
            result = []
            for manifest in manifests.values():
                result.append({**manifest, "complete": self._complete(groups, group_id, manifest)})
            return sorted(result, key=lambda item: (item["timestamp"], item["fileId"]))

    def share_file(self, groups, group_id: str, original_name: str, source: BinaryIO) -> dict[str, Any]:
        safe_name = os.path.basename(str(original_name or "shared-file").replace("\\", "/")).strip()
        safe_name = "".join(ch if ch >= " " and ch != "\x7f" else " " for ch in safe_name).strip()[:MAX_FILENAME_CHARS]
        if not safe_name or safe_name in {".", ".."}:
            raise ValueError("Choose a file with a normal filename.")
        os.makedirs(self.root, exist_ok=True)
        fd, staged_path = tempfile.mkstemp(prefix="incoming-", suffix=".tmp", dir=self.root)
        digest = hashlib.sha256(); total = 0
        try:
            with os.fdopen(fd, "wb") as staged:
                while True:
                    chunk = source.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_FILE_BYTES:
                        raise ValueError("LAN group file sharing is limited to 128 MB per file.")
                    digest.update(chunk); staged.write(chunk)
                staged.flush(); os.fsync(staged.fileno())
            file_id = digest.hexdigest()
            chunks = (total + CHUNK_SIZE - 1) // CHUNK_SIZE
            manifest = {"fileId": file_id, "name": safe_name, "size": total,
                        "chunkSize": CHUNK_SIZE, "chunks": chunks}
            body = _manifest_body(manifest)
            from .lan_groups import MAX_MESSAGE_CHARS
            if len(body) > MAX_MESSAGE_CHARS:
                raise ValueError("That filename makes its signed file receipt too long.")
            with groups._lock:
                group = groups._get_group(group_id)
                if groups.peer_id in group.get("revoked_peers", []):
                    raise ValueError("This computer was removed from the group and cannot share files.")
                known = self._manifest_map(groups, group_id)
                if file_id not in known:
                    if len(known) >= MAX_GROUP_FILES:
                        raise ValueError(f"A group can share at most {MAX_GROUP_FILES} files.")
                    if sum(item["size"] for item in known.values()) + total > MAX_GROUP_FILE_BYTES:
                        raise ValueError("This group has reached its 512 MB shared-file storage limit.")
                if file_id not in known or not self._complete(groups, group_id, known[file_id]):
                    with open(staged_path, "rb") as staged:
                        for index in range(chunks):
                            self._write_chunk(groups, group_id, manifest, index, staged.read(CHUNK_SIZE))
                if file_id not in known:
                    group["feed"].append(groups._public_key_hex(), groups._private_key, body)
                    groups._save()
            return {**manifest, "author": groups.peer_id, "complete": True}
        finally:
            if os.path.exists(staged_path):
                os.unlink(staged_path)

    def _chunk_inventory(self, groups, group_id: str) -> dict[str, list[int]]:
        with groups._lock:
            manifests = self._manifest_map(groups, group_id)
            return {
                file_id: [index for index in range(manifest["chunks"])
                          if self._has_valid_chunk(groups, group_id, manifest, index)]
                for file_id, manifest in manifests.items()
            }

    def _has_valid_chunk(self, groups, group_id: str, manifest: dict[str, Any], index: int) -> bool:
        try:
            self._read_chunk(groups, group_id, manifest, index)
            return True
        except ValueError:
            return False

    def inventory(self, groups, group_id: str) -> dict[str, list[int]]:
        return self._chunk_inventory(groups, group_id)

    def accept_chunk(self, groups, group_id: str, file_id: str, index: int, encoded: str) -> bool:
        if type(index) is not int:
            raise ValueError("The attachment chunk number is not a valid integer.")
        with groups._lock:
            manifests = self._manifest_map(groups, group_id)
            manifest = manifests.get(file_id)
            if not manifest:
                raise ValueError("Sync the signed group messages before requesting their files.")
            if len(manifests) > MAX_GROUP_FILES or sum(item["size"] for item in manifests.values()) > MAX_GROUP_FILE_BYTES:
                raise ValueError("This group exceeds its shared-file safety quota; no more chunks will be stored.")
            try:
                chunk = base64.b64decode(encoded, validate=True)
            except (ValueError, TypeError) as exc:
                raise ValueError("The attachment data was not valid encoded bytes.") from exc
            expected = min(CHUNK_SIZE, manifest["size"] - int(index) * CHUNK_SIZE) if 0 <= int(index) < manifest["chunks"] else -1
            if expected < 0 or len(chunk) != expected:
                raise ValueError("The attachment chunk does not match the signed file receipt.")
            self._write_chunk(groups, group_id, manifest, int(index), chunk)
            directory = self._file_dir(group_id, file_id)
            present = sum(name.endswith(".chunk") for name in os.listdir(directory)) if os.path.isdir(directory) else 0
            if manifest["chunks"] == 0 or present >= manifest["chunks"]:
                if not self._complete(groups, group_id, manifest):
                    shutil.rmtree(directory, ignore_errors=True)
                    raise ValueError("The downloaded file failed its signed SHA-256 check; its partial chunks were removed.")
                return True
            return False

    def get_chunk(self, groups, group_id: str, file_id: str, index: int) -> bytes:
        if type(index) is not int:
            raise ValueError("The attachment chunk number is not a valid integer.")
        with groups._lock:
            manifest = self._manifest_map(groups, group_id).get(file_id)
            if not manifest:
                raise ValueError("That file is not listed in the verified group feed.")
            return self._read_chunk(groups, group_id, manifest, int(index))

    def iter_file(self, groups, group_id: str, file_id: str) -> Iterator[bytes]:
        with groups._lock:
            manifest = self._manifest_map(groups, group_id).get(file_id)
            if not manifest or not self._complete(groups, group_id, manifest):
                raise ValueError("This computer does not have a complete verified copy of that shared file.")
            for index in range(manifest["chunks"]):
                yield self._read_chunk(groups, group_id, manifest, index)

    def download_headers(self, groups, group_id: str, file_id: str) -> tuple[str, int]:
        with groups._lock:
            manifest = self._manifest_map(groups, group_id).get(file_id)
            if not manifest or not self._complete(groups, group_id, manifest):
                raise ValueError("This computer does not have a complete verified copy of that shared file.")
            return quote(manifest["name"], safe=""), manifest["size"]

    @staticmethod
    def _request_peer(base: str, groups, group_id: str, payload: dict[str, Any]) -> dict[str, Any]:
        from .lan_groups import _decrypt_payload, _encrypt_payload, _peer_urlopen
        with groups._lock:
            group = groups._get_group(group_id)
            key = group["key"]
        timestamp, nonce = str(int(time.time())), secrets.token_urlsafe(24)
        envelope = _encrypt_payload(group_id, key, timestamp, nonce, "file-request", payload)
        request = urllib.request.Request(
            base + f"/api/lan-groups/{group_id}/files/exchange",
            data=json.dumps({"envelope": envelope}, separators=(",", ":")).encode(),
            headers={"Content-Type": "application/json", "X-CNNbuddy-Time": timestamp, "X-CNNbuddy-Nonce": nonce},
            method="POST")
        try:
            with _peer_urlopen(request, timeout=20) as response:
                raw = response.read(2_097_153)
            if len(raw) > 2_097_152:
                raise ValueError("The other computer returned an oversized file-sharing response.")
            result = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read(4096).decode("utf-8")).get("detail")
            except Exception:
                detail = None
            raise ValueError(str(detail or "The other computer refused the file-sharing request.")) from exc
        except (OSError, urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("Could not reach that peer for file sharing. Check its address, TLS certificate (for HTTPS), firewall/router, and whether its backend is online.") from exc
        with groups._lock:
            group = groups._get_group(group_id)
            key = group["key"]
        decoded = _decrypt_payload(group_id, key, result.get("time", ""), nonce, "file-response", result.get("envelope"))
        if not isinstance(decoded, dict):
            raise ValueError("The other computer returned an invalid file-sharing response.")
        return decoded

    def sync_with_peer(self, groups, group_id: str, peer_url: str) -> dict[str, int]:
        base = groups._validate_peer_url(peer_url)
        remote = self._request_peer(base, groups, group_id, {"action": "inventory"})
        remote_files = remote.get("files", {})
        if not isinstance(remote_files, dict):
            raise ValueError("The other computer returned an invalid file inventory.")
        remote_chunks = {str(file_id): {int(i) for i in indexes if isinstance(i, int) and i >= 0}
                         for file_id, indexes in remote_files.items() if isinstance(indexes, list)}
        with groups._lock:
            manifests = self._manifest_map(groups, group_id)
            local_chunks = self._chunk_inventory(groups, group_id)
        sent = received = 0
        sent_files: set[str] = set()
        received_files: set[str] = set()
        for file_id, available in local_chunks.items():
            manifest = manifests[file_id]
            for index in available:
                if index in remote_chunks.get(file_id, set()):
                    continue
                chunk = self.get_chunk(groups, group_id, file_id, index)
                acknowledgement = self._request_peer(base, groups, group_id, {
                    "action": "put", "fileId": file_id, "index": index,
                    "data": base64.b64encode(chunk).decode("ascii"),
                })
                if acknowledgement.get("accepted") is not True:
                    raise ValueError("The other computer did not confirm receipt of this file chunk; retry the sync.")
                sent += 1; sent_files.add(file_id)
        for file_id, remote_available in remote_chunks.items():
            manifest = manifests.get(file_id)
            if not manifest:
                continue
            have = set(local_chunks.get(file_id, []))
            for index in sorted(remote_available - have):
                if index >= manifest["chunks"]:
                    continue
                payload = self._request_peer(base, groups, group_id, {"action": "get", "fileId": file_id, "index": index})
                self.accept_chunk(groups, group_id, file_id, index, payload.get("data", ""))
                received += 1; received_files.add(file_id)
        return {"filesSent": len(sent_files), "filesReceived": len(received_files),
                "chunksSent": sent, "chunksReceived": received}

    def receive_exchange(self, groups, group_id: str, envelope: Any, timestamp: str, nonce: str, source: str) -> dict[str, Any]:
        from .lan_groups import _decrypt_payload, _encrypt_payload, _peer_urlopen
        with groups._lock:
            group = groups._get_group(group_id)
            groups._verify_fresh(timestamp, nonce)
            groups._check_rate(group_id, source, "file-sync", 600)
            request = _decrypt_payload(group_id, group["key"], timestamp, nonce, "file-request", envelope)
            groups._remember_nonce(group_id, nonce)
            action = request.get("action") if isinstance(request, dict) else None
            if action == "inventory":
                response_payload = {"files": self.inventory(groups, group_id)}
            elif action == "put":
                complete = self.accept_chunk(groups, group_id, str(request.get("fileId", "")), request.get("index", -1), request.get("data", ""))
                response_payload = {"accepted": True, "complete": complete}
            elif action == "get":
                chunk = self.get_chunk(groups, group_id, str(request.get("fileId", "")), request.get("index", -1))
                response_payload = {"data": base64.b64encode(chunk).decode("ascii")}
            else:
                raise ValueError("That file-sharing action is not supported.")
            return {"time": timestamp, "envelope": _encrypt_payload(
                group_id, group["key"], timestamp, nonce, "file-response", response_payload)}


from .paths import data_path
FILE_STORE = LanFileStore(data_path("lan_group_files"))

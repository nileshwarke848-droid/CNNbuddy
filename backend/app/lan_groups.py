"""Opt-in, home-network feed sharing for CNNbuddy.

This is a small LAN feature, not a public peer-to-peer network. Users exchange
an invite code and sync signed, append-only message feeds over a trusted private
network. Message payloads are encrypted in transit; local key files are not.
"""
from __future__ import annotations

import base64
import copy
import hashlib
import hmac
import ipaddress
import json
import os
import secrets
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from typing import Any

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .p2p import FeedEntry, FeedStore, generate_node_keypair, node_id

DATA_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "lan_groups.json"))
MAX_GROUPS = 20
MAX_GROUP_PEERS = 30
MAX_ACTIONS_PER_MINUTE = 30
MAX_MESSAGE_CHARS = 2000
MAX_FEED_ENTRIES = 2000
MAX_REQUEST_BYTES = 2_097_152
AUTH_WINDOW_SECONDS = 120
DISCOVERY_PORT = 39572
DISCOVERY_MAGIC = "CNNBUDDY-LAN-DISCOVER-v1"


def is_local_browser_request(client_ip: str, origin: str | None) -> bool:
    """Only allow local UI origins to use group-management endpoints."""
    try:
        if not ipaddress.ip_address(client_ip.split("%", 1)[0]).is_loopback:
            return False
    except ValueError:
        return False
    if not origin:
        return True
    try:
        parsed = urllib.parse.urlsplit(origin)
        allowed_ports = {None, 80, 443, 5173, 5174, 8000, 8080}
        is_local = parsed.hostname in {"localhost", "127.0.0.1", "::1"}
        return parsed.scheme in {"http", "https"} and is_local and parsed.port in allowed_ports
    except (TypeError, ValueError):
        return False


def _canonical(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _aead_key(group_id: str, key_hex: str) -> bytes:
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=uuid.UUID(group_id).bytes,
                info=b"CNNbuddy LAN group message sync v1").derive(bytes.fromhex(key_hex))


def _aad(group_id: str, timestamp: str, nonce: str, purpose: str) -> bytes:
    return _canonical({"group": group_id, "time": timestamp, "nonce": nonce, "purpose": purpose, "version": 1})


def _encrypt_payload(group_id: str, key_hex: str, timestamp: str, nonce: str, purpose: str, payload: Any) -> dict[str, str]:
    iv = os.urandom(12)
    ciphertext = AESGCM(_aead_key(group_id, key_hex)).encrypt(iv, _canonical(payload), _aad(group_id, timestamp, nonce, purpose))
    return {"ciphertext": base64.b64encode(iv + ciphertext).decode("ascii")}


def _decrypt_payload(group_id: str, key_hex: str, timestamp: str, nonce: str, purpose: str, envelope: Any) -> Any:
    if not isinstance(envelope, dict) or not isinstance(envelope.get("ciphertext"), str):
        raise ValueError("The other computer sent an invalid encrypted message.")
    try:
        raw = base64.b64decode(envelope["ciphertext"], validate=True)
        if len(raw) < 28 or len(raw) > MAX_REQUEST_BYTES + 64:
            raise ValueError
        clear = AESGCM(_aead_key(group_id, key_hex)).decrypt(raw[:12], raw[12:], _aad(group_id, timestamp, nonce, purpose))
        return json.loads(clear.decode("utf-8"))
    except (ValueError, InvalidTag, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Could not unlock the sync. The invite code may not match, or the message may have been changed.") from exc


def _entry_dict(entry: FeedEntry) -> dict[str, Any]:
    return {**entry.payload(), "sig": entry.sig}


def _entry_from(value: Any) -> FeedEntry:
    if not isinstance(value, dict):
        raise ValueError("A shared message was not in the expected format.")
    try:
        entry = FeedEntry(author_pub=str(value["author_pub"]), seq=int(value["seq"]),
                          prev_hash=str(value["prev_hash"]), body=str(value["body"]),
                          timestamp=float(value["timestamp"]), sig=str(value["sig"]))
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("A shared message was missing valid fields.") from exc
    if len(entry.body) > MAX_MESSAGE_CHARS or entry.seq < 0:
        raise ValueError("A shared message was too long or had an invalid position.")
    return entry


def _decode_invite(code: str) -> dict[str, Any]:
    if not isinstance(code, str) or len(code) > 20_000:
        raise ValueError("That invite code is not valid.")
    try:
        raw = base64.urlsafe_b64decode(code.strip() + "=" * (-len(code.strip()) % 4))
        invite = json.loads(raw.decode("utf-8"))
        version = int(invite["version"])
        group_id = str(uuid.UUID(invite["group_id"]))
        name = str(invite["name"]).strip()
        key = bytes.fromhex(invite["key"])
        generation = int(invite.get("generation", 1))
    except Exception as exc:
        raise ValueError("That invite code is not valid. Copy the whole code and try again.") from exc
    if len(name) > 50 or len(key) != 32 or generation < 1:
        raise ValueError("That invite code is not valid. Ask the group owner for a fresh code.")
    if version == 1:
        return {"version": 1, "group_id": group_id, "name": name, "key": key.hex(), "generation": 1, "owner_pub": None, "revoked_peers": []}
    if version != 2:
        raise ValueError("This invite code version is not supported. Update CNNbuddy and ask for a new code.")
    try:
        owner_pub_hex = str(invite["owner_pub"])
        owner_pub = bytes.fromhex(owner_pub_hex)
        signature = bytes.fromhex(str(invite["signature"]))
        revoked_peers = invite.get("revoked_peers", [])
        if len(owner_pub) != 32 or len(signature) != 64 or not isinstance(revoked_peers, list):
            raise ValueError
        if any(not isinstance(peer, str) or len(peer) != 64 for peer in revoked_peers):
            raise ValueError
        fields = {"version": 2, "group_id": group_id, "name": name, "key": key.hex(),
                  "generation": generation, "owner_pub": owner_pub_hex,
                  "revoked_peers": sorted(set(revoked_peers))}
        Ed25519PublicKey.from_public_bytes(owner_pub).verify(signature, _canonical(fields))
    except (KeyError, TypeError, ValueError, InvalidSignature) as exc:
        raise ValueError("That invite code is invalid or its owner signature does not match.") from exc
    return fields


def _invite_code(group_id: str, name: str, key_hex: str, generation: int,
                 owner_key: Ed25519PrivateKey, revoked_peers: list[str] | None = None) -> str:
    owner_pub = owner_key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()
    fields = {"version": 2, "group_id": group_id, "name": name, "key": key_hex,
              "generation": generation, "owner_pub": owner_pub,
              "revoked_peers": sorted(set(revoked_peers or []))}
    invite = {**fields, "signature": owner_key.sign(_canonical(fields)).hex()}
    return base64.urlsafe_b64encode(_canonical(invite)).decode("ascii").rstrip("=")


class LanGroupStore:
    """Persistent local identity and signed message feeds for joined LAN groups."""
    def __init__(self, path: str = DATA_PATH, discovery_port: int = DISCOVERY_PORT):
        self.path = os.path.abspath(path)
        self.discovery_port = int(discovery_port)
        self._lock = threading.RLock()
        self._seen_nonces: dict[tuple[str, str], float] = {}
        self._action_times: dict[tuple[str, str, str], list[float]] = {}
        self._discovery_stop = threading.Event()
        self._discovery_ready = threading.Event()
        self._discovery_thread: threading.Thread | None = None
        self._private_key: Ed25519PrivateKey
        self._groups: dict[str, dict[str, Any]] = {}
        self._load()

    @property
    def peer_id(self) -> str:
        return node_id(self._public_key_hex())

    @property
    def discovery_listening(self) -> bool:
        return bool(self._discovery_thread and self._discovery_thread.is_alive())

    def start_discovery(self) -> None:
        with self._lock:
            if self.discovery_listening:
                return
            self._discovery_stop.clear(); self._discovery_ready.clear()
            self._discovery_thread = threading.Thread(target=self._discovery_listener, name="cnnbuddy-lan-discovery", daemon=True)
            self._discovery_thread.start()
        self._discovery_ready.wait(timeout=0.5)

    def stop_discovery(self) -> None:
        self._discovery_stop.set()
        thread = self._discovery_thread
        if thread and thread.is_alive():
            thread.join(timeout=1)

    def _discovery_listener(self, bind_host: str = "0.0.0.0") -> None:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((bind_host, self.discovery_port)); sock.settimeout(0.25)
            self._discovery_ready.set()
            while not self._discovery_stop.is_set():
                try:
                    data, address = sock.recvfrom(4096)
                    request = json.loads(data.decode("utf-8"))
                    if request.get("magic") != DISCOVERY_MAGIC or not isinstance(request.get("nonce"), str):
                        continue
                    ip = ipaddress.ip_address(address[0])
                    if not (ip.is_private or ip.is_loopback or ip.is_link_local):
                        continue
                    reply = {"magic": DISCOVERY_MAGIC, "nonce": request["nonce"], "peerId": self.peer_id, "port": 8000}
                    sock.sendto(_canonical(reply), address)
                except (socket.timeout, OSError, ValueError, TypeError, json.JSONDecodeError):
                    continue
        except OSError:
            self._discovery_ready.set()
        finally:
            sock.close()

    def discover_peers(self, timeout: float = 1.5, target_host: str = "255.255.255.255") -> list[dict[str, str]]:
        nonce = secrets.token_urlsafe(24)
        request = _canonical({"magic": DISCOVERY_MAGIC, "nonce": nonce})
        found: dict[str, dict[str, str]] = {}
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1); sock.bind(("0.0.0.0", 0)); sock.settimeout(0.1)
            sock.sendto(request, (target_host, self.discovery_port))
            deadline = time.monotonic() + max(0.1, min(float(timeout), 4.0))
            while time.monotonic() < deadline:
                try:
                    raw, source = sock.recvfrom(4096)
                    response = json.loads(raw.decode("utf-8")); address = ipaddress.ip_address(source[0])
                    peer_id = response.get("peerId"); port = int(response.get("port", 0))
                    if response.get("magic") != DISCOVERY_MAGIC or response.get("nonce") != nonce:
                        continue
                    if not isinstance(peer_id, str) or len(peer_id) != 64 or peer_id == self.peer_id:
                        continue
                    if not (address.is_private or address.is_loopback or address.is_link_local) or not 1 <= port <= 65535:
                        continue
                    found[peer_id] = {"peerId": peer_id, "address": source[0], "peerUrl": f"http://{source[0]}:{port}"}
                except (socket.timeout, OSError, ValueError, TypeError, json.JSONDecodeError):
                    continue
        finally:
            sock.close()
        return list(found.values())

    def _load(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        if os.path.isfile(self.path):
            with open(self.path, "r", encoding="utf-8") as file:
                saved = json.load(file)
        else:
            saved = {}
        raw_key = bytes.fromhex(saved.get("private_key", "")) if saved.get("private_key") else b""
        if raw_key and len(raw_key) != 32:
            raise ValueError("Saved LAN identity is damaged; back up then remove lan_groups.json to reset it.")
        self._private_key = Ed25519PrivateKey.from_private_bytes(raw_key) if raw_key else generate_node_keypair()[0]
        for gid, item in saved.get("groups", {}).items():
            try:
                feed = FeedStore()
                for value in item.get("entries", []):
                    feed.apply([_entry_from(value)])
                owner_raw = bytes.fromhex(item["owner_private_key"]) if item.get("owner_private_key") else None
                self._groups[str(uuid.UUID(gid))] = {
                    "id": str(uuid.UUID(gid)), "name": str(item["name"]), "key": str(item["key"]),
                    "generation": int(item.get("generation", 1)), "owner_key": Ed25519PrivateKey.from_private_bytes(owner_raw) if owner_raw else None,
                    "owner_pub": item.get("owner_pub"), "revoked_peers": list(item.get("revoked_peers", [])), "feed": feed,
                }
            except (ValueError, KeyError, TypeError):
                continue
        if not os.path.exists(self.path):
            self._save()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        groups: dict[str, Any] = {}
        for gid, group in self._groups.items():
            owner_raw = group["owner_key"].private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()).hex() if group.get("owner_key") else None
            groups[gid] = {"name": group["name"], "key": group["key"], "generation": group.get("generation", 1),
                           "owner_private_key": owner_raw, "owner_pub": group.get("owner_pub"),
                           "revoked_peers": list(group.get("revoked_peers", [])),
                           "entries": [_entry_dict(entry) for chain in group["feed"].chains.values() for entry in chain]}
        value = {"private_key": self._private_key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()).hex(), "groups": groups}
        fd, temp_path = tempfile.mkstemp(prefix="lan-groups-", suffix=".tmp", dir=os.path.dirname(self.path))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as file:
                json.dump(value, file, ensure_ascii=False, separators=(",", ":")); file.flush(); os.fsync(file.fileno())
            os.replace(temp_path, self.path)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    def list_groups(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._group_summary(gid, group) for gid, group in self._groups.items()]

    def _group_summary(self, gid: str, group: dict[str, Any]) -> dict[str, Any]:
        message_list = self.messages(gid)
        members = {self.peer_id}
        members.update(message["author"] for message in message_list)
        return {"id": gid, "name": group["name"], "peerId": self.peer_id,
                "generation": group.get("generation", 1), "isOwner": group.get("owner_key") is not None,
                "ownerSupported": group.get("owner_pub") is not None,
                "members": sorted(members), "revokedPeers": sorted(group.get("revoked_peers", [])),
                "messageCount": len(message_list), "lastMessage": message_list[-1]["text"] if message_list else ""}

    def create_group(self, name: str) -> dict[str, str]:
        name = str(name).strip()
        if not name or len(name) > 50:
            raise ValueError("Choose a group name from 1 to 50 characters.")
        with self._lock:
            if len(self._groups) >= MAX_GROUPS:
                raise ValueError("This computer can join up to 20 LAN groups.")
            gid = str(uuid.uuid4()); key_hex = secrets.token_hex(32); owner_key = self._private_key
            group = {"id": gid, "name": name, "key": key_hex, "generation": 1, "owner_key": owner_key,
                     "owner_pub": self._public_key_hex(), "revoked_peers": [], "feed": FeedStore()}
            self._groups[gid] = group; self._save()
            return {"id": gid, "name": name, "inviteCode": _invite_code(gid, name, key_hex, 1, owner_key), "peerId": self.peer_id, "ownerSupported": True}

    def join_group(self, invite_code: str) -> dict[str, Any]:
        invite = _decode_invite(invite_code); gid = invite["group_id"]
        with self._lock:
            existing = self._groups.get(gid)
            if existing:
                if invite["generation"] < existing.get("generation", 1):
                    raise ValueError("That invite is older than this computer's current group key.")
                if invite["generation"] > existing.get("generation", 1):
                    existing["key"] = invite["key"]; existing["generation"] = invite["generation"]
                    existing["revoked_peers"] = list(invite.get("revoked_peers", [])); existing["name"] = invite["name"]
                    existing["owner_pub"] = invite.get("owner_pub"); self._save()
                return {"id": gid, "name": existing["name"], "peerId": self.peer_id,
                        "updated": invite["generation"] > 1, "ownerSupported": existing.get("owner_key") is not None}
            if len(self._groups) >= MAX_GROUPS:
                raise ValueError("This computer can join up to 20 LAN groups.")
            self._groups[gid] = {"id": gid, "name": invite["name"], "key": invite["key"],
                                 "generation": invite["generation"], "owner_key": None,
                                 "owner_pub": invite.get("owner_pub"), "revoked_peers": list(invite.get("revoked_peers", [])),
                                 "feed": FeedStore()}
            self._save()
            return {"id": gid, "name": invite["name"], "peerId": self.peer_id,
                    "updated": False, "ownerSupported": invite.get("owner_pub") is not None}

    def _new_group_invite(self, group: dict[str, Any]) -> str:
        if not group.get("owner_key"):
            raise ValueError("Older groups must be recreated by the owner to enable member controls.")
        return _invite_code(group["id"], group["name"], group["key"], group["generation"], group["owner_key"], group.get("revoked_peers", []))

    def rotate_invite(self, group_id: str) -> dict[str, Any]:
        with self._lock:
            group = self._get_group(group_id)
            if not group.get("owner_key"):
                raise ValueError("Older groups must be recreated by the owner to enable member controls.")
            group["key"] = secrets.token_hex(32)
            group["generation"] += 1
            self._save()
            code = self._new_group_invite(group)
            return {"id": group_id, "name": group["name"], "inviteCode": code, "generation": group["generation"]}

    def remove_member(self, group_id: str, peer_id: str) -> dict[str, Any]:
        with self._lock:
            group = self._get_group(group_id)
            if not group.get("owner_key"):
                raise ValueError("Older groups must be recreated by the owner to enable member controls.")
            if not isinstance(peer_id, str) or len(peer_id) != 64:
                raise ValueError("Choose a valid known group member.")
            if peer_id == self.peer_id:
                raise ValueError("The group owner cannot remove this computer.")
            known = {node_id(author) for author in group["feed"].chains}
            if peer_id not in known or peer_id in group["revoked_peers"]:
                raise ValueError("That member is not currently known in this group.")
            group["revoked_peers"] = sorted(set(group["revoked_peers"]) | {peer_id})
            group["key"] = secrets.token_hex(32); group["generation"] += 1
            for author in list(group["feed"].chains):
                if node_id(author) == peer_id:
                    del group["feed"].chains[author]
            self._save()
            return {"inviteCode": self._new_group_invite(group), "removedPeerId": peer_id,
                    "generation": group["generation"], "name": group["name"]}

    def messages(self, group_id: str) -> list[dict[str, Any]]:
        with self._lock:
            group = self._get_group(group_id)
            messages = []
            revoked = set(group.get("revoked_peers", []))
            for chain in group["feed"].chains.values():
                for entry in chain:
                    author = entry.author_id()
                    if author not in revoked:
                        messages.append({"author": author, "mine": author == self.peer_id,
                                         "text": entry.body, "timestamp": entry.timestamp, "seq": entry.seq})
            return sorted(messages, key=lambda item: (item["timestamp"], item["author"], item["seq"]))

    def post_message(self, group_id: str, text: str) -> dict[str, Any]:
        text = str(text)
        if not text.strip() or len(text) > MAX_MESSAGE_CHARS:
            raise ValueError(f"Messages must contain 1–{MAX_MESSAGE_CHARS} characters.")
        with self._lock:
            group = self._get_group(group_id)
            if self.peer_id in group.get("revoked_peers", []):
                raise ValueError("This computer was removed from the group and cannot post messages.")
            self._check_rate(group_id, self.peer_id, "message", 60)
            entry = group["feed"].append(self._public_key_hex(), self._private_key, text)
            self._save()
            return {"author": self.peer_id, "mine": True, "text": entry.body, "timestamp": entry.timestamp, "seq": entry.seq}

    def _public_key_hex(self) -> str:
        return self._private_key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw).hex()

    def _get_group(self, group_id: str) -> dict[str, Any]:
        try:
            return self._groups[str(uuid.UUID(str(group_id)))]
        except (KeyError, ValueError, TypeError) as exc:
            raise ValueError("That LAN group was not found on this computer.") from exc

    @staticmethod
    def _verify_fresh(timestamp: str, nonce: str) -> None:
        try:
            when = int(timestamp)
        except (TypeError, ValueError) as exc:
            raise ValueError("The sync request timestamp is invalid.") from exc
        if abs(int(time.time()) - when) > AUTH_WINDOW_SECONDS:
            raise ValueError("This sync request has expired. Try syncing again.")
        if not isinstance(nonce, str) or not 16 <= len(nonce) <= 128:
            raise ValueError("The sync request nonce is invalid.")

    def _remember_nonce(self, group_id: str, nonce: str) -> None:
        now = time.time()
        self._seen_nonces = {key: when for key, when in self._seen_nonces.items() if now - when < AUTH_WINDOW_SECONDS * 2}
        key = (group_id, nonce)
        if key in self._seen_nonces:
            raise ValueError("This sync request was already used. Try syncing again.")
        self._seen_nonces[key] = now

    def _check_rate(self, group_id: str, source: str, action: str, limit: int) -> None:
        now = time.monotonic(); key = (group_id, source, action)
        times = [when for when in self._action_times.get(key, []) if now - when < 60]
        if len(times) >= limit:
            raise ValueError("Too many tries. Wait a minute before syncing or posting again.")
        times.append(now); self._action_times[key] = times

    def receive_exchange(self, group_id: str, envelope: Any, timestamp: str = "", nonce: str = "", source: str = "unknown") -> dict[str, Any]:
        with self._lock:
            group = self._get_group(group_id)
            self._verify_fresh(timestamp, nonce)
            self._check_rate(group_id, source, "sync", MAX_ACTIONS_PER_MINUTE)
            payload = _decrypt_payload(group_id, group["key"], timestamp, nonce, "request", envelope)
            self._remember_nonce(group_id, nonce)
            if not isinstance(payload, dict) or not isinstance(payload.get("entries"), list) or len(payload["entries"]) > MAX_FEED_ENTRIES:
                raise ValueError("The sync data was not in the expected format.")
            entries = [_entry_from(item) for item in payload["entries"]]
            if len(_canonical(payload)) > MAX_REQUEST_BYTES:
                raise ValueError("The sync request is too large.")
            revoked = set(group.get("revoked_peers", []))
            entries = [entry for entry in entries if entry.author_id() not in revoked]
            candidate = copy.deepcopy(group["feed"])
            result = candidate.apply(entries)
            if result["rejected"]:
                raise ValueError("Some messages failed their safety checks, so they were not added.")
            if sum(map(len, candidate.chains.values())) > MAX_FEED_ENTRIES:
                raise ValueError("This group has reached its 2,000-message limit.")
            group["feed"] = candidate; self._save()
            reply_payload = {"digest": candidate.digest(),
                             "entries": [_entry_dict(entry) for chain in candidate.chains.values() for entry in chain]}
            return {"time": timestamp, "envelope": _encrypt_payload(group_id, group["key"], timestamp, nonce, "response", reply_payload)}

    def sync_with_peer(self, group_id: str, peer_url: str) -> dict[str, Any]:
        base = self._validate_peer_url(peer_url)
        with self._lock:
            group = self._get_group(group_id)
            payload = {"digest": group["feed"].digest(),
                       "entries": [_entry_dict(entry) for chain in group["feed"].chains.values() for entry in chain]}
            timestamp = str(int(time.time())); nonce = secrets.token_urlsafe(24)
            envelope = _encrypt_payload(group_id, group["key"], timestamp, nonce, "request", payload)
        request = urllib.request.Request(base + f"/api/lan-groups/{group_id}/exchange", data=_canonical({"envelope": envelope}),
                                         headers={"Content-Type": "application/json", "X-CNNbuddy-Time": timestamp,
                                                  "X-CNNbuddy-Nonce": nonce}, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=8) as response:
                body = response.read(MAX_REQUEST_BYTES + 1)
            if len(body) > MAX_REQUEST_BYTES:
                raise ValueError("The other computer returned a sync response that is too large.")
            data = json.loads(body.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                detail = json.loads(exc.read(4096).decode("utf-8")).get("detail")
            except Exception:
                detail = None
            raise ValueError(str(detail or "The other computer refused the sync request.")) from exc
        except (OSError, urllib.error.URLError, json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("Could not reach that CNNbuddy computer. Check its private IP, port, and firewall.") from exc
        response_payload = _decrypt_payload(group_id, group["key"], data.get("time", ""), nonce, "response", data.get("envelope"))
        if not isinstance(response_payload, dict) or not isinstance(response_payload.get("entries"), list):
            raise ValueError("The other computer returned invalid sync data.")
        entries = [_entry_from(item) for item in response_payload["entries"]]
        with self._lock:
            group = self._get_group(group_id); candidate = copy.deepcopy(group["feed"])
            revoked = set(group.get("revoked_peers", []))
            entries = [entry for entry in entries if entry.author_id() not in revoked]
            result = candidate.apply(entries)
            if result["rejected"]:
                raise ValueError("Some messages failed their safety checks, so they were not added.")
            group["feed"] = candidate; self._save()
            return {"received": result["applied"], "alreadyHad": result["skipped"], "peer": base}

    @staticmethod
    def _validate_peer_url(peer_url: str) -> str:
        try:
            parsed = urllib.parse.urlsplit(str(peer_url).strip())
            if parsed.scheme != "http" or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError
            if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
                raise ValueError
            address = ipaddress.ip_address(parsed.hostname.split("%", 1)[0])
            if (not (address.is_private or address.is_loopback or address.is_link_local)
                    or address.is_unspecified or address.is_multicast):
                raise ValueError
            port = parsed.port or 8000
            if not 1 <= port <= 65535:
                raise ValueError
        except Exception as exc:
            raise ValueError("Enter a private-network IP like http://192.168.1.42:8000. Public internet addresses are blocked.") from exc
        host = f"[{parsed.hostname}]" if address.version == 6 else parsed.hostname
        return f"http://{host}:{port}"


# Shared identity for local group APIs and LAN training.
STORE = LanGroupStore()

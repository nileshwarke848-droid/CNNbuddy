"""Opt-in, home-network feed sharing for CNNbuddy.

This is a small LAN feature, not a public peer-to-peer network. Users exchange
an invite code and sync signed, append-only message feeds and bounded file chunks
over a trusted private network. Payloads are encrypted in transit; group metadata
and local group state is authenticated-encrypted at rest using a protected local key.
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
import shutil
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

from .paths import data_path
from .identity import DEFAULT_PATH as IDENTITY_DEFAULT_PATH
from .capabilities import capability_body, parse_capability_body
from .moderation import (REPORT_TYPE, ban_body, build_ban_state, is_hex_key,
                         parse_moderation_body, report_body, unban_body)
from .relay import (
    MAX_BLOBS_PER_PUSH,
    RelayClient,
    decrypt_blob,
    encrypt_blob,
    mailbox_id,
    relay_auth,
)
from .transport import (
    ENTRY,
    build_datagram,
    discover_and_publish,
    exchange_direct,
    punch_target_from_relay,
)
from .identity import ClaimRegistry, Identity, claim_body, parse_claim_body
from .local_storage_crypto import load_json as load_encrypted_json, load_or_create_key, save_json as save_encrypted_json

DATA_PATH = data_path("lan_groups.json")
MAX_GROUPS = 20
MAX_GROUP_PEERS = 30
MAX_AUTO_SYNC_PEERS = 10
LOCAL_BROWSER_HOSTS = frozenset({"localhost", "127.0.0.1", "::1"})
LOCAL_BROWSER_SCHEMES = ("http", "https")
_LOCAL_BROWSER_ORIGIN_HOSTS = ("localhost", "127.0.0.1", "[::1]")
_DEFAULT_LOCAL_BROWSER_PORTS = (5173, 5174, 8000, 8080)


def _local_browser_ports() -> frozenset[int | None]:
    ports = set(_DEFAULT_LOCAL_BROWSER_PORTS)
    try:
        backend_port = int(os.environ.get("CNNbuddy_PORT", "8000"))
        if 1 <= backend_port <= 65535:
            ports.add(backend_port)
    except (TypeError, ValueError):
        pass
    return frozenset({None, *ports})


LOCAL_BROWSER_PORTS = _local_browser_ports()
LOCAL_BROWSER_ORIGINS = tuple(
    f"{scheme}://{host}{port_suffix}"
    for scheme in LOCAL_BROWSER_SCHEMES
    for host in _LOCAL_BROWSER_ORIGIN_HOSTS
    for port_suffix in ("", *(f":{port}" for port in sorted(LOCAL_BROWSER_PORTS - {None})))
)
# Per-event fanout bound — group_scale.fanout_tree's default max_fanout: the
# sender does O(F) work per message, never O(N).
POST_FANOUT_LIMIT = 8
AUTO_SYNC_BUDGET_SECONDS = 25.0
MIN_AUTO_SYNC_INTERVAL_SECONDS = 60
MAX_AUTO_SYNC_INTERVAL_SECONDS = 86_400
MAX_ACTIONS_PER_MINUTE = 30
MAX_MESSAGE_CHARS = 2000
MAX_FEED_ENTRIES = 2000
MAX_REQUEST_BYTES = 2_097_152
AUTH_WINDOW_SECONDS = 120
DISCOVERY_PORT = 39572
DISCOVERY_MAGIC = "CNNBUDDY-LAN-DISCOVER-v1"


def is_local_browser_request(client_ip: str, origin: str | None) -> bool:
    """Only allow requests from this computer and a known CNNbuddy UI origin."""
    try:
        if not ipaddress.ip_address(client_ip.split("%", 1)[0]).is_loopback:
            return False
    except ValueError:
        return False
    if not origin:
        return True
    try:
        parsed = urllib.parse.urlsplit(origin)
        host = (parsed.hostname or "").casefold()
        port = parsed.port
        return bool(
            parsed.scheme.casefold() in LOCAL_BROWSER_SCHEMES
            and host in LOCAL_BROWSER_HOSTS
            and port in _local_browser_ports()
            and parsed.username is None
            and parsed.password is None
            and not parsed.path
            and not parsed.query
            and not parsed.fragment
            and not parsed.netloc.endswith(":")
        )
    except (TypeError, ValueError):
        return False


class _NoPeerRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_PEER_OPENER = urllib.request.build_opener(_NoPeerRedirect())


def _peer_urlopen(request, timeout: float = 20):
    """Keep peer sync on the URL explicitly entered by the user; do not follow redirects."""
    return _PEER_OPENER.open(request, timeout=timeout)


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
    value = {**entry.payload(), "sig": entry.sig}
    if entry.opaque_hash is not None:
        value["entry_hash"] = entry.opaque_hash
    return value


def _entry_from(value: Any) -> FeedEntry:
    if not isinstance(value, dict):
        raise ValueError("A shared message was not in the expected format.")
    try:
        raw_body = value.get("body")
        if raw_body is not None and not isinstance(raw_body, str):
            raise ValueError
        opaque_hash = value.get("entry_hash") if raw_body is None else None
        if opaque_hash is not None and (not isinstance(opaque_hash, str) or len(opaque_hash) != 64):
            raise ValueError
        entry = FeedEntry(author_pub=str(value["author_pub"]), seq=int(value["seq"]),
                          prev_hash=str(value["prev_hash"]), body=raw_body,
                          timestamp=float(value["timestamp"]), sig=str(value["sig"]), opaque_hash=opaque_hash)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError("A shared message was missing valid fields.") from exc
    if (entry.body is not None and len(entry.body) > MAX_MESSAGE_CHARS) or entry.seq < 0:
        raise ValueError("A shared message was too long or had an invalid position.")
    return entry


def _tails_for(digest: Any, feed: FeedStore) -> list[dict[str, Any]]:
    """Entries in `feed` that a peer holding `digest` does not have yet.

    A missing or malformed digest means "first contact" (or an old peer):
    send everything — over-sending is always safe because feed apply is
    idempotent, while under-sending would strand a member.
    """
    if not isinstance(digest, dict):
        return [_entry_dict(entry)
                for chain in feed.chains.values() for entry in chain]
    tails: list[dict[str, Any]] = []
    for author, chain in feed.chains.items():
        have = digest.get(author, 0)
        if not isinstance(have, int) or isinstance(have, bool) or have < 0:
            return [_entry_dict(entry)
                    for c in feed.chains.values() for entry in c]
        tails.extend(_entry_dict(entry) for entry in chain[max(0, have):])
    return tails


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
    def __init__(self, path: str = DATA_PATH, discovery_port: int = DISCOVERY_PORT,
                 identity_loader=None):
        self.path = os.path.abspath(path)
        self._identity_loader = identity_loader
        self._identity_cache: Identity | None = None
        self.discovery_port = int(discovery_port)
        self._lock = threading.RLock()
        self._seen_nonces: dict[tuple[str, str], float] = {}
        self._action_times: dict[tuple[str, str, str], list[float]] = {}
        self._discovery_stop = threading.Event()
        self._discovery_ready = threading.Event()
        self._discovery_thread: threading.Thread | None = None
        self._retention_stop = threading.Event()
        self._retention_thread: threading.Thread | None = None
        self._auto_sync_runtime: dict[tuple[str, str], dict[str, Any]] = {}
        self._auto_sync_run_lock = threading.Lock()
        # Last digest each peer CONFIRMED (their reply, post-apply) — in-memory
        # on purpose: losing it costs one full resend, never correctness.
        self._peer_digests: dict[tuple[str, str], dict[str, int]] = {}
        # Background post/receive fanout (Wave 2): threads joined via
        # drain_fanout(); failures are recorded, never raised at the caller.
        self._fanout_lock = threading.Lock()
        self._fanout_threads: list[threading.Thread] = []
        self._fanout_last: dict[str, dict[str, Any]] = {}
        self._private_key: Ed25519PrivateKey
        self._groups: dict[str, dict[str, Any]] = {}
        self._storage_key = load_or_create_key(self.path)
        self._load()
        adopted = self._identity()
        if adopted is not None:
            # The username identity IS the account key: messages, invites and
            # username claims are all signed by it, so a displayed name always
            # speaks for the very key that writes. Choose a username before
            # joining groups — an identity created later takes effect the next
            # time the group store opens.
            self._private_key = adopted.private_key

    @property
    def peer_id(self) -> str:
        return node_id(self._public_key_hex())

    @property
    def discovery_listening(self) -> bool:
        return bool(self._discovery_thread and self._discovery_thread.is_alive())

    def start_retention_worker(self, interval_seconds: float = 60.0) -> None:
        """Periodically redact expired local message bodies even if the chat view is closed."""
        with self._lock:
            if self._retention_thread and self._retention_thread.is_alive():
                return
            self._retention_stop.clear()
            self._retention_thread = threading.Thread(
                target=self._retention_loop, args=(max(1.0, float(interval_seconds)),),
                name="cnnbuddy-chat-retention", daemon=True)
            self._retention_thread.start()

    def stop_retention_worker(self) -> None:
        self._retention_stop.set()
        thread = self._retention_thread
        if thread and thread.is_alive():
            thread.join(timeout=2.0)

    def _retention_loop(self, interval_seconds: float) -> None:
        while not self._retention_stop.wait(interval_seconds):
            try:
                self.prune_expired_groups()
                self.run_auto_sync_once()
            except Exception:
                # The next pass retries; never crash the local app over background work.
                continue

    def prune_expired_groups(self) -> int:
        with self._lock:
            changed = sum(1 for group in self._groups.values() if self._prune_expired(group))
            if changed:
                self._save()
            return changed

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
        migrated_plaintext = False
        if os.path.isfile(self.path):
            with open(self.path, "r", encoding="utf-8") as file:
                envelope = json.load(file)
            if isinstance(envelope, dict) and envelope.get("format") == "cnnbuddy.encrypted-local-state.v1":
                saved = load_encrypted_json(self.path, self._storage_key, purpose="lan-groups")
            elif isinstance(envelope, dict) and set(envelope) == {"private_key", "groups"}:
                # Existing installs are upgraded in-place to authenticated encryption.
                saved = envelope
                migrated_plaintext = True
            else:
                raise ValueError("CNNbuddy's saved group file is damaged or has an unsupported format. It was left unchanged; make a backup before attempting repair.")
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
                    "generation": int(item.get("generation", 1)), "retention_seconds": int(item.get("retention_seconds", 0)),
                    "auto_sync_enabled": bool(item.get("auto_sync_enabled", False)),
                    "auto_sync_peers": [str(url) for url in item.get("auto_sync_peers", [])[:MAX_AUTO_SYNC_PEERS] if isinstance(url, str)],
                    "auto_sync_interval_seconds": min(MAX_AUTO_SYNC_INTERVAL_SECONDS, max(MIN_AUTO_SYNC_INTERVAL_SECONDS, int(item.get("auto_sync_interval_seconds", 300)))),
                    "owner_key": Ed25519PrivateKey.from_private_bytes(owner_raw) if owner_raw else None,
                    "owner_pub": item.get("owner_pub"), "revoked_peers": list(item.get("revoked_peers", [])),
                    "mod_keys": [key for key in item.get("mod_keys", [])
                                 if is_hex_key(key)] or ([item["owner_pub"]]
                                 if is_hex_key(item.get("owner_pub")) else []),
                    "blocked": [str(value) for value in item.get("blocked", [])
                                if isinstance(value, str)][:200],
                    "feed": feed,
                }
            except (ValueError, KeyError, TypeError):
                continue
        pruned_expired = any(self._prune_expired(group) for group in self._groups.values())
        if not os.path.exists(self.path) or migrated_plaintext or pruned_expired:
            self._save()

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        groups: dict[str, Any] = {}
        for gid, group in self._groups.items():
            owner_raw = group["owner_key"].private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()).hex() if group.get("owner_key") else None
            groups[gid] = {"name": group["name"], "key": group["key"], "generation": group.get("generation", 1),
                           "retention_seconds": group.get("retention_seconds", 0),
                           "auto_sync_enabled": group.get("auto_sync_enabled", False),
                           "auto_sync_peers": list(group.get("auto_sync_peers", [])),
                           "auto_sync_interval_seconds": group.get("auto_sync_interval_seconds", 300),
                           "owner_private_key": owner_raw, "owner_pub": group.get("owner_pub"),
                           "revoked_peers": list(group.get("revoked_peers", [])),
                           "blocked": list(group.get("blocked", [])),
                           "entries": [_entry_dict(entry) for chain in group["feed"].chains.values() for entry in chain]}
        value = {"private_key": self._private_key.private_bytes(serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()).hex(), "groups": groups}
        save_encrypted_json(self.path, value, self._storage_key, purpose="lan-groups")

    def list_groups(self) -> list[dict[str, Any]]:
        with self._lock:
            return [self._group_summary(gid, group) for gid, group in self._groups.items()]

    def _auto_sync_summary(self, group_id: str, group: dict[str, Any]) -> dict[str, Any]:
        peers = list(group.get("auto_sync_peers", []))
        states = [self._auto_sync_runtime.get((group_id, peer), {}) for peer in peers]
        latest = max(states, key=lambda state: state.get("lastAttempt", 0), default={})
        return {
            "enabled": bool(group.get("auto_sync_enabled", False)),
            "peerUrls": peers,
            "intervalSeconds": int(group.get("auto_sync_interval_seconds", 300)),
            "maxPeers": MAX_AUTO_SYNC_PEERS,
            "lastAttempt": latest.get("lastAttempt"),
            "lastSuccess": latest.get("lastSuccess"),
            "lastError": latest.get("lastError", ""),
            "newMessages": latest.get("newMessages", 0),
            "filesSent": latest.get("filesSent", 0),
            "filesReceived": latest.get("filesReceived", 0),
            # Per-peer detail so one unreachable computer does not hide the others' results.
            "peers": [{
                "url": peer,
                "lastAttempt": state.get("lastAttempt"),
                "lastSuccess": state.get("lastSuccess"),
                "lastError": state.get("lastError", ""),
                "newMessages": int(state.get("newMessages", 0) or 0),
                "filesSent": int(state.get("filesSent", 0) or 0),
                "filesReceived": int(state.get("filesReceived", 0) or 0),
            } for peer, state in zip(peers, states)],
        }

    def configure_auto_sync(self, group_id: str, enabled: bool, peer_urls: list[str], interval_seconds: int = 300) -> dict[str, Any]:
        if type(enabled) is not bool or type(interval_seconds) is not int:
            raise ValueError("Choose an on/off setting and a whole-number sync interval.")
        if not MIN_AUTO_SYNC_INTERVAL_SECONDS <= interval_seconds <= MAX_AUTO_SYNC_INTERVAL_SECONDS:
            raise ValueError("Automatic sync must run every 60 seconds to 24 hours; choose a safe interval.")
        if not isinstance(peer_urls, list) or len(peer_urls) > MAX_AUTO_SYNC_PEERS:
            raise ValueError(f"Save at most {MAX_AUTO_SYNC_PEERS} peers for automatic syncing.")
        validated = []
        for peer_url in peer_urls:
            base = self._validate_peer_url(peer_url)
            if base not in validated:
                validated.append(base)
        if enabled and not validated:
            raise ValueError("Add at least one trusted peer address before turning automatic sync on.")
        with self._lock:
            group = self._get_group(group_id)
            group["auto_sync_enabled"] = enabled
            group["auto_sync_peers"] = validated
            group["auto_sync_interval_seconds"] = interval_seconds
            # Forget run history for addresses that are no longer trusted, so a re-added peer starts clean.
            for stale in [key for key in self._auto_sync_runtime if key[0] == group["id"] and key[1] not in validated]:
                del self._auto_sync_runtime[stale]
            self._save()
            return self._auto_sync_summary(group_id, group)

    def _next_due_auto_sync(self, now: float) -> tuple[str, str] | None:
        """Claim the single most overdue sync job and stamp it.

        Claiming one job at a time means a slow or unreachable computer cannot make
        the whole batch look attempted, so jobs that never started stay due next pass.
        """
        with self._lock:
            oldest: tuple[float, str, str] | None = None
            for group_id, group in self._groups.items():
                if not group.get("auto_sync_enabled"):
                    continue
                interval = int(group.get("auto_sync_interval_seconds", 300))
                for peer_url in group.get("auto_sync_peers", [])[:MAX_AUTO_SYNC_PEERS]:
                    state = self._auto_sync_runtime.setdefault((group_id, peer_url), {})
                    last_attempt = float(state.get("lastAttempt", 0))
                    if now - last_attempt < interval:
                        continue
                    if oldest is None or last_attempt < oldest[0]:
                        oldest = (last_attempt, group_id, peer_url)
            if oldest is None:
                return None
            _, group_id, peer_url = oldest
            self._auto_sync_runtime[(group_id, peer_url)].update({"lastAttempt": now, "lastError": ""})
            return group_id, peer_url

    def _spawn_fanout(self, group_id: str) -> None:
        """Start a best-effort background fanout; never raises at the caller."""
        thread = threading.Thread(target=self._fanout_target, args=(group_id,),
                                  daemon=True, name=f"fanout-{group_id[:8]}")
        with self._fanout_lock:
            self._fanout_threads = [t for t in self._fanout_threads if t.is_alive()]
            self._fanout_threads.append(thread)
        thread.start()

    def _fanout_target(self, group_id: str) -> None:
        try:
            result = self.fanout_group(group_id)
        except Exception as exc:  # a background thread must never die loudly
            result = {"forwarded": 0, "failed": 0, "error": str(exc)}
        with self._fanout_lock:
            self._fanout_last[group_id] = result

    def drain_fanout(self, timeout: float = 20.0) -> dict[str, dict[str, Any]]:
        """Join background fanout threads (tests, ladder harness, shutdown)."""
        with self._fanout_lock:
            threads = list(self._fanout_threads)
        for thread in threads:
            thread.join(timeout)
        with self._fanout_lock:
            self._fanout_threads = [t for t in self._fanout_threads if t.is_alive()]
            return dict(self._fanout_last)

    def fanout_group(self, group_id: str) -> dict[str, Any]:
        """Push this group's new entries to up to POST_FANOUT_LIMIT saved peers
        right now — the epidemic step behind post-triggered propagation.

        Respects the auto-sync opt-in (saved AND enabled only), carries deltas
        thanks to tail-only sync, and reports rather than raises: one dead
        peer is a fact, not an error. Termination is the feed's job — a peer
        that applies zero new entries does not re-forward.
        """
        with self._lock:
            group = self._get_group(group_id)
            if not group.get("auto_sync_enabled"):
                return {"forwarded": 0, "failed": 0, "peers": 0, "sent": 0,
                        "received": 0, "skipped": "automatic sync is off"}
            peers = [str(url) for url in group.get("auto_sync_peers", [])][:POST_FANOUT_LIMIT]
        forwarded = failed = sent = received = 0
        errors: list[dict[str, str]] = []
        for peer in peers:
            try:
                result = self.sync_with_peer(group_id, peer)
                forwarded += 1
                sent += int(result.get("sent", 0))
                received += int(result.get("received", 0))
            except ValueError as exc:
                failed += 1
                if len(errors) < 3:
                    errors.append({"peer": peer, "error": str(exc)})
        return {"forwarded": forwarded, "failed": failed, "errors": errors,
                "peers": len(peers), "sent": sent, "received": received}

    def run_auto_sync_once(self, now: float | None = None, budget_seconds: float = AUTO_SYNC_BUDGET_SECONDS) -> int:
        """Run due opt-in direct peer sync jobs. The local background worker never discovers peers or accepts new ones."""
        if not self._auto_sync_run_lock.acquire(blocking=False):
            return 0
        now = time.time() if now is None else now
        deadline = time.monotonic() + max(0.0, float(budget_seconds))
        completed = 0
        attempts = 0
        try:
            # The first job always runs; later ones only while this pass stays inside its time budget,
            # so one unreachable computer cannot delay local history cleanup for hours.
            while attempts == 0 or time.monotonic() < deadline:
                job = self._next_due_auto_sync(now)
                if job is None:
                    break
                attempts += 1
                group_id, peer_url = job
                try:
                    with self._lock:
                        group = self._groups.get(group_id)
                        if not group or not group.get("auto_sync_enabled") or peer_url not in group.get("auto_sync_peers", []):
                            continue
                    message_result = self.sync_with_peer(group_id, peer_url)
                    from .lan_files import FILE_STORE
                    with self._lock:
                        group = self._groups.get(group_id)
                        still_enabled = bool(group and group.get("auto_sync_enabled") and peer_url in group.get("auto_sync_peers", []))
                    if not still_enabled:
                        continue
                    file_result = FILE_STORE.sync_with_peer(self, group_id, peer_url)
                    with self._lock:
                        # The peer may have been unsaved while this run was in flight; then there is nothing to record.
                        state = self._auto_sync_runtime.get((group_id, peer_url))
                        if state is not None:
                            state.update({"lastSuccess": time.time(), "lastError": "",
                                          "newMessages": int(message_result.get("received", 0)),
                                          "filesSent": int(file_result.get("filesSent", 0)),
                                          "filesReceived": int(file_result.get("filesReceived", 0))})
                    completed += 1
                except Exception as exc:
                    with self._lock:
                        state = self._auto_sync_runtime.get((group_id, peer_url))
                        if state is not None:
                            state["lastError"] = str(exc)[:240]
            return completed
        finally:
            self._auto_sync_run_lock.release()

    def _group_summary(self, gid: str, group: dict[str, Any]) -> dict[str, Any]:
        message_list = self.messages(gid)
        members = {self.peer_id}
        members.update(message["author"] for message in message_list)
        return {"id": gid, "name": group["name"], "peerId": self.peer_id,
                "generation": group.get("generation", 1), "retentionSeconds": group.get("retention_seconds", 0),
                "autoSync": self._auto_sync_summary(gid, group),
                "isOwner": group.get("owner_key") is not None,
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
            group = {"id": gid, "name": name, "key": key_hex, "generation": 1, "retention_seconds": 0, "owner_key": owner_key,
                     "owner_pub": self._public_key_hex(), "revoked_peers": [],
                     "mod_keys": [self._public_key_hex()], "blocked": [], "feed": FeedStore()}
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
                                 "generation": invite["generation"], "retention_seconds": 0, "owner_key": None,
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

    def ban_member(self, group_id: str, peer_id: str, reason: str = "") -> dict[str, Any]:
        """Write a signed ban record into this moderator's feed chain."""
        with self._lock:
            group = self._get_group(group_id)
            self._require_moderator(group)
            if peer_id in (self.peer_id, self._public_key_hex()):
                raise ValueError("You cannot ban yourself.")
            known = {node_id(author): author for author in group["feed"].chains}
            values = set(known.values())
            subject = known.get(peer_id) or (peer_id if peer_id in values else None)
            if subject is None:
                raise ValueError("Choose a valid known group member.")
            if subject in set(self._moderator_keys(group)):
                raise ValueError("Moderators cannot be banned here — the owner must remove them instead.")
            self._check_rate(group_id, self.peer_id, "ban", 30)
            group["feed"].append(self._public_key_hex(), self._private_key,
                                 ban_body(subject, reason))
            self._save()
            return {"banned": True, "subject": subject, "peerId": peer_id,
                    "reason": str(reason or "")[:200]}

    def unban_member(self, group_id: str, peer_id: str) -> dict[str, Any]:
        with self._lock:
            group = self._get_group(group_id)
            self._require_moderator(group)
            known = {node_id(author): author for author in group["feed"].chains}
            values = set(known.values())
            subject = known.get(peer_id) or (peer_id if peer_id in values else None)
            if subject is None:
                raise ValueError("Choose a valid known group member.")
            group["feed"].append(self._public_key_hex(), self._private_key,
                                 unban_body(subject))
            self._save()
            return {"banned": False, "subject": subject, "peerId": peer_id}

    def list_bans(self, group_id: str) -> list[dict[str, Any]]:
        with self._lock:
            group = self._get_group(group_id)
            return [
                {"subject": subject, "peerId": node_id(subject),
                 "reason": info.get("reason", ""), "by": info.get("by"),
                 "at": info.get("at")}
                for subject, info in sorted(self._ban_state(group).items())
            ]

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

    def _prune_expired(self, group: dict[str, Any]) -> bool:
        retention = int(group.get("retention_seconds", 0))
        if retention != 86_400:
            return False
        cutoff = time.time() - retention
        expired_file_ids: set[str] = set()
        changed = False
        from .lan_files import parse_manifest_body
        for chain in group["feed"].chains.values():
            for entry in chain:
                if entry.body is not None and entry.timestamp < cutoff:
                    manifest = parse_manifest_body(entry.body)
                    if manifest:
                        expired_file_ids.add(manifest["fileId"])
                    entry.opaque_hash = entry.entry_hash()
                    entry.body = None
                    changed = True
        if expired_file_ids:
            still_referenced = set()
            for chain in group["feed"].chains.values():
                for entry in chain:
                    if entry.body:
                        manifest = parse_manifest_body(entry.body)
                        if manifest:
                            still_referenced.add(manifest["fileId"])
            from .lan_files import FILE_STORE
            for file_id in expired_file_ids - still_referenced:
                shutil.rmtree(FILE_STORE._file_dir(group["id"], file_id), ignore_errors=True)
        return changed

    def set_retention(self, group_id: str, seconds: int) -> dict[str, Any]:
        """Set this computer's local retention: keep or redact older than 24 hours."""
        if seconds not in (0, 86_400):
            raise ValueError("Choose permanent history or automatic removal from this PC after 24 hours.")
        with self._lock:
            group = self._get_group(group_id)
            group["retention_seconds"] = seconds
            self._prune_expired(group)
            self._save()
            return {"id": group_id, "retentionSeconds": seconds}

    def messages(self, group_id: str) -> list[dict[str, Any]]:
        with self._lock:
            group = self._get_group(group_id)
            messages = []
            if self._prune_expired(group):
                self._save()
            revoked = set(group.get("revoked_peers", []))
            banned = set(self._ban_state(group))
            blocked = set(group.get("blocked", []))
            registry = self._claim_registry(group, banned)
            from .group_data import (parse_consent_body, parse_flag_body,
                                     parse_resolve_body)
            from .group_jobs import (parse_job_body as parse_compute_job_body,
                                     parse_result_body as parse_compute_result_body)
            from .wan_training import (parse_run_body as parse_train_run_body,
                                       parse_checkpoint_body,
                                       parse_close_body,
                                       parse_verdict_body)
            from .labeling import parse_result_body, parse_task_body
            from .lan_files import parse_manifest_body
            from .lora_gossip import (parse_artifact_body as
                                      parse_lora_artifact_body,
                                      parse_merge_body as
                                      parse_lora_merge_body)
            for chain in group["feed"].chains.values():
                for entry in chain:
                    author = entry.author_id()
                    if author in revoked or entry.body is None:
                        continue
                    if author in blocked:
                        continue  # hidden on THIS computer only — a local block, not a ban
                    if entry.author_pub in banned:
                        continue  # hidden by an active moderator ban
                    if parse_claim_body(entry.body) is not None:
                        continue  # identity claim, not chat
                    if parse_moderation_body(entry.body) is not None:
                        continue  # moderation record, not chat
                    if parse_capability_body(entry.body) is not None:
                        continue  # capability announcement, not chat
                    if parse_consent_body(entry.body) is not None:
                        continue  # data-consent record, not chat
                    if parse_flag_body(entry.body) is not None:
                        continue  # dispute flag, not chat
                    if parse_resolve_body(entry.body) is not None:
                        continue  # moderator resolve, not chat
                    if parse_compute_job_body(entry.body) is not None:
                        continue  # compute job, not chat
                    if parse_compute_result_body(entry.body) is not None:
                        continue  # compute result batch, not chat
                    if parse_train_run_body(entry.body) is not None:
                        continue  # training run record, not chat
                    if parse_checkpoint_body(entry.body) is not None:
                        continue  # signed checkpoint, not chat
                    if parse_verdict_body(entry.body) is not None:
                        continue  # spot-check verdict, not chat
                    if parse_close_body(entry.body) is not None:
                        continue  # round close, not chat
                    if parse_lora_artifact_body(entry.body) is not None:
                        continue  # adapter artifact, not chat
                    if parse_lora_merge_body(entry.body) is not None:
                        continue  # adapter merge, not chat
                    if parse_task_body(entry.body) is not None:
                        continue  # labeling task, not chat
                    if parse_result_body(entry.body) is not None:
                        continue  # labeling vote, not chat
                    attachment = parse_manifest_body(entry.body)
                    text = (f"Shared file: {attachment['name']} ({attachment['size']:,} bytes)"
                            if attachment else entry.body)
                    message = {"author": author,
                               "username": registry.display(entry.author_pub) or author,
                               "mine": author == self.peer_id,
                               "text": text, "timestamp": entry.timestamp, "seq": entry.seq}
                    if attachment:
                        message["attachment"] = attachment
                    messages.append(message)
            return sorted(messages, key=lambda item: (item["timestamp"], item["author"], item["seq"]))

    @staticmethod
    def _claim_registry(group: dict[str, Any], banned: set[str] | None = None) -> ClaimRegistry:
        """Rebuild username bindings from every claim in the group, applied in
        the global order (timestamp, author, seq) so all members agree. Claims
        from banned keys are skipped, so a ban releases the name too."""
        banned = banned or set()
        pending = []
        for author_pub, chain in group["feed"].chains.items():
            if author_pub in banned:
                continue
            for entry in chain:
                if entry.body is None:
                    continue
                claim = parse_claim_body(entry.body)
                if claim is None:
                    continue
                if str(claim.get("pub", "")) != author_pub:
                    continue  # a claim only speaks for the key whose chain carries it
                pending.append(((entry.timestamp, entry.author_pub, entry.seq), claim))
        pending.sort(key=lambda item: item[0])
        registry = ClaimRegistry()
        for _, claim in pending:
            registry.apply(claim)
        return registry

    def post_message(self, group_id: str, text: str) -> dict[str, Any]:
        text = str(text)
        if not text.strip() or len(text) > MAX_MESSAGE_CHARS:
            raise ValueError(f"Messages must contain 1–{MAX_MESSAGE_CHARS} characters.")
        with self._lock:
            group = self._get_group(group_id)
            if self.peer_id in group.get("revoked_peers", []):
                raise ValueError("This computer was removed from the group and cannot post messages.")
            if self._public_key_hex() in self._ban_state(group):
                raise ValueError("This computer was banned from the group and cannot post messages.")
            self._check_rate(group_id, self.peer_id, "message", 60)
            self._ensure_own_claim(group)
            entry = group["feed"].append(self._public_key_hex(), self._private_key, text)
            self._save()
            if group.get("auto_sync_enabled"):
                self._spawn_fanout(group_id)   # post lands in saved peers' feeds now, not next interval
            return {"author": self.peer_id, "mine": True, "text": entry.body, "timestamp": entry.timestamp, "seq": entry.seq}

    def _moderator_keys(self, group: dict[str, Any]) -> list[str]:
        keys = [key for key in group.get("mod_keys", []) if is_hex_key(key)]
        if not keys and is_hex_key(group.get("owner_pub")):
            keys = [group["owner_pub"]]  # groups predating mod_keys
        return keys

    def _ban_state(self, group: dict[str, Any]) -> dict[str, dict]:
        """Active bans rebuilt from moderator chains only, in global order."""
        moderators = set(self._moderator_keys(group))
        records = []
        for author_pub, chain in group["feed"].chains.items():
            if author_pub not in moderators:
                continue
            for entry in chain:
                if entry.body is None:
                    continue
                record = parse_moderation_body(entry.body)
                if record is not None:
                    records.append(((entry.timestamp, entry.author_pub, entry.seq),
                                    author_pub, record))
        return build_ban_state(records, moderators)

    def _require_moderator(self, group: dict[str, Any]) -> None:
        if self._public_key_hex() not in set(self._moderator_keys(group)):
            raise ValueError("Only a group moderator can do that.")

    def identity_status(self) -> dict[str, Any]:
        """What the username setup screen needs: does this computer have a
        name yet, and which key speaks for it."""
        with self._lock:
            ident = self._identity()
            return {"exists": ident is not None,
                    "username": ident.username if ident else None,
                    "peerId": self.peer_id}

    def adopt_identity(self) -> dict[str, Any]:
        """Make the username identity this store's account key.

        Safe only while the store has no groups: every invite, ban and message
        already signed with the old key would otherwise stop matching this
        computer's identity. Callers get a plain refusal, never a silent
        half-adoption.
        """
        with self._lock:
            ident = self._identity()
            if ident is None:
                raise ValueError("There is no identity on this computer yet. Choose a username first.")
            if self._groups:
                raise ValueError(
                    "This computer already has groups signed with its current key. "
                    "Choose a username before creating or joining groups — an "
                    "existing group's key cannot be changed safely.")
            self._private_key = ident.private_key
            self._save()
            return {"adopted": True, "username": ident.username, "peerId": self.peer_id}

    def block_member(self, group_id: str, peer_id: str) -> dict[str, Any]:
        """Hide one author's messages on THIS computer only.

        A local block never enters the feed: other members keep seeing what
        they see, nothing is revoked, and the blocked computer is not told.
        """
        with self._lock:
            group = self._get_group(group_id)
            peer_id = str(peer_id)
            if not peer_id or peer_id in (self.peer_id, self._public_key_hex()):
                raise ValueError("You cannot block yourself.")
            blocked = group.setdefault("blocked", [])
            if peer_id in blocked:
                return {"blocked": peer_id, "count": len(blocked), "already": True}
            if len(blocked) >= 100:
                raise ValueError("This computer blocks up to 100 authors at once. Unblock one first.")
            blocked.append(peer_id)
            self._save()
            return {"blocked": peer_id, "count": len(blocked), "already": False}

    def unblock_member(self, group_id: str, peer_id: str) -> dict[str, Any]:
        with self._lock:
            group = self._get_group(group_id)
            peer_id = str(peer_id)
            blocked = group.setdefault("blocked", [])
            if peer_id not in blocked:
                raise ValueError("That author is not blocked on this computer.")
            blocked.remove(peer_id)
            self._save()
            return {"unblocked": peer_id, "count": len(blocked)}

    def list_blocked(self, group_id: str) -> list[str]:
        with self._lock:
            return list(self._get_group(group_id).get("blocked", []))

    def report_member(self, group_id: str, peer_id: str, reason: str = "") -> dict[str, Any]:
        """Write a signed report into this member's feed chain.

        Reports carry no power — they are ordinary signed entries any member
        may write; only moderators read them through `reports()`.
        """
        with self._lock:
            group = self._get_group(group_id)
            if peer_id in (self.peer_id, self._public_key_hex()):
                raise ValueError("You cannot report yourself.")
            known = {node_id(author): author for author in group["feed"].chains}
            values = set(known.values())
            subject = known.get(peer_id) or (peer_id if peer_id in values else None)
            if subject is None:
                raise ValueError("Choose a valid known group member.")
            self._check_rate(group_id, self.peer_id, "report", 30)
            group["feed"].append(self._public_key_hex(), self._private_key,
                                 report_body(subject, reason))
            self._save()
            return {"reported": True, "subject": subject, "peerId": peer_id,
                    "reason": str(reason or "")[:500]}

    def reports(self, group_id: str) -> list[dict[str, Any]]:
        """Signed reports for moderators, in global order. Moderator-only."""
        with self._lock:
            group = self._get_group(group_id)
            self._require_moderator(group)
            found = []
            for author_pub, chain in group["feed"].chains.items():
                for entry in chain:
                    if entry.body is None:
                        continue
                    record = parse_moderation_body(entry.body)
                    if record is None or record.get("type") != REPORT_TYPE:
                        continue
                    found.append(((entry.timestamp, entry.author_pub, entry.seq),
                                  {"subject": record["subject"],
                                   "reason": str(record.get("reason", ""))[:500],
                                   "at": record.get("issued_at"),
                                   "by": node_id(author_pub),
                                   "seq": entry.seq}))
            found.sort(key=lambda item: item[0])
            return [item[1] for item in found]

    def announce_capabilities(self, group_id: str, gpu: bool = False,
                              compute: bool = False, label: bool = False,
                              detail: str = "") -> dict[str, Any]:
        """Replace this member's signed capability announcement (latest wins).

        Announcements ride the same hash-chained feed as messages: signed by
        this computer's key, synced with everything else, and rebuildable by
        every member without trusting anyone.
        """
        with self._lock:
            group = self._get_group(group_id)
            self._check_rate(group_id, self.peer_id, "capability", 10)
            self._ensure_own_claim(group)   # the name rides with the flags
            group["feed"].append(
                self._public_key_hex(), self._private_key,
                capability_body(bool(gpu), bool(compute), bool(label),
                                str(detail or "")))
            self._save()
            caps = {"gpu": bool(gpu), "compute": bool(compute), "label": bool(label)}
            return {"announced": True, "caps": caps,
                    "detail": str(detail or "")[:200]}

    def capabilities(self, group_id: str) -> list[dict[str, Any]]:
        """Latest announcement per member, banned authors hidden, shown under
        the same verified display names the chat uses."""
        with self._lock:
            group = self._get_group(group_id)
            banned = set(self._ban_state(group))
            registry = self._claim_registry(group, banned)
            latest: dict[str, dict[str, Any]] = {}
            for author_pub, chain in group["feed"].chains.items():
                if author_pub in banned:
                    continue
                for entry in chain:
                    if entry.body is None:
                        continue
                    record = parse_capability_body(entry.body)
                    if record is None:
                        continue
                    latest[author_pub] = record   # later seq replaces earlier
            announcements = []
            for author_pub, record in latest.items():
                peer = node_id(author_pub)
                announcements.append({
                    "peerId": peer,
                    "username": registry.display(author_pub) or peer,
                    "caps": record["caps"],
                    "detail": record["detail"],
                    "at": record["issued_at"],
                })
            announcements.sort(key=lambda item: item["peerId"])
            return announcements

    def _identity(self) -> Identity | None:
        """This computer's identity, or None when no username has been chosen.

        The default reads the standard local identity file (fast miss when it
        does not exist); tests inject their own loader. A found identity is
        cached for the store's lifetime — creating an identity is an explicit
        user action, not something that changes under a running store.
        """
        if self._identity_cache is not None:
            return self._identity_cache
        if self._identity_loader is not None:
            found = self._identity_loader()
        else:
            found = Identity.load_or_none(IDENTITY_DEFAULT_PATH)
        if found is not None:
            self._identity_cache = found
        return found

    def _ensure_own_claim(self, group: dict[str, Any]) -> None:
        """Append the signed username claim once per chain, before the first
        message, so every member — now or after syncing later — can show names."""
        ident = self._identity()
        if ident is None:
            return
        account_pub = self._public_key_hex()
        for entry in group["feed"].chains.get(account_pub, []):
            if entry.body is not None and parse_claim_body(entry.body) is not None:
                return
        claim = ident.make_claim(subject_pub=account_pub)
        group["feed"].append(account_pub, self._private_key, claim_body(claim))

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
            if result["applied"] and group.get("auto_sync_enabled"):
                self._spawn_fanout(group_id)   # epidemic: new entries move onward
            reply_payload = {"digest": candidate.digest(),
                             "entries": _tails_for(payload.get("digest"), candidate)}
            return {"time": timestamp, "envelope": _encrypt_payload(group_id, group["key"], timestamp, nonce, "response", reply_payload)}

    def sync_with_peer(self, group_id: str, peer_url: str) -> dict[str, Any]:
        base = self._validate_peer_url(peer_url)
        with self._lock:
            group = self._get_group(group_id)
            outbound = _tails_for(self._peer_digests.get((group_id, base)),
                                  group["feed"])
            payload = {"digest": group["feed"].digest(), "entries": outbound}
            timestamp = str(int(time.time())); nonce = secrets.token_urlsafe(24)
            envelope = _encrypt_payload(group_id, group["key"], timestamp, nonce, "request", payload)
        request = urllib.request.Request(base + f"/api/lan-groups/{group_id}/exchange", data=_canonical({"envelope": envelope}),
                                         headers={"Content-Type": "application/json", "X-CNNbuddy-Time": timestamp,
                                                  "X-CNNbuddy-Nonce": nonce}, method="POST")
        try:
            with _peer_urlopen(request, timeout=20) as response:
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
            raise ValueError("Could not reach that CNNbuddy peer. Check the address, TLS certificate (for HTTPS), firewall/router, and whether its backend is online.") from exc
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
            reply_digest = response_payload.get("digest")
            if isinstance(reply_digest, dict) and all(
                    isinstance(key, str) and isinstance(value, int)
                    and not isinstance(value, bool) and value >= 0
                    for key, value in reply_digest.items()):
                # Only advance after a successful exchange: the peer's reply
                # digest is their exact post-apply state, so the next sync
                # sends exactly the delta.
                self._peer_digests[(group_id, base)] = reply_digest
            return {"received": result["applied"], "alreadyHad": result["skipped"],
                    "sent": len(outbound), "peer": base}

    def relay_push(self, group_id: str, relay_url: str) -> dict[str, Any]:
        """Send this group's signed feed to the relay as one encrypted blob.

        The relay learns the mailbox id and opaque ciphertext — never the
        group key, never an entry, never a word of any message.
        """
        with self._lock:
            group = self._get_group(group_id)
            key = group["key"]
            entries = [_entry_dict(entry)
                       for chain in group["feed"].chains.values()
                       for entry in chain]
            if not entries:
                raise ValueError("There is nothing to send to the relay yet.")
            blob = encrypt_blob(key, {"entries": entries})
            RelayClient(relay_url).push(mailbox_id(key), relay_auth(key), [blob])
            return {"pushed": len(entries), "blobs": 1}

    def relay_pull(self, group_id: str, relay_url: str) -> dict[str, Any]:
        """Fetch the relay's blobs for this group, decrypt, verify and apply.

        Blobs that are not encrypted with this group's key are counted and
        dropped; every entry that survives still has to pass the feed's own
        signature and hash-chain checks before it becomes a message.
        """
        with self._lock:
            group = self._get_group(group_id)
            key = group["key"]
            items = RelayClient(relay_url).pull(mailbox_id(key), relay_auth(key))
            applied = skipped = rejected = undecryptable = 0
            for item in items:
                blob = item.get("blob") if isinstance(item, dict) else None
                try:
                    payload = decrypt_blob(key, blob)
                except ValueError:
                    undecryptable += 1
                    continue
                raw_entries = payload.get("entries") if isinstance(payload, dict) else None
                if not isinstance(raw_entries, list):
                    rejected += 1
                    continue
                parsed = []
                for value in raw_entries:
                    try:
                        parsed.append(_entry_from(value))
                    except (ValueError, KeyError, TypeError):
                        rejected += 1
                if parsed:
                    summary = group["feed"].apply(parsed)
                    applied += summary["applied"]
                    skipped += summary["skipped"]
                    rejected += summary["rejected"]
            if applied:
                self._save()
            return {"applied": applied, "skipped": skipped, "rejected": rejected,
                    "undecryptable": undecryptable, "blobs": len(items)}

    def sync_real(self, group_id: str, relay_url: str, *, timeout: float = 4.0,
                  punch_timeout: float = 2.5) -> dict[str, Any]:
        """Real-internet sync: hole-punch first, relay round-trip always after.

        Discovery (STUN on our own punching socket) and rendezvous (fresh
        hints at the relay) decide whether a direct path is even attempted;
        the exchange is best-effort, and the relay push/pull that follows
        guarantees nothing was lost. `path` reports which path actually
        carried the conversation — "direct" only when the peer answered.
        """
        with self._lock:
            group = self._get_group(group_id)
            key = group["key"]
            box = mailbox_id(key)
            auth = relay_auth(key)
            node = self._public_key_hex()
            entries = [_entry_dict(entry)
                       for chain in group["feed"].chains.values()
                       for entry in chain]
            small = [entry for entry in entries
                     if len(build_datagram(ENTRY, box, key, entry)) <= 1_100]
            deferred = len(entries) - len(small)

            result: dict[str, Any] = {"path": "relay", "direct": None,
                                      "relay": None, "deferredToRelay": deferred,
                                      "discovered": False}
            counts = {"applied": 0, "rejected": 0}

            def on_entry(body: dict) -> None:
                try:
                    parsed = _entry_from(body)
                except (ValueError, KeyError, TypeError):
                    counts["rejected"] += 1
                    return
                summary = group["feed"].apply([parsed])
                counts["applied"] += summary["applied"]
                counts["rejected"] += summary["rejected"]

            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.bind(("", 0))
                try:
                    discover_and_publish(sock, relay_url, box, auth, node,
                                         timeout=min(2.0, timeout))
                    result["discovered"] = True
                except ValueError as exc:
                    result["discoveryError"] = str(exc)
                if result["discovered"]:
                    hint = punch_target_from_relay(
                        sock, relay_url, box, auth, node,
                        wait=min(2.0, max(0.5, timeout / 2)))
                    if hint is not None:
                        exchange = exchange_direct(
                            sock, (str(hint["ip"]), int(hint["udpPort"])),
                            key, box, small, on_entry, timeout=punch_timeout)
                        result["direct"] = {**exchange, **counts}
                        if exchange["peerSeen"]:
                            result["path"] = "direct"
            finally:
                try:
                    sock.close()
                except OSError:
                    pass

            if counts["applied"]:
                self._save()
            try:
                result["relay"] = {
                    "push": self.relay_push(group_id, relay_url),
                    "pull": self.relay_pull(group_id, relay_url),
                }
            except ValueError as exc:
                result["relay"] = {"error": str(exc)}
                if result["path"] != "direct":
                    raise  # nowhere to fall back to: fail loudly, not silently
            return result

    @staticmethod
    def _validate_peer_url(peer_url: str) -> str:
        try:
            parsed = urllib.parse.urlsplit(str(peer_url).strip())
            if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
                raise ValueError
            if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
                raise ValueError
            port = parsed.port or (443 if parsed.scheme == "https" else 8000)
            if not 1 <= port <= 65535:
                raise ValueError
            is_dns_name = False
            try:
                literal = ipaddress.ip_address(parsed.hostname.split("%", 1)[0])
                addresses = [literal]
            except ValueError:
                is_dns_name = True
                # Internet peers must use HTTPS and resolve exclusively to public IPs;
                # this also blocks DNS names that point back into local/private networks.
                if parsed.scheme != "https" or parsed.hostname.casefold() in {"localhost", "localhost.localdomain"}:
                    raise ValueError
                answers = socket.getaddrinfo(parsed.hostname, port, type=socket.SOCK_STREAM)
                addresses = [ipaddress.ip_address(answer[4][0].split("%", 1)[0]) for answer in answers]
                if not addresses:
                    raise ValueError
            all_private = all(address.is_private or address.is_loopback or address.is_link_local for address in addresses)
            if any(address.is_unspecified or address.is_multicast or address.is_reserved for address in addresses):
                raise ValueError
            if parsed.scheme == "http" and not all_private:
                raise ValueError
            if is_dns_name and any(not address.is_global for address in addresses):
                raise ValueError
            host = f"[{parsed.hostname}]" if ":" in parsed.hostname else parsed.hostname
            return f"{parsed.scheme}://{host}:{port}"
        except Exception as exc:
            raise ValueError("Use http:// with a private LAN IP, or https:// with a public host/IP and a valid TLS certificate. Public plain-HTTP peers and private-network DNS targets are blocked.") from exc


# Shared identity for local group APIs and LAN training.
STORE = LanGroupStore()
STORE.start_retention_worker()

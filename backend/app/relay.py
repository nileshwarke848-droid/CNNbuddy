"""Tiny optional relay — store-and-forward of ciphertext only.

This is the one hosted component CNNbuddy may ever run, and it is built so
operating it teaches the operator nothing: every blob on the wire and on disk
is AES-GCM under the group key the relay does not have, mailbox names are
derived from that key (so the relay cannot address a mailbox it was not told
about), and pushes are gated by an HMAC token whose hash — never the token —
is what the server keeps.

Protocol (v1, all JSON over plain HTTP; production must front it with TLS so
mailbox ids themselves stay private):

  POST /v1/mail/{mailbox}   {"auth": <hex>, "blobs": [{"nonce","ciphertext"}, ...]}
  GET  /v1/mail/{mailbox}?auth=<hex>&since=<n>  -> {"blobs": [{"id", "blob"}]}

The first push to a mailbox registers the auth hash; later pushes and every
pull must present the matching token. Blobs are opaque, size-capped and
evicted oldest-first when a mailbox fills up.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import socket
import struct
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

_RELAY_INFO = b"cnnbuddy-relay-v1"
_BLOB_AAD = b"cnnbuddy-relay-blob:v1"
MAX_BODY_BYTES = 1_048_576          # 1 MB per request
MAX_BLOBS_PER_PUSH = 100
MAX_BLOBS_PER_MAILBOX = 1_000
MAX_CIPHERTEXT_CHARS = 512_000      # ~256 KB of ciphertext per blob
SERVER_VERSION = "cnnbuddy-relay/1"


def mailbox_id(group_key_hex: str) -> str:
    """Capability mailbox: only holders of the group key can derive it."""
    return hashlib.sha256(bytes.fromhex(group_key_hex) + _RELAY_INFO + b"-mailbox").hexdigest()


def relay_auth(group_key_hex: str) -> str:
    """Push/pull token: the server ever sees only sha256(token)."""
    return hmac.new(bytes.fromhex(group_key_hex), _RELAY_INFO + b"-auth",
                    hashlib.sha256).hexdigest()


def encrypt_blob(group_key_hex: str, payload: Any) -> dict:
    key = bytes.fromhex(group_key_hex)
    nonce = os.urandom(12)
    plaintext = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode("utf-8")
    ciphertext = AESGCM(key).encrypt(nonce, plaintext, _BLOB_AAD)
    return {"nonce": nonce.hex(), "ciphertext": ciphertext.hex()}


def decrypt_blob(group_key_hex: str, blob: Any) -> Any:
    """Decrypt one blob; ValueError when it is malformed or not ours."""
    if not isinstance(blob, dict):
        raise ValueError("relay blob is not an object")
    nonce_hex = blob.get("nonce")
    cipher_hex = blob.get("ciphertext")
    if not isinstance(nonce_hex, str) or not isinstance(cipher_hex, str):
        raise ValueError("relay blob is missing its fields")
    if len(nonce_hex) != 24 or len(cipher_hex) > MAX_CIPHERTEXT_CHARS or len(cipher_hex) % 2:
        raise ValueError("relay blob has bad field lengths")
    try:
        nonce = bytes.fromhex(nonce_hex)
        ciphertext = bytes.fromhex(cipher_hex)
        key = bytes.fromhex(group_key_hex)
        plaintext = AESGCM(key).decrypt(nonce, ciphertext, _BLOB_AAD)
        return json.loads(plaintext.decode("utf-8"))
    except Exception as exc:  # InvalidTag, decode errors, bad hex — all refuse alike
        raise ValueError("relay blob could not be decrypted with this group's key") from exc


def _validate_blob(blob: Any) -> Optional[str]:
    if not isinstance(blob, dict):
        return "blob must be an object"
    nonce = blob.get("nonce")
    cipher = blob.get("ciphertext")
    if not isinstance(nonce, str) or len(nonce) != 24:
        return "blob nonce is malformed"
    if not isinstance(cipher, str) or len(cipher) > MAX_CIPHERTEXT_CHARS or len(cipher) % 2:
        return "blob ciphertext is malformed"
    try:
        bytes.fromhex(nonce)
        bytes.fromhex(cipher)
    except ValueError:
        return "blob fields must be hex"
    return None


class _RelayState:
    """In-memory mailbox store; every access happens under the lock."""

    def __init__(self, max_blobs_per_mailbox: int = MAX_BLOBS_PER_MAILBOX):
        self.lock = threading.Lock()
        self.max_blobs = max_blobs_per_mailbox
        self.mailboxes: dict[str, list[dict]] = {}
        self.auth_hashes: dict[str, str] = {}
        self.rendezvous: dict[str, list[dict]] = {}
        self.next_id = 1

    def register_or_check(self, mailbox: str, auth: str) -> bool:
        """First PUSH registers the token; later presentations must match."""
        digest = sha256_hex(auth)
        with self.lock:
            expected = self.auth_hashes.get(mailbox)
            if expected is None:
                self.auth_hashes[mailbox] = digest
                self.mailboxes.setdefault(mailbox, [])
                return True
            return hmac.compare_digest(expected, digest)

    def check(self, mailbox: str, auth: str) -> bool:
        """Pulls never register: an unseen mailbox stays locked, so learning a
        mailbox id from the wire does not let anyone claim it."""
        with self.lock:
            expected = self.auth_hashes.get(mailbox)
            if expected is None:
                return False
            return hmac.compare_digest(expected, sha256_hex(auth))

    def store(self, mailbox: str, blobs: list[dict]) -> int:
        with self.lock:
            box = self.mailboxes.setdefault(mailbox, [])
            for blob in blobs:
                box.append({"id": self.next_id, "blob": blob})
                self.next_id += 1
            if len(box) > self.max_blobs:
                del box[: len(box) - self.max_blobs]
            return len(blobs)

    def fetch(self, mailbox: str, since: int) -> list[dict]:
        with self.lock:
            return [item for item in self.mailboxes.get(mailbox, [])
                    if item["id"] > since]

    def publish_hint(self, mailbox: str, hint: dict) -> None:
        """Keep a few fresh UDP hints per node (NAT mappings die quickly)."""
        with self.lock:
            peers = self.rendezvous.setdefault(mailbox, [])
            peers[:] = [item for item in peers
                        if item.get("node") != hint.get("node")]
            peers.append(hint)
            del peers[:-RENDEZVOUS_MAX_PER_NODE * 4]  # bounded overall

    def hints(self, mailbox: str) -> list[dict]:
        cutoff = time.time() - RENDEZVOUS_MAX_AGE
        with self.lock:
            return [dict(item) for item in self.rendezvous.get(mailbox, [])
                    if float(item.get("at", 0)) >= cutoff]


def sha256_hex(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


# ---- STUN (RFC 5389 binding, minimal) so peers can learn their public UDP
# ---- address without trusting anyone with anything but a mapped-address echo.

STUN_MAGIC = 0x2112A442
RENDEZVOUS_MAX_AGE = 120.0          # hints older than this are stale (NAT maps die fast)
RENDEZVOUS_MAX_PER_NODE = 3


def stun_is_request(datagram: bytes) -> bool:
    if len(datagram) < 20:
        return False
    msg_type, _length, cookie = struct.unpack("!HHI", datagram[:8])
    return msg_type == 0x0001 and cookie == STUN_MAGIC


def stun_response(request: bytes, mapped_ip: str, mapped_port: int) -> bytes:
    """RFC 5389 XOR-MAPPED-ADDRESS (our client only reads the fields back,
    but the wire format follows the standard so real clients can use us)."""
    txid = request[8:20]
    port = mapped_port ^ (STUN_MAGIC >> 16)
    ip_int = int.from_bytes(socket.inet_aton(mapped_ip), "big") ^ STUN_MAGIC
    attr = struct.pack("!HH", 0x0020, 8) + struct.pack("!H", port) + ip_int.to_bytes(4, "big")
    header = struct.pack("!HHI", 0x0101, len(attr), STUN_MAGIC) + txid
    return header + attr


def stun_parse_response(response: bytes) -> Optional[tuple[str, int]]:
    if len(response) < 20:
        return None
    msg_type, _length, cookie = struct.unpack("!HHI", response[:8])
    if msg_type != 0x0101 or cookie != STUN_MAGIC:
        return None
    offset = 20
    while offset + 4 <= len(response):
        attr_type, attr_len = struct.unpack("!HH", response[offset:offset + 4])
        value = response[offset + 4: offset + 4 + attr_len]
        if attr_type == 0x0020 and attr_len == 8:
            port = struct.unpack("!H", value[:2])[0] ^ (STUN_MAGIC >> 16)
            ip_int = int.from_bytes(value[2:6], "big") ^ STUN_MAGIC
            return socket.inet_ntoa(ip_int.to_bytes(4, "big")), port
        offset += 4 + attr_len + ((4 - attr_len % 4) % 4)
    return None


def stun_query(sock: socket.socket, server: str, port: int,
               timeout: float = 2.0) -> tuple[str, int]:
    """Binding request on an EXISTING socket — the caller's own UDP port, so
    the mapped address describes the socket that will later hole-punch."""
    txid = os.urandom(12)
    request = struct.pack("!HHI", 0x0001, 0, STUN_MAGIC) + txid
    previous = sock.gettimeout()
    try:
        sock.settimeout(timeout)
        sock.sendto(request, (server, port))
        while True:
            data, _addr = sock.recvfrom(2048)
            if len(data) >= 20 and data[8:20] == txid:
                mapped = stun_parse_response(data)
                if mapped:
                    return mapped
    except (socket.timeout, TimeoutError):
        pass
    finally:
        try:
            sock.settimeout(previous)
        except OSError:
            pass
    raise ValueError("The relay did not answer address discovery. "
                     "Falling back is possible; direct connection is not.")


def stun_request(server: str, port: int, timeout: float = 2.0) -> tuple[str, int]:
    """Standalone discovery on a throwaway socket (tests, diagnostics)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        return stun_query(sock, server, port, timeout)


class _RelayHandler(BaseHTTPRequestHandler):
    state: _RelayState  # injected by make_server
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):  # the relay keeps no access log
        return

    def _reply(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _mailbox_from(path: str) -> Optional[str]:
        parts = path.split("?")[0].strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["v1", "mail"] and len(parts[2]) == 64:
            try:
                bytes.fromhex(parts[2])
            except ValueError:
                return None
            return parts[2]
        return None

    def _post_rendezvous(self):
        mailbox = self._mailbox_from("/v1/mail/" + self.path.split("?")[0].rsplit("/", 1)[-1])
        if mailbox is None:
            return self._reply(404, {"error": "unknown relay route"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > 16_384:
            return self._reply(413, {"error": "rendezvous body is empty or too large"})
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            return self._reply(400, {"error": "rendezvous must be a JSON object"})
        auth = payload.get("auth")
        node = payload.get("node")
        udp_port = payload.get("udpPort")
        ip = self.client_address[0] if isinstance(self.client_address, tuple) else ""
        if (not isinstance(auth, str) or len(auth) != 64 or
                not isinstance(node, str) or len(node) != 64 or
                not isinstance(udp_port, int) or not (0 < udp_port < 65536) or
                not ip):
            return self._reply(400, {"error": "rendezvous fields are malformed"})
        if not self.state.register_or_check(mailbox, auth):
            return self._reply(403, {"error": "that mailbox requires the group's relay token"})
        self.state.publish_hint(mailbox, {"node": node, "ip": ip,
                                          "udpPort": udp_port, "at": time.time()})
        return self._reply(200, {"published": True, "ip": ip})

    def _get_rendezvous(self):
        mailbox = self._mailbox_from("/v1/mail/" + self.path.split("?")[0].rsplit("/", 1)[-1])
        if mailbox is None:
            return self._reply(404, {"error": "unknown relay route"})
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        auth = (query.get("auth") or [""])[0]
        if not isinstance(auth, str) or len(auth) != 64 or not self.state.check(mailbox, auth):
            return self._reply(403, {"error": "that mailbox requires the group's relay token"})
        return self._reply(200, {"peers": self.state.hints(mailbox)})

    def do_GET(self):
        if self.path.split("?")[0].startswith("/v1/rendezvous/"):
            return self._get_rendezvous()
        mailbox = self._mailbox_from(self.path)
        if mailbox is None:
            return self._reply(404, {"error": "unknown relay route"})
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        auth = (query.get("auth") or [""])[0]
        try:
            since = max(0, int((query.get("since") or ["0"])[0]))
        except ValueError:
            since = 0
        if not isinstance(auth, str) or len(auth) != 64 or not self.state.check(mailbox, auth):
            return self._reply(403, {"error": "that mailbox requires the group's relay token"})
        return self._reply(200, {"blobs": self.state.fetch(mailbox, since)})

    def do_RENDEZVOUS_GET(self):  # pragma: no cover - routed below
        pass

    def do_POST(self):
        if self.path.split("?")[0].startswith("/v1/rendezvous/"):
            return self._post_rendezvous()
        mailbox = self._mailbox_from(self.path)
        if mailbox is None:
            return self._reply(404, {"error": "unknown relay route"})
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length <= 0 or length > MAX_BODY_BYTES:
            return self._reply(413, {"error": "relay push body is empty or too large"})
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
            auth = payload.get("auth")
            blobs = payload.get("blobs")
        except (ValueError, UnicodeDecodeError):
            return self._reply(400, {"error": "relay push must be a JSON object"})
        if not isinstance(auth, str) or len(auth) != 64:
            return self._reply(403, {"error": "that mailbox requires the group's relay token"})
        if not isinstance(blobs, list) or not blobs or len(blobs) > MAX_BLOBS_PER_PUSH:
            return self._reply(400, {"error": f"send 1–{MAX_BLOBS_PER_PUSH} blobs per push"})
        for blob in blobs:
            problem = _validate_blob(blob)
            if problem:
                return self._reply(400, {"error": problem})
        if not self.state.register_or_check(mailbox, auth):
            return self._reply(403, {"error": "that mailbox requires the group's relay token"})
        self.state.store(mailbox, blobs)
        return self._reply(200, {"stored": len(blobs)})


class _RelayHTTPServer(ThreadingHTTPServer):
    """HTTP plus a UDP STUN listener on the same port number."""

    def __init__(self, address, handler):
        super().__init__(address, handler)
        self.stun_socket: socket.socket | None = None
        self._stun_stop = threading.Event()

    def start_stun(self) -> None:
        udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        udp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        udp.bind(self.server_address)
        udp.settimeout(0.3)
        self.stun_socket = udp

        def loop():
            while not self._stun_stop.is_set():
                try:
                    data, addr = udp.recvfrom(2048)
                except socket.timeout:
                    continue
                except OSError:
                    break
                if stun_is_request(data):
                    try:
                        udp.sendto(stun_response(data, addr[0], addr[1]), addr)
                    except OSError:
                        continue

        threading.Thread(target=loop, daemon=True).start()

    def server_close(self):
        self._stun_stop.set()
        if self.stun_socket is not None:
            try:
                self.stun_socket.close()
            except OSError:
                pass
        super().server_close()


def make_server(host: str = "0.0.0.0", port: int = 0,
                state: Optional[_RelayState] = None) -> _RelayHTTPServer:
    state = state or _RelayState()
    handler = type("BoundRelayHandler", (_RelayHandler,), {"state": state})
    server = _RelayHTTPServer((host, port), handler)
    server.relay_state = state  # type: ignore[attr-defined]
    server.start_stun()
    return server


def serve_in_thread(host: str = "127.0.0.1", port: int = 0):
    """Start a relay on a background thread; returns (server, base_url)."""
    server = make_server(host, port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://{host}:{server.server_address[1]}"


def main(argv: Optional[list[str]] = None) -> int:
    """`python -m app.relay --port 8899` — run a relay on this machine.

    It stores ciphertext it cannot read; put TLS in front of it before using it
    across the internet (mailbox ids must not travel in clear).
    """
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m app.relay",
        description="CNNbuddy's optional relay: store-and-forward of group-key "
                    "ciphertext only. It cannot read messages.")
    parser.add_argument("--host", default="0.0.0.0", help="bind address (default: all interfaces)")
    parser.add_argument("--port", type=int, default=8899, help="TCP port (default: 8899)")
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port)
    print(f"CNNbuddy relay listening on {args.host}:{args.server_address[1]} "
          f"({SERVER_VERSION}) — ciphertext only, no logs, no accounts.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nRelay stopped.")
    finally:
        server.server_close()
    return 0


class RelayClient:
    """Push/pull opaque blobs; friendly ValueErrors instead of tracebacks."""

    def __init__(self, base_url: str, timeout: float = 10.0):
        parsed = urllib.parse.urlparse(base_url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError("That relay address is not a valid http(s) URL.")
        if parsed.username or parsed.password:
            raise ValueError("Relay addresses must not contain a username or password.")
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def push(self, mailbox: str, auth: str, blobs: list[dict]) -> dict:
        body = json.dumps({"auth": auth, "blobs": blobs}).encode("utf-8")
        return self._request("POST", f"/v1/mail/{mailbox}", body)

    def pull(self, mailbox: str, auth: str, since: int = 0) -> list[dict]:
        result = self._request(
            "GET", f"/v1/mail/{mailbox}?auth={urllib.parse.quote(auth)}&since={int(since)}")
        blobs = result.get("blobs")
        if not isinstance(blobs, list):
            raise ValueError("The relay sent an unexpected answer.")
        return blobs

    def publish_hint(self, mailbox: str, auth: str, node: str, udp_port: int) -> dict:
        """Tell the relay this node's public UDP endpoint (IP comes from the
        relay's view of the connection, never from the caller)."""
        body = json.dumps({"auth": auth, "node": node,
                           "udpPort": int(udp_port)}).encode("utf-8")
        return self._request("POST", f"/v1/rendezvous/{mailbox}", body)

    def fetch_hints(self, mailbox: str, auth: str) -> list[dict]:
        result = self._request("GET", f"/v1/rendezvous/{mailbox}?auth={urllib.parse.quote(auth)}")
        peers = result.get("peers")
        if not isinstance(peers, list):
            raise ValueError("The relay sent an unexpected answer.")
        return peers

    def _request(self, method: str, path: str, body: Optional[bytes] = None) -> dict:
        request = urllib.request.Request(self.base_url + path, data=body, method=method)
        request.add_header("Content-Type", "application/json")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            try:
                message = json.loads(exc.read().decode("utf-8")).get("error", "")
            except Exception:
                message = ""
            raise ValueError(message or f"The relay refused the request ({exc.code}).") from exc
        except (urllib.error.URLError, OSError) as exc:
            raise ValueError("The relay could not be reached. Check the address and that it is running.") from exc

if __name__ == "__main__":  # pragma: no cover - manual entrypoint
    raise SystemExit(main())

"""Real-internet transport: UDP hole-punching first, relay as fallback.

The flow both computers run (everything unit-tested against local sockets;
across real home NATs it is a declared manual gate, not a claim):

  1. **Discover** — a STUN binding request on the very UDP socket that will
     punch, answered by the relay's UDP listener on the same port number.
  2. **Rendezvous** — publish that public (ip, port) to the relay under the
     group's capability mailbox (HMAC-gated); fetch the other members' fresh
     hints. The relay learns ip + port and nothing else.
  3. **Punch** — both sides fire HMAC-authenticated probes at each other's
     public address until a valid probe arrives (a cone NAT opens; a symmetric
     NAT or dead peer times out).
  4. **Exchange** — signed feed entries travel one per datagram, each HMAC'd
     under the group key the relay never has. Datagram loss is acceptable:
     the feed is idempotent, and the caller ALWAYS finishes with a relay
     push/pull round-trip so nothing is silently missing. Oversized entries
     (attachments) skip the direct path and ride the relay.
  5. **Fallback** — no peer hint, no answer, or punch timeout → the relay
     round-trip alone; the caller reports `path: "relay"` honestly.

Honest limit: datagrams are authenticated but not bound to a source address,
so a spoofed-source peer can only waste our time — every entry still carries
its author's Ed25519 signature and the hash chain, which the feed verifies
before anything becomes a message.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import socket
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse

from .relay import STUN_MAGIC, RelayClient, stun_query

PROBE = "probe"
ENTRY = "entry"
DONE = "done"
MAX_DIRECT_DATAGRAM = 1_100      # leave headroom under a conservative 1_400 MTU
PROBE_INTERVAL = 0.1


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def build_datagram(kind: str, mailbox: str, group_key_hex: str,
                   body: Any = None) -> bytes:
    """One authenticated UDP datagram: type + mailbox + nonce + HMAC + body."""
    nonce = str(time.time_ns())
    tag = hmac.new(bytes.fromhex(group_key_hex),
                   f"{kind}|{mailbox}|{nonce}|".encode() + _canonical(body or {}),
                   hashlib.sha256).hexdigest()
    return _canonical({"t": kind, "m": mailbox, "n": nonce, "h": tag, "b": body or {}})


def parse_datagram(raw: bytes, mailbox: str, group_key_hex: str) -> Optional[dict]:
    """Validate one datagram; anything foreign, forged or mistyped is None."""
    try:
        value = json.loads(raw.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(value, dict):
        return None
    kind, box, nonce, tag, body = (value.get("t"), value.get("m"), value.get("n"),
                                   value.get("h"), value.get("b"))
    if kind not in (PROBE, ENTRY, DONE) or box != mailbox:
        return None
    if not isinstance(nonce, str) or not isinstance(tag, str) or not isinstance(body, dict):
        return None
    expected = hmac.new(bytes.fromhex(group_key_hex),
                        f"{kind}|{mailbox}|{nonce}|".encode() + _canonical(body),
                        hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected, tag):
        return None
    return {"kind": kind, "body": body}


def exchange_direct(sock: socket.socket, peer_addr: tuple[str, int],
                    group_key_hex: str, mailbox: str, entries: list[dict],
                    on_entry: Callable[[dict], None], timeout: float = 2.5) -> dict:
    """Full-duplex punch + best-effort entry exchange on one UDP socket.

    Both peers run this concurrently and symmetrically: probe until the other
    side is heard, then send our entries (twice — cheap insurance) plus a
    done marker, while applying whatever arrives. Returns a summary; never
    raises for network reasons.
    """
    started = time.monotonic()
    deadline = started + timeout
    peer_seen = False
    passes = 0
    received = 0
    done_seen = False
    sent_total = 0
    sent_once = False
    probe_at = 0.0
    done_at = 0.0

    sock.settimeout(0.05)
    try:
        while time.monotonic() < deadline:
            now = time.monotonic()
            if not peer_seen and now >= probe_at:
                sock.sendto(build_datagram(PROBE, mailbox, group_key_hex), peer_addr)
                probe_at = now + PROBE_INTERVAL
            if peer_seen and sent_once and done_seen and passes >= 2:
                break
            if peer_seen and (not sent_once or (not done_seen and now >= done_at)):
                if not sent_once or passes < 2:
                    for entry in entries:
                        datagram = build_datagram(ENTRY, mailbox, group_key_hex, entry)
                        if len(datagram) <= MAX_DIRECT_DATAGRAM:
                            sock.sendto(datagram, peer_addr)
                            sent_total += 1
                    passes += 1
                    if passes >= 1:
                        sent_once = True
                if sent_once and (not done_seen or passes < 2):
                    sock.sendto(build_datagram(DONE, mailbox, group_key_hex), peer_addr)
                    done_at = now + 0.3
            try:
                raw, _addr = sock.recvfrom(4096)
            except (socket.timeout, TimeoutError):
                continue
            except OSError:
                break
            message = parse_datagram(raw, mailbox, group_key_hex)
            if message is None:
                continue
            if message["kind"] == PROBE:
                peer_seen = True
            elif message["kind"] == ENTRY:
                received += 1
                on_entry(message["body"])
            elif message["kind"] == DONE:
                done_seen = True
                peer_seen = True
        return {"peerSeen": peer_seen, "sent": sent_total, "received": received,
                "doneSeen": done_seen, "passes": passes}
    finally:
        try:
            sock.settimeout(None)
        except OSError:
            pass


def relay_url_parts(relay_url: str) -> tuple[str, int]:
    parsed = urlparse(relay_url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise ValueError("That relay address is not a valid http(s) URL.")
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    return parsed.hostname, port


def discover_and_publish(sock: socket.socket, relay_url: str, mailbox: str,
                         auth: str, node: str, timeout: float = 2.0) -> dict:
    """STUN on our punching socket, then publish the mapped endpoint.

    Returns {"ip", "udpPort"} from the relay's point of view, or raises
    ValueError when discovery fails (caller falls back to the relay path).
    """
    host, port = relay_url_parts(relay_url)
    mapped_ip, mapped_port = stun_query(sock, host, port, timeout=timeout)
    RelayClient(relay_url).publish_hint(mailbox, auth, node, mapped_port)
    return {"ip": mapped_ip, "udpPort": mapped_port}


def fresh_peer_hint(hints: list[dict], my_node: str, max_age: float = 90.0) -> Optional[dict]:
    """The newest hint that is not ours and not stale."""
    candidates = [hint for hint in hints
                  if isinstance(hint, dict)
                  and hint.get("node") != my_node
                  and isinstance(hint.get("udpPort"), int)
                  and isinstance(hint.get("ip"), str)
                  and time.time() - float(hint.get("at", 0)) <= max_age]
    if not candidates:
        return None
    return max(candidates, key=lambda hint: float(hint.get("at", 0)))


def punch_target_from_relay(sock: socket.socket, relay_url: str, mailbox: str,
                            auth: str, my_node: str, wait: float = 2.0,
                            poll: float = 0.2) -> Optional[dict]:
    """Wait (briefly) for another member to publish a fresh hint."""
    client = RelayClient(relay_url)
    deadline = time.monotonic() + wait
    while True:
        hint = fresh_peer_hint(client.fetch_hints(mailbox, auth), my_node)
        if hint is not None:
            return hint
        if time.monotonic() >= deadline:
            return None
        time.sleep(poll)

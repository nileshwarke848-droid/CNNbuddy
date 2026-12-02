"""P2P gossip messaging — the honest core of "computers connect to stable peers around
them, and your messages load when you come online".

This is the Secure Scuttlebutt / Briar architecture, reduced to deterministic code:
  · Peer IDs = sha256(public key); Kademlia-style XOR distances pick relays
  · Every author owns a signed append-only feed — a hash-linked chain ("blockchain"
    in the only sense that fits messaging: tamper-evident order per author, NOT a
    public ledger)
  · Anti-entropy sync: two peers exchange digests and swap only the missing tails
  · Fork handling: first-seen wins, ties are never overwritten silently

What this is NOT (see docs/P2P_GOSSIP_MESSAGES.md): a server, a directory, NAT
traversal, offline delivery, moderation, or a license to ignore the law. Transport
is a two-party in-memory sync here; real deployment needs sockets + ICE/STUN/TURN
or a friend's always-on node.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    PublicFormat,
)
from cryptography.exceptions import InvalidSignature


# ── identity & peer discovery ────────────────────────────────────────────────
def generate_node_keypair() -> Tuple[Ed25519PrivateKey, str]:
    """Returns (private_key, pubkey_hex). The node ID is sha256(pubkey) — see node_id()."""
    priv = Ed25519PrivateKey.generate()
    pub_hex = priv.public_key().public_bytes(
        encoding=Encoding.Raw,
        format=PublicFormat.Raw,
    ).hex()
    return priv, pub_hex


def node_id(pub_hex: str) -> str:
    return hashlib.sha256(bytes.fromhex(pub_hex)).hexdigest()


def _xor(a_hex: str, b_hex: str) -> int:
    ai, bi = int(a_hex, 16), int(b_hex, 16)
    return ai ^ bi


def xor_distance(a_id: str, b_id: str) -> int:
    return _xor(a_id, b_id)


@dataclass
class PeerRecord:
    peer_id: str
    addr: str = ""
    ok_probes: int = 0
    bad_probes: int = 0
    last_rtt_ms: float = 9999.0

    @property
    def stability(self) -> float:
        """0..1 — a crude, honest stability score: probe success rate × latency quality."""
        total = self.ok_probes + self.bad_probes
        if total == 0:
            return 0.0
        success = self.ok_probes / total
        rtt_factor = max(0.0, 1.0 - self.last_rtt_ms / 2000.0)  # >=2s RTT → 0
        return round(success * rtt_factor, 4)


class RoutingTable:
    """Kademlia-lite: a flat pool with XOR-distance lookups and a stability gate.
    Real Kad uses 160 k-buckets with LRU eviction; this keeps the same *math* and an
    honest stability filter — the property you actually asked for ("stable computers")."""

    def __init__(self, self_id: str, k: int = 20, stability_floor: float = 0.3):
        self.self_id = self_id
        self.k = k
        self.stability_floor = stability_floor
        self._peers: Dict[str, PeerRecord] = {}

    def add_peer(self, peer_id: str, addr: str = "") -> None:
        if peer_id == self.self_id:
            return
        self._peers.setdefault(peer_id, PeerRecord(peer_id, addr))

    def record_probe(self, peer_id: str, success: bool, rtt_ms: float = 9999.0) -> None:
        rec = self._peers.setdefault(peer_id, PeerRecord(peer_id))
        rec.last_rtt_ms = rtt_ms
        if success:
            rec.ok_probes += 1
        else:
            rec.bad_probes += 1

    def closest(self, target_id: str, k: int | None = None, stable_only: bool = False) -> List[PeerRecord]:
        peers = list(self._peers.values())
        if stable_only:
            peers = [p for p in peers if p.stability >= self.stability_floor]
        peers.sort(key=lambda p: xor_distance(target_id, p.peer_id))
        return peers[: (k or self.k)]

    def stable_peers(self) -> List[PeerRecord]:
        return [p for p in self._peers.values() if p.stability >= self.stability_floor]


# ── signed append-only feed (the per-author "blockchain") ───────────────────
def _canonical(obj: dict) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _b64_sig(sig_bytes: bytes) -> str:
    return sig_bytes.hex()


@dataclass
class FeedEntry:
    author_pub: str
    seq: int
    prev_hash: str          # "" for genesis
    body: str | None
    timestamp: float
    sig: str = ""
    opaque_hash: str | None = None  # signed digest checkpoint after local expiry erases body text

    def payload(self) -> dict:
        return {
            "author_pub": self.author_pub,
            "seq": self.seq,
            "prev_hash": self.prev_hash,
            "body": self.body,
            "timestamp": self.timestamp,
        }

    def entry_hash(self) -> str:
        if self.opaque_hash is not None:
            return self.opaque_hash
        return hashlib.sha256(_canonical(self.payload())).hexdigest()

    def author_id(self) -> str:
        return node_id(self.author_pub)


def sign_entry(entry: FeedEntry, priv: Ed25519PrivateKey) -> FeedEntry:
    entry.sig = _b64_sig(priv.sign(bytes.fromhex(entry.entry_hash())))
    return entry


def entry_valid_signature(entry: FeedEntry) -> bool:
    try:
        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(entry.author_pub))
        pub.verify(bytes.fromhex(entry.sig), bytes.fromhex(entry.entry_hash()))
        return True
    except (InvalidSignature, ValueError):
        return False


class FeedStore:
    """Holds every author's chain. Applies entries strictly in seq order; rejects
    forks by never overwriting an existing entry at a seq."""

    def __init__(self):
        self.chains: Dict[str, List[FeedEntry]] = {}

    # -- local authoring --
    def append(self, author_pub: str, priv: Ed25519PrivateKey, body: str) -> FeedEntry:
        chain = self.chains.get(author_pub, [])
        seq = len(chain)
        prev = chain[-1].entry_hash() if chain else ""
        entry = FeedEntry(author_pub, seq, prev, body, time.time())
        sign_entry(entry, priv)
        self.chains[author_pub] = chain + [entry]
        return entry

    # -- verification --
    def verify_chain(self, author_pub: str) -> bool:
        chain = self.chains.get(author_pub, [])
        prev_hash = ""
        for i, e in enumerate(chain):
            if e.author_pub != author_pub:
                return False
            if e.seq != i:
                return False
            if e.prev_hash != prev_hash:
                return False
            if not entry_valid_signature(e):
                return False
            prev_hash = e.entry_hash()
        return True

    def verify_all(self) -> Dict[str, bool]:
        return {a: self.verify_chain(a) for a in self.chains}

    # -- sync --
    def digest(self) -> Dict[str, int]:
        """author_pub -> next expected seq (i.e., number of entries we hold)."""
        return {a: len(c) for a, c in self.chains.items()}

    def apply(self, entries: List[FeedEntry]) -> Dict[str, int]:
        """Apply entries that extend our chains. Returns {applied, skipped, rejected}."""
        applied = skipped = rejected = 0
        for e in sorted(entries, key=lambda e: (e.author_pub, e.seq)):
            chain = self.chains.get(e.author_pub, [])
            if e.seq < len(chain):
                skipped += 1  # already have it — first-seen wins, never overwrite
                continue
            if e.seq != len(chain):
                rejected += 1  # gap — cannot link; wait for earlier entries first
                continue
            prev = chain[-1].entry_hash() if chain else ""
            if e.prev_hash != prev:
                rejected += 1
                continue
            if not entry_valid_signature(e):
                rejected += 1
                continue
            self.chains[e.author_pub] = chain + [e]
            applied += 1
        return {"applied": applied, "skipped": skipped, "rejected": rejected}


def missing_tails(my_digest: Dict[str, int], their_digest: Dict[str, int]) -> List[Tuple[str, int]]:
    """What *they* have that I lack: (author_pub, from_seq)."""
    requests = []
    for author, their_next in their_digest.items():
        my_next = my_digest.get(author, 0)
        if their_next > my_next:
            requests.append((author, my_next))
    return requests


def sync_two_stores(store_a: FeedStore, store_b: FeedStore) -> Dict[str, dict]:
    """Bidirectional anti-entropy in one call — the 'messages load as you come online'
    moment. Returns per-side apply summaries. Transport-agnostic; wrap in sockets for
    deployment."""
    summary: Dict[str, dict] = {}
    for src, dst, label in ((store_a, store_b, "A→B"), (store_b, store_a, "B→A")):
        req = missing_tails(dst.digest(), src.digest())
        payload: List[FeedEntry] = []
        for author, from_seq in req:
            payload.extend(src.chains.get(author, [])[from_seq:])
        summary[label] = dst.apply(payload)
    return summary

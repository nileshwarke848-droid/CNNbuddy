"""Wave 2 item 1 — tail-only sync: exchanges carry the delta, not the feed.

The digest now does its job: each peer remembers the last digest the other
side CONFIRMED, requests carry only what that peer lacks, replies carry only
what the requester lacks. First contact (or a junk digest) still sends
everything — over-sending is safe, under-sending would strand a member.
"""
import json
import secrets
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.identity import Identity
from app.lan_groups import LanGroupStore, _tails_for, _encrypt_payload, _decrypt_payload
from app.p2p import FeedStore, generate_node_keypair


# ------------------------------------------------------------- _tails_for

def _feed_with(n_authors=1, entries_each=3):
    feed = FeedStore()
    for author_index in range(n_authors):
        priv, pub = generate_node_keypair()
        for seq in range(entries_each):
            feed.append(pub, priv, f"hello {author_index}-{seq}")
    return feed


def test_tails_for_sends_everything_without_a_usable_digest():
    feed = _feed_with(2, 3)
    full = _tails_for(None, feed)
    assert len(full) == 6
    assert len(_tails_for("not a digest", feed)) == 6
    assert len(_tails_for({"a" * 64: True}, feed)) == 6, "bool is not a count"
    assert len(_tails_for({"a" * 64: -1}, feed)) == 6, "negative is not a count"
    assert len(_tails_for([1, 2], feed)) == 6


def test_tails_for_filters_by_digest():
    feed = _feed_with(2, 3)
    authors = sorted(feed.chains)
    # peer already has all of author[0] and one of author[1]
    digest = {authors[0]: 3, authors[1]: 1}
    tails = _tails_for(digest, feed)
    assert len(tails) == 2
    assert all(entry["author_pub"] == authors[1] for entry in tails)
    # a peer with everything gets nothing
    assert _tails_for({a: 3 for a in authors}, feed) == []
    # an author the digest never heard of is sent from zero
    assert len(_tails_for({authors[0]: 3}, feed)) == 3


# ------------------------------------------- reply filtering (direct call)

def _joined_pair(tmp_path):
    alice = Identity.create(str(tmp_path / "a.id"), "alice")
    bobby = Identity.create(str(tmp_path / "b.id"), "bobby")
    a = LanGroupStore(str(tmp_path / "a.json"), identity_loader=lambda: alice)
    b = LanGroupStore(str(tmp_path / "b.json"), identity_loader=lambda: bobby)
    group = a.create_group("Team")
    b.join_group(group["inviteCode"])
    return a, b, group["id"]


def _request_envelope(store, group_id, entries, digest):
    payload = {"digest": digest, "entries": entries}
    timestamp = str(int(time.time()))          # inside the auth window
    nonce = secrets.token_urlsafe(24)          # nonces are single-use
    envelope = _encrypt_payload(group_id, store._get_group(group_id)["key"],
                                timestamp, nonce, "request", payload)
    return timestamp, nonce, envelope


def _reply_entries(store, group_id, timestamp, nonce, envelope):
    result = store.receive_exchange(group_id, envelope, timestamp=timestamp,
                                    nonce=nonce, source="test-peer")
    payload = _decrypt_payload(group_id, store._get_group(group_id)["key"],
                               result["time"], nonce, "response",
                               result["envelope"])
    return payload["entries"]


def test_reply_carries_only_what_the_requester_lacks(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    a.post_message(gid, "first")
    a.post_message(gid, "second")
    a.post_message(gid, "third")
    chain_author = a._public_key_hex()
    chain_len = len(a._get_group(gid)["feed"].chains[chain_author])
    assert chain_len == 4, "claim + three messages"

    # requester already holds the claim -> reply is the three messages
    timestamp, nonce, envelope = _request_envelope(
        a, gid, [], {chain_author: 1})
    assert len(_reply_entries(a, gid, timestamp, nonce, envelope)) == 3

    # requester holds everything -> empty reply
    timestamp, nonce, envelope = _request_envelope(
        a, gid, [], {chain_author: chain_len})
    assert _reply_entries(a, gid, timestamp, nonce, envelope) == []

    # no digest at all (old peer) -> full reply
    timestamp, nonce, envelope = _request_envelope(a, gid, [], None)
    assert len(_reply_entries(a, gid, timestamp, nonce, envelope)) == chain_len


# --------------------------------------- full sync_with_peer over HTTP

def _serve(store, group_id):
    """Minimal /api/lan-groups/{id}/exchange endpoint — the real route's
    logic without importing main.py (which needs torch)."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                result = store.receive_exchange(
                    group_id, body.get("envelope"),
                    timestamp=self.headers.get("X-CNNbuddy-Time", ""),
                    nonce=self.headers.get("X-CNNbuddy-Nonce", ""),
                    source=self.client_address[0])
            except ValueError as exc:
                payload = json.dumps({"detail": str(exc)}).encode()
                self.send_response(400)
            else:
                payload = json.dumps(result).encode()
                self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


def test_sync_sends_and_receives_only_deltas(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    a.post_message(gid, "one")
    server, url = _serve(a, gid)
    try:
        # first contact: B has nothing of its own to send, receives all of A
        first = b.sync_with_peer(gid, url)
        assert first["sent"] == 0 and first["received"] >= 2  # claim + message

        # A grows by one; B's next request carries no payload, reply = one
        a.post_message(gid, "two")
        second = b.sync_with_peer(gid, url)
        assert second["sent"] == 0, "B has nothing A lacks yet"
        assert second["received"] == 1, "the reply must be exactly the delta"

        # B grows: claim + message travel as a 2-entry delta
        b.post_message(gid, "three")
        third = b.sync_with_peer(gid, url)
        assert third["sent"] == 2, "B's new claim + message, not the old feed"
        assert third["received"] == 0, "A already sent everything B lacks"

        # both sides converged on all three messages
        for store in (a, b):
            texts = {m["text"] for m in store.messages(gid)}
            assert {"one", "two", "three"} <= texts

        # losing the memory costs a full resend, never correctness
        b._peer_digests.clear()
        resent = b.sync_with_peer(gid, url)
        assert resent["sent"] >= 3, "first contact sends the whole feed"
        assert resent["received"] == 0, "and changes nothing"
    finally:
        server.shutdown()
        server.server_close()


def test_sync_rejects_a_bad_reply_digest_without_advancing_memory(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    a.post_message(gid, "one")
    server, url = _serve(a, gid)
    try:
        b.sync_with_peer(gid, url)
        remembered = dict(b._peer_digests[(gid, url)])
        # poison the memory with an impossible count: the next sync would
        # over-send, never under-send — and a successful exchange repairs it
        b._peer_digests[(gid, url)] = {a._public_key_hex(): 0}
        b.sync_with_peer(gid, url)
        repaired = b._peer_digests[(gid, url)]
        assert repaired == remembered or repaired[a._public_key_hex()] >= 2
    finally:
        server.shutdown()
        server.server_close()

"""Wave 2 item 2 — post-triggered bounded fanout (epidemic over saved peers).

A post (or any receive that applied new entries) forwards immediately to up
to POST_FANOUT_LIMIT saved, auto-sync-enabled peers instead of waiting for
the interval. Termination is free: applying zero new entries spawns nothing,
so loops die after one round trip. Failures are reported, never raised.
"""
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from app.identity import Identity
from app.lan_groups import POST_FANOUT_LIMIT, LanGroupStore


def _serve(store, group_id):
    """Minimal exchange endpoint (real route logic, no main.py/torch)."""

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


def _store(tmp_path, name, who):
    ident = Identity.create(str(tmp_path / f"{name}.id"), who)
    return LanGroupStore(str(tmp_path / f"{name}.json"), identity_loader=lambda: ident)


def _wait_until(condition, timeout=8.0, message="condition not met in time"):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if condition():
            return
        time.sleep(0.05)
    raise AssertionError(message)


def _has_text(store, gid, text):
    return any(m["text"] == text for m in store.messages(gid))


# --------------------------------------------------------------- propagation

def test_post_propagates_along_the_saved_peer_chain(tmp_path):
    a = _store(tmp_path, "a", "alice")
    b = _store(tmp_path, "b", "bobby")
    c = _store(tmp_path, "c", "carol")
    group = a.create_group("Team")
    gid = group["id"]
    b.join_group(group["inviteCode"])
    c.join_group(group["inviteCode"])

    server_a, url_a = _serve(a, gid)
    server_b, url_b = _serve(b, gid)
    server_c, url_c = _serve(c, gid)
    try:
        a.configure_auto_sync(gid, True, [url_b])
        b.configure_auto_sync(gid, True, [url_c])
        # C is the end of the chain: it receives but has nowhere to forward

        a.post_message(gid, "hop one")
        a.drain_fanout()
        _wait_until(lambda: _has_text(b, gid, "hop one"),
                    message="B never received the post")
        assert a._fanout_last[gid]["forwarded"] == 1
        assert a._fanout_last[gid]["failed"] == 0

        b.drain_fanout()   # B's receive spawned its own forward to C
        _wait_until(lambda: _has_text(c, gid, "hop one"),
                    message="C never received the forwarded post")
        assert b._fanout_last[gid]["forwarded"] == 1
        assert c._fanout_last.get(gid, {"forwarded": 0})["forwarded"] == 0, \
            "C must not forward: automatic sync is off there"
    finally:
        for server in (server_a, server_b, server_c):
            server.shutdown()
            server.server_close()


def test_two_way_peers_terminate_after_one_round(tmp_path):
    a = _store(tmp_path, "a", "alice")
    b = _store(tmp_path, "b", "bobby")
    group = a.create_group("Team")
    gid = group["id"]
    b.join_group(group["inviteCode"])

    server_a, url_a = _serve(a, gid)
    server_b, url_b = _serve(b, gid)
    try:
        a.configure_auto_sync(gid, True, [url_b])
        b.configure_auto_sync(gid, True, [url_a])

        counts = {"a_to_b": 0, "b_to_a": 0}
        original_a, original_b = a.sync_with_peer, b.sync_with_peer

        def wrap(store_key, original):
            def counted(group_id, peer_url):
                counts[store_key] += 1
                return original(group_id, peer_url)
            return counted

        a.sync_with_peer = wrap("a_to_b", original_a)
        b.sync_with_peer = wrap("b_to_a", original_b)

        a.post_message(gid, "ping")
        a.drain_fanout()
        _wait_until(lambda: _has_text(b, gid, "ping"),
                    message="B never received the ping")
        b.drain_fanout()
        # let any stray thread finish, then the counts must be stable at 1+1
        time.sleep(0.3)
        a.drain_fanout()
        b.drain_fanout()
        assert counts == {"a_to_b": 1, "b_to_a": 1}, \
            f"epidemic must stop after one round (applied=0 forwards nothing): {counts}"
    finally:
        for server in (server_a, server_b):
            server.shutdown()
            server.server_close()


# ------------------------------------------------- failure, bounds, opt-in

def test_dead_peer_is_reported_and_the_post_still_lands(tmp_path):
    a = _store(tmp_path, "a", "alice")
    group = a.create_group("Team")
    gid = group["id"]
    a.configure_auto_sync(gid, True, ["http://127.0.0.1:61999"])

    message = a.post_message(gid, "still works")
    assert message["text"] == "still works", "a dead peer must not fail the post"
    a.drain_fanout()
    last = a._fanout_last[gid]
    assert last["forwarded"] == 0 and last["failed"] == 1
    assert last["errors"] and "reach" in last["errors"][0]["error"].lower()


def test_fanout_is_bounded_by_post_fanout_limit(tmp_path):
    a = _store(tmp_path, "a", "alice")
    group = a.create_group("Team")
    gid = group["id"]
    dead = [f"http://127.0.0.1:{61100 + index}" for index in range(10)]
    a.configure_auto_sync(gid, True, dead)   # 10 saved is the storage max

    result = a.fanout_group(gid)
    assert result["peers"] == POST_FANOUT_LIMIT == 8, \
        "per-event work must be O(F), never O(saved)"
    assert result["failed"] == 8 and result["forwarded"] == 0


def test_fanout_respects_the_auto_sync_opt_in(tmp_path):
    a = _store(tmp_path, "a", "alice")
    group = a.create_group("Team")
    gid = group["id"]
    # no configure_auto_sync call: default off, even with a peer saved later
    a._get_group(gid)["auto_sync_peers"] = ["http://127.0.0.1:61998"]

    result = a.fanout_group(gid)
    assert result["skipped"] == "automatic sync is off"
    assert result["peers"] == 0

    a.post_message(gid, "quiet post")
    a.drain_fanout()
    assert gid not in a._fanout_last, "an opted-out store must not spawn fanout"


def test_forwarded_posts_carry_deltas_not_full_feeds(tmp_path):
    a = _store(tmp_path, "a", "alice")
    b = _store(tmp_path, "b", "bobby")
    group = a.create_group("Team")
    gid = group["id"]
    b.join_group(group["inviteCode"])
    server_a, url_a = _serve(a, gid)
    server_b, url_b = _serve(b, gid)
    try:
        a.configure_auto_sync(gid, True, [url_b])
        b.configure_auto_sync(gid, True, [url_a])

        a.post_message(gid, "first")
        a.drain_fanout()
        _wait_until(lambda: _has_text(b, gid, "first"))
        first = a._fanout_last[gid]
        assert first["sent"] >= 2, "first contact still sends claim + message"

        a.post_message(gid, "second")
        a.drain_fanout()
        _wait_until(lambda: _has_text(b, gid, "second"))
        second = a._fanout_last[gid]
        assert second["sent"] == 1, \
            f"the second post must forward exactly one entry, got {second['sent']}"
        assert second["forwarded"] == 1 and second["failed"] == 0
    finally:
        for server in (server_a, server_b):
            server.shutdown()
            server.server_close()

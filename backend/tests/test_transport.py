"""Tests for real-internet transport: STUN, rendezvous, punch exchange.

Everything runs against local sockets on this machine — the real-home-NAT
run stays a manual gate (see MANUAL_TEST_CHECKLIST item 34).
"""
import socket
import threading
import time

from app import transport
from app.lan_groups import LanGroupStore
from app.relay import RelayClient, make_server, serve_in_thread
from app.transport import (
    build_datagram,
    discover_and_publish,
    exchange_direct,
    fresh_peer_hint,
    parse_datagram,
    stun_query,
)


def _start_relay():
    return serve_in_thread("127.0.0.1", 0)


def _joined_pair(tmp_path):
    """Two stores that share a group (B joined through A's invite)."""
    a = LanGroupStore(tmp_path / "a")
    b = LanGroupStore(tmp_path / "b")
    group = a.create_group("Team")
    b.join_group(group["inviteCode"])
    return a, b, group["id"]


# ---------------------------------------------------------------- STUN

def test_stun_binding_answered_by_the_relay_udp_socket():
    server, url = _start_relay()
    try:
        port = server.server_address[1]
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("", 0))
            my_port = sock.getsockname()[1]
            ip, mapped_port = stun_query(sock, "127.0.0.1", port, timeout=3.0)
        assert ip == "127.0.0.1"
        assert mapped_port == my_port, "mapped port must be OUR punching port"
    finally:
        server.shutdown()
        server.server_close()


def test_stun_failure_is_a_plain_value_error():
    # A closed port: no answer → ValueError, never a hang.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.bind(("", 0))
        try:
            stun_query(sock, "127.0.0.1", 9, timeout=0.3)
            raised = False
        except ValueError as exc:
            raised = True
            assert "address discovery" in str(exc)
    assert raised


# ---------------------------------------------------------- rendezvous

def test_rendezvous_publish_fetch_and_auth():
    server, url = _start_relay()
    try:
        client = RelayClient(url)
        box = "b" * 64
        auth = "a" * 64
        client.publish_hint(box, auth, "n" * 64, 4242)
        peers = client.fetch_hints(box, auth)
        assert len(peers) == 1
        assert peers[0]["node"] == "n" * 64
        assert peers[0]["udpPort"] == 4242
        assert peers[0]["ip"] == "127.0.0.1"      # relay's view, not a claim
        assert time.time() - peers[0]["at"] < 5
        # a wrong token learns nothing
        try:
            client.fetch_hints(box, "f" * 64)
            raised = False
        except ValueError as exc:
            raised = True
            assert "relay token" in str(exc)
        assert raised
        # malformed publish is refused before any state changes
        try:
            client._request("POST", f"/v1/rendezvous/{box}",
                            b'{"auth": "short"}')
            raised = False
        except ValueError:
            raised = True
        assert raised
    finally:
        server.shutdown()
        server.server_close()


def test_fresh_peer_hint_filters_own_and_stale_nodes():
    now = time.time()
    hints = [
        {"node": "me", "ip": "9.9.9.9", "udpPort": 1, "at": now},
        {"node": "old", "ip": "1.1.1.1", "udpPort": 2, "at": now - 500},
        {"node": "friend", "ip": "2.2.2.2", "udpPort": 3, "at": now - 5},
        {"node": "newer", "ip": "3.3.3.3", "udpPort": 4, "at": now - 1},
    ]
    picked = fresh_peer_hint(hints, my_node="me")
    assert picked["node"] == "newer"
    assert fresh_peer_hint(hints[:2], my_node="me") is None


def test_discover_and_publish_reports_the_mapped_endpoint():
    server, url = _start_relay()
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.bind(("", 0))
            endpoint = discover_and_publish(sock, url, "c" * 64, "d" * 64,
                                            "e" * 64, timeout=3.0)
        assert endpoint["ip"] == "127.0.0.1"
        assert 0 < endpoint["udpPort"] < 65536
        peers = RelayClient(url).fetch_hints("c" * 64, "d" * 64)
        assert peers and peers[0]["udpPort"] == endpoint["udpPort"]
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------- datagrams

def test_datagrams_are_key_and_mailbox_bound():
    box = "a" * 64
    key = "11" * 32
    raw = build_datagram(transport.ENTRY, box, key, {"seq": 3})
    assert parse_datagram(raw, box, key)["body"] == {"seq": 3}
    assert parse_datagram(raw, box, "22" * 32) is None, "wrong key must fail"
    assert parse_datagram(raw, "b" * 64, key) is None, "wrong mailbox must fail"
    tampered = raw.replace(b'"seq":3', b'"seq":4')
    assert parse_datagram(tampered, box, key) is None, "tampered body must fail"
    assert parse_datagram(b"not json", box, key) is None


# ------------------------------------------------------- punch exchange

def test_exchange_direct_moves_entries_both_ways():
    key = "33" * 32
    box = "f" * 64
    alice = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    bob = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    alice.bind(("127.0.0.1", 0))
    bob.bind(("127.0.0.1", 0))
    got_a, got_b = [], []
    results = {}

    def run(name, sock, peer, entries, sink):
        results[name] = exchange_direct(
            sock, peer, key, box, entries,
            lambda body: sink.append(body), timeout=4.0)

    ta = threading.Thread(target=run, args=(
        "a", alice, bob.getsockname(), [{"who": "a1"}, {"who": "a2"}], got_b))
    tb = threading.Thread(target=run, args=(
        "b", bob, alice.getsockname(), [{"who": "b1"}], got_a))
    ta.start(); tb.start()
    ta.join(8); tb.join(8)
    alice.close(); bob.close()

    assert results["a"]["peerSeen"] and results["b"]["peerSeen"]
    assert {entry["who"] for entry in got_a} == {"a1", "a2"}
    assert {entry["who"] for entry in got_b} == {"b1"}
    assert results["a"]["received"] == 1 and results["b"]["received"] == 2


def test_exchange_ignores_foreign_datagrams():
    key = "44" * 32
    box = "g" * 64
    listener = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    listener.bind(("127.0.0.1", 0))
    attacker = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # hostile traffic: wrong key, garbage, wrong mailbox
    attacker.sendto(build_datagram(transport.ENTRY, box, "55" * 32,
                                   {"evil": True}), listener.getsockname())
    attacker.sendto(b"\x00\xffgarbage", listener.getsockname())
    attacker.sendto(build_datagram(transport.ENTRY, "h" * 64, key,
                                   {"evil": True}), listener.getsockname())
    got = []
    summary = exchange_direct(listener, ("127.0.0.1", 9), key, box, [],
                              lambda body: got.append(body), timeout=0.5)
    listener.close(); attacker.close()
    assert got == [], "forged entries must never be applied"
    assert summary["received"] == 0


# ------------------------------------------------------------- sync_real

def test_sync_real_direct_then_relay_roundtrip(tmp_path):
    server, url = _start_relay()
    try:
        a, b, gid = _joined_pair(tmp_path)
        a.post_message(gid, "hello over the real path")

        results = {}
        def sync(name, store):
            results[name] = store.sync_real(gid, url, timeout=6.0,
                                            punch_timeout=3.0)
        ta = threading.Thread(target=sync, args=("a", a))
        tb = threading.Thread(target=sync, args=("b", b))
        ta.start(); tb.start()
        ta.join(15); tb.join(15)

        for name in ("a", "b"):
            r = results[name]
            assert r["path"] in {"direct", "relay"}
            assert r["relay"]["push"]["pushed"] >= 1
            assert r["relay"]["pull"]["applied"] >= 0
            assert r["direct"] is None or r["direct"]["peerSeen"]
        # both stores converge on the message regardless of which path
        for store in (a, b):
            body = store.messages(gid)[-1]
            assert body["text"] == "hello over the real path"
        # on loopback the punch should have worked
        assert results["a"]["path"] == "direct"
        assert results["b"]["path"] == "direct"
        # A's message crossed the punch directly (B had nothing of its own
        # to send yet — it learns the rest from the relay round-trip).
        assert results["b"]["direct"]["received"] >= 1
        assert results["b"]["direct"]["applied"] >= 1
    finally:
        server.shutdown()
        server.server_close()


def test_sync_real_falls_back_to_relay_without_a_peer(tmp_path):
    server, url = _start_relay()
    try:
        store = LanGroupStore(tmp_path / "solo")
        gid = store.create_group("Solo")["id"]
        store.post_message(gid, "only me here")
        result = store.sync_real(gid, url, timeout=2.0, punch_timeout=1.0)
        assert result["path"] == "relay", "no peer hint → relay, honestly"
        assert result["direct"] is None
        assert result["relay"]["push"]["pushed"] >= 1
        pulled = result["relay"]["pull"]
        assert pulled["applied"] + pulled["skipped"] >= 1
    finally:
        server.shutdown()
        server.server_close()


def test_sync_real_with_dead_relay_fails_loudly(tmp_path):
    store = LanGroupStore(tmp_path / "nobody")
    gid = store.create_group("G")["id"]
    store.post_message(gid, "hi")
    try:
        store.sync_real(gid, "http://127.0.0.1:9", timeout=1.0,
                        punch_timeout=0.5)
        raised = False
    except (ValueError, OSError) as exc:
        raised = True
        assert str(exc), "the failure must say what went wrong"
    assert raised, "a dead relay must not be reported as a successful sync"

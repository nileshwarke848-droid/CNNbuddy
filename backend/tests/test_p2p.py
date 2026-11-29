import hashlib

import pytest

from app import p2p


# ── xor distance & routing table ─────────────────────────────────────────────
def test_xor_distance_properties():
    a = hashlib.sha256(b"alice").hexdigest()
    b = hashlib.sha256(b"bob").hexdigest()
    assert p2p.xor_distance(a, a) == 0
    assert p2p.xor_distance(a, b) == p2p.xor_distance(b, a)


def test_routing_table_finds_closest_peers():
    me = hashlib.sha256(b"me").hexdigest()
    table = p2p.RoutingTable(me, k=5)
    import secrets
    for i in range(50):
        pid = hashlib.sha256(f"peer-{i}".encode()).hexdigest()
        table.add_peer(pid, f"10.0.0.{i}")
    closest = table.closest(me, k=5)
    assert len(closest) == 5
    dists = [p2p.xor_distance(me, p.peer_id) for p in closest]
    assert dists == sorted(dists)


def test_routing_table_stability_gate():
    me = hashlib.sha256(b"me").hexdigest()
    table = p2p.RoutingTable(me, k=10, stability_floor=0.3)
    good = hashlib.sha256(b"good").hexdigest()
    flaky = hashlib.sha256(b"flaky").hexdigest()
    table.add_peer(good, "10.0.0.1")
    table.add_peer(flaky, "10.0.0.2")
    for _ in range(8):
        table.record_probe(good, success=True, rtt_ms=40)
        table.record_probe(flaky, success=False, rtt_ms=9000)
    stable = table.stable_peers()
    assert [p.peer_id for p in stable] == [good]


# ── feed authoring & verification ─────────────────────────────────────────────
def test_append_and_verify_chain():
    priv, pub = p2p.generate_node_keypair()
    store = p2p.FeedStore()
    store.append(pub, priv, "hello from the mesh")
    store.append(pub, priv, "second message")
    assert p2p.node_id(pub) == hashlib.sha256(bytes.fromhex(pub)).hexdigest()
    assert store.verify_all()[pub]


def test_chain_rejects_tampering():
    priv, pub = p2p.generate_node_keypair()
    store = p2p.FeedStore()
    store.append(pub, priv, "original")
    store.chains[pub][0] = p2p.FeedEntry(pub, 0, "", "forged", store.chains[pub][0].timestamp,
                                         store.chains[pub][0].sig)
    assert not store.verify_chain(pub)


def test_apply_rejects_unsigned_or_gap_entries():
    priv, pub = p2p.generate_node_keypair()
    src, dst = p2p.FeedStore(), p2p.FeedStore()
    e1 = src.append(pub, priv, "one")
    e2 = src.append(pub, priv, "two")
    # apply out of order → gap rejected
    res = dst.apply([e2])
    assert res["rejected"] == 1 and res["applied"] == 0
    # then apply in order
    res = dst.apply([e1, e2])
    assert res["applied"] == 2
    # re-applying is idempotent skip, never overwrite
    res = dst.apply([e1])
    assert res["skipped"] == 1


def test_fork_entry_never_overwrites_first_seen():
    priv, pub = p2p.generate_node_keypair()
    s1, s2 = p2p.FeedStore(), p2p.FeedStore()
    e1 = s1.append(pub, priv, "from s1")
    s2.append(pub, priv, "from s2")  # different body, same seq 0 (legal on its own chain)
    forked = s2.chains[pub][0]
    s1.apply([forked])
    assert s1.chains[pub][0].body == "from s1"


# ── two-party sync ────────────────────────────────────────────────────────────
def test_sync_converges_both_directions():
    priv_a, pub_a = p2p.generate_node_keypair()
    priv_b, pub_b = p2p.generate_node_keypair()
    a, b = p2p.FeedStore(), p2p.FeedStore()
    a.append(pub_a, priv_a, "a1"); a.append(pub_a, priv_a, "a2")
    b.append(pub_b, priv_b, "b1")
    summary = p2p.sync_two_stores(a, b)
    assert summary["A→B"]["applied"] == 2   # B receives a1+a2 from A
    assert summary["B→A"]["applied"] == 1   # and A receives b1 from B
    assert a.digest() == b.digest() == {pub_a: 2, pub_b: 1}
    assert a.verify_all() == b.verify_all() == {pub_a: True, pub_b: True}


def test_sync_is_idempotent():
    priv_a, pub_a = p2p.generate_node_keypair()
    a, b = p2p.FeedStore(), p2p.FeedStore()
    a.append(pub_a, priv_a, "hello")
    p2p.sync_two_stores(a, b)
    second = p2p.sync_two_stores(a, b)
    assert second["A→B"] == {"applied": 0, "skipped": 0, "rejected": 0}  # nothing new to send

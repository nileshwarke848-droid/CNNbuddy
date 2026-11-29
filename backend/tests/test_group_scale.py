import math

import pytest

from app import group_scale as gs


# ── fanout tree ───────────────────────────────────────────────────────────────
def test_fanout_tree_covers_everyone_and_respects_fanout():
    members = list(range(1000))
    tree = gs.fanout_tree(members, max_fanout=8)
    assert set(tree) == set(members)
    assert tree[0] is None
    children = {}
    for node, parent in tree.items():
        if parent is not None:
            children[parent] = children.get(parent, 0) + 1
    assert max(children.values()) <= 8


def test_fanout_tree_depth_is_logarithmic():
    tree = gs.fanout_tree(list(range(4096)), max_fanout=8)
    depth = gs.tree_depth(tree)
    assert depth == math.ceil(math.log2(4096) / math.log2(8))  # 4 hops for 8^4


def test_tree_detects_cycles():
    tree = {"a": "b", "b": "a"}
    with pytest.raises(ValueError):
        gs.tree_depth(tree)


# ── consistent hashing ─────────────────────────────────────────────────────────
def test_ring_assignment_stable_and_distributed():
    ring = gs.HashRing(range(16))
    seen = {ring.shard_for(f"group-{i}") for i in range(400)}
    assert len(seen) > 8  # keys spread over many shards
    assert ring.shard_for("group-42") == ring.shard_for("group-42")


def test_ring_add_shard_moves_only_about_one_nth_of_keys():
    keys = [f"group-{i}" for i in range(2000)]
    moved = gs.moved_fraction(keys, 8, 9)
    assert moved < 0.25  # honest bound: ~1/9 expected, never a global reshuffle


def test_ring_remove_shard_reassigns_only_that_shards_keys():
    ring = gs.HashRing(range(8))
    keys = [f"group-{i}" for i in range(500)]
    before = {k: ring.shard_for(k) for k in keys}
    ring.remove_shard(3)
    moved = sum(1 for k in keys if ring.shard_for(k) != before[k])
    assert moved == sum(1 for k, v in before.items() if v == 3)  # only shard 3's keys move


# ── CRDT OR-Set ───────────────────────────────────────────────────────────────
def test_or_set_add_remove_contains():
    s = gs.OrSet()
    s.add("alice")
    assert s.contains("alice")
    s.remove("alice")
    assert not s.contains("alice")


def test_or_set_merge_is_commutative_and_convergent():
    a, b = gs.OrSet(), gs.OrSet()
    a.add("alice"); a.add("bob")
    b.add("carol")
    # a removes bob before ever seeing a concurrent add from b
    a.remove("bob")
    a.merge(b); b.merge(a)
    assert set(a.values()) == set(b.values()) == {"alice", "carol"}


def test_or_set_concurrent_add_survives_other_side_remove():
    """Observed-remove semantics: remove only kills tags the remover saw."""
    a, b = gs.OrSet(), gs.OrSet()
    t = a.add("dave")
    a.merge(b)          # b hasn't seen dave yet
    b.remove("dave")    # b removes what it saw: nothing → no tags removed
    a.merge(b)
    assert a.contains("dave")


# ── rate limiting ─────────────────────────────────────────────────────────────
def test_join_storm_guard():
    now = 1_000.0
    allowed, recent = gs.join_storm_ok([now - 1] * 499, now)
    assert allowed and recent == 499
    allowed, recent = gs.join_storm_ok([now - 1] * 500, now)
    assert not allowed and recent == 500
    # old joins slide out of the window
    allowed, _ = gs.join_storm_ok([now - 120] * 1000, now)
    assert allowed


# ── capacity planner ──────────────────────────────────────────────────────────
def test_capacity_plan_tiny_group():
    plan = gs.capacity_plan(100, messages_per_minute=60, avg_message_bytes=200, e2e=True)
    assert plan["suggested_shards"] == 1
    assert plan["min_app_nodes_at_25gbps"] == 1
    assert plan["e2e_practical"] is True
    assert not plan["warnings"]
    # without the e2e flag the field is honest either way
    assert gs.capacity_plan(100, messages_per_minute=60, avg_message_bytes=200)["e2e_practical"] is False


def test_capacity_plan_million_members_is_broadcast_territory():
    plan = gs.capacity_plan(1_000_000, messages_per_minute=1, avg_message_bytes=200)
    assert plan["suggested_shards"] == 100
    assert any("broadcast" in w for w in plan["warnings"]) or any("channel" in w for w in plan["warnings"])
    assert plan["e2e_practical"] is False


def test_capacity_plan_billion_members_has_explicit_warnings():
    plan = gs.capacity_plan(1_000_000_000, messages_per_minute=1, avg_message_bytes=200)
    assert plan["fanout_bytes_per_second"] == pytest.approx(1e9 * 200 / 60, rel=1e-6)
    assert any("CDN" in w for w in plan["warnings"])
    assert not plan["e2e_practical"]


def test_capacity_plan_rejects_zero_members():
    with pytest.raises(ValueError):
        gs.capacity_plan(0, messages_per_minute=1, avg_message_bytes=10)

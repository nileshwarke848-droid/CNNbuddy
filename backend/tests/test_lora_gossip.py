"""Wave 4 rung 3 — large-group fine-tuning by adapter gossip.

Small signed adapter artifacts travel the feed the group already
syncs; every member's latest un-merged artifact forms one merge plan,
computed identically on every store; merges pin sorted inputs plus the
merged output hash. Records are never chat, superseded artifacts never
re-enter a plan, and banned members drop out everywhere.
"""
import json

from app.group_compute_sim import simulate_adapter_gossip
from app.identity import Identity
from app.lan_groups import LanGroupStore, _entry_from
from app.lora_gossip import (GENESIS, artifact_body, artifacts, merge_body,
                             merges, parse_artifact_body, parse_merge_body,
                             plan_merge, post_artifact, post_merge)

WEIGHTS = "a" * 64
OTHER_WEIGHTS = "b" * 64


def _merge(destination, source, group_id):
    feed = source._get_group(group_id)["feed"]
    entries = [{**entry.payload(), "sig": entry.sig}
               for chain in feed.chains.values() for entry in chain]
    return destination._get_group(group_id)["feed"].apply(
        [_entry_from(value) for value in entries])


def _pair(tmp_path):
    alice = Identity.create(str(tmp_path / "a.id"), "alice")
    bobby = Identity.create(str(tmp_path / "b.id"), "bobby")
    a = LanGroupStore(str(tmp_path / "a.json"), identity_loader=lambda: alice)
    b = LanGroupStore(str(tmp_path / "b.json"), identity_loader=lambda: bobby)
    group = a.create_group("Team")
    gid = group["id"]
    b.join_group(group["inviteCode"])
    return a, b, gid


# ------------------------------------------------------- artifact records

def test_artifact_post_and_lineage_refusals(tmp_path):
    a, _b, gid = _pair(tmp_path)
    posted = post_artifact(a, gid, parent=GENESIS, rank=16, alpha=8.0,
                           steps=500, weights_hash=WEIGHTS,
                           metrics={"loss": 1.2})
    assert parse_artifact_body(artifact_body(
        GENESIS, 16, 8.0, 500, WEIGHTS, {"loss": 1.2}))["artifactId"] == \
        posted["artifactId"]
    # a parent the group has never seen is refused by name
    try:
        post_artifact(a, gid, parent="f" * 64, rank=16, alpha=8.0,
                      steps=500, weights_hash=OTHER_WEIGHTS, metrics={})
        raised = None
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None and "not in this" in raised, raised
    # inert fields never reach the feed
    for bad in (dict(rank=0), dict(rank=129), dict(alpha=0), dict(alpha=-1),
                dict(steps=0), dict(weights_hash="nothex"),
                dict(metrics={"flops": 1})):
        kwargs = dict(parent=GENESIS, rank=16, alpha=8.0, steps=500,
                      weights_hash=WEIGHTS, metrics={"loss": 1.0})
        kwargs.update(bad)
        try:
            post_artifact(a, gid, **kwargs)
            raised = None
        except ValueError as exc:
            raised = str(exc)
        assert raised is not None, bad


def test_plan_is_latest_per_author_and_deterministic(tmp_path):
    a, b, gid = _pair(tmp_path)
    first = post_artifact(a, gid, parent=GENESIS, rank=8, alpha=4.0,
                          steps=100, weights_hash=WEIGHTS, metrics={})
    post_artifact(b, gid, parent=GENESIS, rank=16, alpha=8.0, steps=500,
                  weights_hash=OTHER_WEIGHTS, metrics={"loss": 0.9})
    _merge(a, b, gid)
    _merge(b, a, gid)
    plan_a = plan_merge(a, gid)
    plan_b = plan_merge(b, gid)
    assert json.dumps(plan_a) == json.dumps(plan_b), "byte-identical plan"
    assert len(plan_a) == 2, "one row per member"
    # the same author posting again supersedes their earlier artifact
    second = post_artifact(a, gid, parent=GENESIS, rank=4, alpha=2.0,
                           steps=50, weights_hash="d" * 64, metrics={})
    _merge(b, a, gid)
    plan_a = plan_merge(a, gid)
    assert len(plan_a) == 2, "bob's row is still pending too"
    by_author = {row["author"]: row for row in plan_a}
    mine = by_author[a._public_key_hex()]
    assert mine["rank"] == 4, "latest artifact wins"
    assert mine["artifactId"] == second["artifactId"]
    assert first["artifactId"] not in {row["artifactId"] for row in plan_a}, \
        "the superseded artifact is gone from the plan"


def test_consumed_inputs_leave_the_plan_everywhere(tmp_path):
    a, b, gid = _pair(tmp_path)
    first = post_artifact(a, gid, parent=GENESIS, rank=8, alpha=4.0,
                          steps=100, weights_hash=WEIGHTS, metrics={})
    _merge(b, a, gid)
    # a superseded artifact of the same author must NOT re-enter after
    # the author's latest gets merged (the supersession bug regression)
    stale = post_artifact(a, gid, parent=GENESIS, rank=2, alpha=1.0,
                          steps=10, weights_hash="e" * 64, metrics={})
    latest = post_artifact(a, gid, parent=GENESIS, rank=8, alpha=4.0,
                           steps=100, weights_hash="f" * 64, metrics={})
    assert plan_merge(a, gid)[0]["artifactId"] == latest["artifactId"]
    _merge(b, a, gid)
    post_merge(b, gid, 0, "1" * 64)
    _merge(a, b, gid)
    assert plan_merge(a, gid) == [], "consumed latest leaves nothing"
    assert plan_merge(b, gid) == [], "…on every store"
    # the stale sibling never re-enters
    assert stale["artifactId"] != latest["artifactId"]
    for row in plan_merge(a, gid):
        assert row["artifactId"] != stale["artifactId"]


def test_merge_pins_sorted_inputs_and_refusals(tmp_path):
    a, b, gid = _pair(tmp_path)
    # empty plan refuses by name
    try:
        post_merge(a, gid, 0, "1" * 64)
        raised = None
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None and "Nothing to merge" in raised, raised
    post_artifact(a, gid, parent=GENESIS, rank=8, alpha=4.0, steps=100,
                  weights_hash=WEIGHTS, metrics={})
    post_artifact(b, gid, parent=GENESIS, rank=16, alpha=8.0, steps=500,
                  weights_hash=OTHER_WEIGHTS, metrics={})
    _merge(a, b, gid)
    _merge(b, a, gid)
    merged = post_merge(a, gid, 0, "1" * 64)
    assert merged["inputs"] == sorted(merged["inputs"])
    assert merged["coverage"] == 2
    assert parse_merge_body(merge_body(
        0, merged["inputs"], "1" * 64))["mergeId"] == merged["mergeId"]
    # duplicate round names the next one
    _merge(b, a, gid)
    try:
        post_merge(b, gid, 0, "2" * 64)
        raised = None
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None and "next" in raised, raised
    # bad fields refuse
    try:
        post_merge(a, gid, -1, "1" * 64)
        raised = None
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None, "negative round must refuse"
    try:
        post_merge(a, gid, 1, "nothex")
        raised = None
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None, "bad output hash must refuse"


def test_banned_member_drops_out_of_the_plan(tmp_path):
    a, b, gid = _pair(tmp_path)
    post_artifact(a, gid, parent=GENESIS, rank=8, alpha=4.0, steps=100,
                  weights_hash=WEIGHTS, metrics={})
    post_artifact(b, gid, parent=GENESIS, rank=16, alpha=8.0, steps=500,
                  weights_hash=OTHER_WEIGHTS, metrics={})
    _merge(a, b, gid)
    _merge(b, a, gid)
    assert len(plan_merge(a, gid)) == 2
    # bob's chain must exist in alice's feed before she can ban him
    b.post_message(gid, "hello")
    _merge(a, b, gid)
    a.ban_member(gid, b.peer_id, "spam")
    plan = plan_merge(a, gid)
    assert len(plan) == 1 and plan[0]["author"] == a._public_key_hex()
    _merge(b, a, gid)   # bob learns about the ban
    assert json.dumps(plan_merge(b, gid)) == json.dumps(plan), \
        "banned member excluded identically on every store"


def test_records_never_render_as_chat(tmp_path):
    a, b, gid = _pair(tmp_path)
    post_artifact(a, gid, parent=GENESIS, rank=8, alpha=4.0, steps=100,
                  weights_hash=WEIGHTS, metrics={})
    post_artifact(b, gid, parent=GENESIS, rank=16, alpha=8.0, steps=500,
                  weights_hash=OTHER_WEIGHTS, metrics={})
    _merge(a, b, gid)
    _merge(b, a, gid)
    post_merge(a, gid, 0, "1" * 64)
    _merge(b, a, gid)
    texts = [m["text"] for m in a.messages(gid)]
    assert texts == [], texts
    # listings still show everything, with verified names
    assert len(artifacts(a, gid)) == 2
    assert len(merges(a, gid)) == 1
    assert all(row["username"] for row in artifacts(a, gid))


def test_adapter_gossip_sim_is_labelled_and_deterministic():
    first = simulate_adapter_gossip(100)
    assert first == simulate_adapter_gossip(100), "same seed, same numbers"
    assert first["gossip_depth"] == 3 and first["members"] == 100
    assert first["mb_per_member_per_day"] == 4 * 99 * 16.0
    assert first["adapter_vs_full_savings_factor"] == \
        14000.0 / 16.0, "savings factor is just model/adapter size"
    assert "SIMULATION" in first["note"] and "checklist 42" in first["note"]
    assert first["constant_step_sync_mb_per_member_per_day"] == \
        10_000 * 14000.0, "the WAN wall column is arithmetic, not a claim"
    # a different cadence changes the daily bytes but not the savings
    slow = simulate_adapter_gossip(100, merges_per_day=1)
    assert slow["mb_per_member_per_day"] * 4 == first["mb_per_member_per_day"]
    assert slow["adapter_vs_full_savings_factor"] == \
        first["adapter_vs_full_savings_factor"]
    import pytest
    with pytest.raises(ValueError, match="between 2 and"):
        simulate_adapter_gossip(1)

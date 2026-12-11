"""Wave 4 rung 2, item 1 — signed training runs and checkpoint chains.

A checkpoint links to the one before it by hash: forks and stale rounds
become recorded orphans, skips and dead links fail verification with the
exact mismatch. Nothing in this history can be rewritten — and none of it
renders as chat.
"""
import json

import pytest

from app.identity import Identity
from app.lan_groups import LanGroupStore, _entry_from
from app.wan_training import (GENESIS, chain_state, checkpoint_body,
                              checkpoint_id_for, parse_checkpoint_body,
                              parse_run_body, post_checkpoint, runs,
                              run_body, run_id_for, start_run, verify_chain)

WEIGHTS = "a" * 64
METRICS = {"loss": 0.5, "accuracy": 0.9}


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


# --------------------------------------------------------------- records

def test_run_and_checkpoint_records_are_strict():
    spec = {"dataset": "mnist", "layers": [32, 64]}
    body = run_body("Train digits", spec)
    run = parse_run_body(body)
    assert run is not None and run["runId"] == run_id_for("Train digits", spec)
    assert parse_run_body(run_body("Other title", spec))["runId"] != \
        run["runId"], "content-addressed: different title, different run"
    tampered = dict(json.loads(body))
    tampered["title"] = "Edited title"
    assert parse_run_body(json.dumps(tampered)) is None   # runId mismatch
    assert parse_run_body("plain words") is None

    run_id = run_id_for("Train digits", spec)
    good = checkpoint_body(run_id, 0, WEIGHTS, GENESIS, METRICS)
    checkpoint = parse_checkpoint_body(good)
    assert checkpoint is not None
    assert checkpoint["checkpointId"] == checkpoint_id_for(
        run_id, 0, WEIGHTS, GENESIS, METRICS)
    # a metric edit without re-linking breaks the id check
    edited = dict(json.loads(good))
    edited["metrics"]["loss"] = 0.01
    assert parse_checkpoint_body(json.dumps(edited)) is None
    # non-finite metrics never parse
    nan = dict(json.loads(good))
    nan["metrics"] = {"loss": float("nan")}
    assert parse_checkpoint_body(json.dumps(nan)) is None

    # builders refuse bad input outright with fix-it messages
    with pytest.raises(ValueError, match="finite number"):
        checkpoint_body(run_id, 0, WEIGHTS, GENESIS, {})
    with pytest.raises(ValueError, match="64-character"):
        checkpoint_body(run_id, 0, "short", GENESIS, METRICS)
    with pytest.raises(ValueError, match="whole number"):
        checkpoint_body(run_id, True, WEIGHTS, GENESIS, METRICS)


def test_start_run_is_content_addressed_and_rate_limited(tmp_path):
    a, b, gid = _pair(tmp_path)
    with pytest.raises(ValueError, match="short title"):
        start_run(a, gid, "   ", {})
    with pytest.raises(ValueError, match="too large"):
        start_run(a, gid, "Big", {"blob": "x" * 3000})
    with pytest.raises(ValueError, match="JSON-serializable"):
        start_run(a, gid, "Weird", {"set": {1, 2}})

    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    assert run["runId"] == run_id_for("Digits", {"dataset": "mnist"})
    listed = runs(a, gid)
    assert listed[0]["title"] == "Digits" and listed[0]["head"] is None

    for index in range(9):
        start_run(a, gid, f"Digits {index}", {"dataset": "mnist"})
    with pytest.raises(ValueError, match="Too many tries"):
        start_run(a, gid, "One more", {})


# ----------------------------------------------------------------- chain

def test_checkpoint_chain_links_and_refuses_mismatches(tmp_path):
    a, b, gid = _pair(tmp_path)
    with pytest.raises(ValueError, match="does not exist"):
        post_checkpoint(a, gid, "f" * 64, 0, WEIGHTS, METRICS)

    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    with pytest.raises(ValueError, match="round 0"):
        post_checkpoint(a, gid, run["runId"], 1, WEIGHTS, METRICS)
    with pytest.raises(ValueError, match="finite number"):
        post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, {})
    with pytest.raises(ValueError, match="64-character"):
        post_checkpoint(a, gid, run["runId"], 0, "nothex", METRICS)

    zero = post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, METRICS)
    one = post_checkpoint(a, gid, run["runId"], 1, "b" * 64, {"loss": 0.3})
    two = post_checkpoint(a, gid, run["runId"], 2, "c" * 64, {"loss": 0.2})
    assert one["prevCheckpointId"] == zero["checkpointId"]
    assert two["prevCheckpointId"] == one["checkpointId"]

    state = chain_state(a, gid, run["runId"])
    assert state["ok"] is True and state["headRound"] == 2
    assert [row["round"] for row in state["canonical"]] == [0, 1, 2]
    assert state["head"] == two["checkpointId"]
    assert state["orphans"] == [] and state["broken"] == []

    with pytest.raises(ValueError, match="already has a canonical"):
        post_checkpoint(a, gid, run["runId"], 1, "d" * 64, METRICS)
    with pytest.raises(ValueError, match="must be round 3"):
        post_checkpoint(a, gid, run["runId"], 5, "d" * 64, METRICS)


def test_forks_become_orphans_and_breaks_fail_verification(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, METRICS)
    _merge(b, a, gid)

    # both members extend round 1 from the same head — a fork
    fork_a = post_checkpoint(a, gid, run["runId"], 1, "b" * 64, {"loss": 0.4})
    fork_b = post_checkpoint(b, gid, run["runId"], 1, "d" * 64, {"loss": 0.9})
    _merge(a, b, gid)
    _merge(b, a, gid)

    for store in (a, b):
        state = chain_state(store, gid, run["runId"])
        assert state["ok"] is True, "a fork orphan does not break the chain"
        assert state["head"] == fork_a["checkpointId"], \
            "first record in global order wins — identical everywhere"
        assert [row["checkpointId"] for row in state["orphans"]] == \
            [fork_b["checkpointId"]]
        assert "already exists for this round" in state["orphans"][0]["reason"]
        assert verify_chain(store, gid, run["runId"])["ok"] is True

    # a record that skips a round fails verification with the mismatch
    body = checkpoint_body(run["runId"], 7, "e" * 64,
                           fork_a["checkpointId"], {"loss": 0.1})
    a._get_group(gid)["feed"].append(a._public_key_hex(), a._private_key, body)
    bad = verify_chain(a, gid, run["runId"])
    assert bad["ok"] is False and bad["reasons"], bad
    assert "round 7" in bad["reasons"][0] and "round 1" in bad["reasons"][0]


def test_run_and_checkpoint_records_never_render_as_chat(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, METRICS)

    texts = [message["text"] for message in a.messages(gid)]
    assert texts == [], texts
    assert not any("train_run" in text or "train_checkpoint" in text
                   for text in texts)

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
                              checkpoint_id_for, close_round,
                              parse_checkpoint_body, parse_run_body,
                              post_checkpoint, round_closes, runs, run_body,
                              run_id_for, spot_check, start_run,
                              verdict_body, verdicts, verify_chain)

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
    _merge(b, a, gid)
    # round 1 is gated until someone OTHER than the submitter spot-checks
    with pytest.raises(ValueError, match="spot-check"):
        post_checkpoint(a, gid, run["runId"], 1, "b" * 64, {"loss": 0.3})
    accepted = spot_check(b, gid, run["runId"], zero["checkpointId"],
                          measured=dict(METRICS))
    assert accepted["verdict"] == "accept"
    _merge(a, b, gid)
    one = post_checkpoint(a, gid, run["runId"], 1, "b" * 64, {"loss": 0.3})
    _merge(b, a, gid)
    spot_check(b, gid, run["runId"], one["checkpointId"],
               measured={"loss": 0.3})
    _merge(a, b, gid)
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
    zero = post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, METRICS)
    _merge(b, a, gid)
    spot_check(b, gid, run["runId"], zero["checkpointId"],
               measured=dict(METRICS))
    _merge(a, b, gid)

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


def test_spot_check_gates_the_chain_and_refuses_liars(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    zero = post_checkpoint(a, gid, run["runId"], 0, WEIGHTS,
                           {"loss": 0.50, "accuracy": 0.90})
    _merge(b, a, gid)

    with pytest.raises(ValueError, match="spot-check"):
        post_checkpoint(a, gid, run["runId"], 1, "b" * 64, {"loss": 0.4})
    with pytest.raises(ValueError, match="your own checkpoint"):
        spot_check(a, gid, run["runId"], zero["checkpointId"],
                   measured={"loss": 0.50, "accuracy": 0.90})

    # a lying worker: declared accuracy .90, held-out measurement .55
    verdict = spot_check(b, gid, run["runId"], zero["checkpointId"],
                         measured={"loss": 0.52, "accuracy": 0.55})
    assert verdict["verdict"] == "refuse"
    assert verdict["check"] == "declared-vs-measured"
    assert "accuracy" in verdict["detail"] and "0.55" in verdict["detail"]

    _merge(a, b, gid)
    state = chain_state(a, gid, run["runId"])
    assert state["head"] is None, "a refused checkpoint never occupies the chain"
    assert state["refused"], "the refusal is on the record"
    assert "refused by bobby" in state["refused"][0]["reason"]
    with pytest.raises(ValueError, match="already refused"):
        spot_check(a, gid, run["runId"], zero["checkpointId"],
                   measured={"loss": 0.5, "accuracy": 0.9})

    # the round is free again — an honest re-submission proceeds
    one = post_checkpoint(a, gid, run["runId"], 0, "c" * 64,
                          {"loss": 0.45, "accuracy": 0.91})
    _merge(b, a, gid)
    accepted = spot_check(b, gid, run["runId"], one["checkpointId"],
                          measured={"loss": 0.45, "accuracy": 0.91})
    assert accepted["verdict"] == "accept"
    _merge(a, b, gid)
    post_checkpoint(a, gid, run["runId"], 1, "d" * 64, {"loss": 0.40})
    state = chain_state(a, gid, run["runId"])
    assert state["headRound"] == 1 and state["ok"] is True


def test_spot_check_regression_verdicts_and_chat(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    cp0 = post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, {"accuracy": 0.90})
    _merge(b, a, gid)
    spot_check(b, gid, run["runId"], cp0["checkpointId"],
               measured={"accuracy": 0.90})
    _merge(a, b, gid)
    cp1 = post_checkpoint(a, gid, run["runId"], 1, "b" * 64, {"accuracy": 0.88})
    _merge(b, a, gid)
    spot_check(b, gid, run["runId"], cp1["checkpointId"],
               measured={"accuracy": 0.88})   # small drift is fine
    _merge(a, b, gid)
    cp2 = post_checkpoint(a, gid, run["runId"], 2, "c" * 64, {"accuracy": 0.50})
    _merge(b, a, gid)

    # declared matches measured — but the held-out collapse vs the
    # previous round is a poisoned update
    verdict = spot_check(b, gid, run["runId"], cp2["checkpointId"],
                         measured={"accuracy": 0.50})
    assert verdict["verdict"] == "refuse" and verdict["check"] == "regression"
    assert "0.88" in verdict["detail"] and "0.5" in verdict["detail"]

    _merge(a, b, gid)
    listing = verdicts(a, gid, run["runId"])
    assert [row["verdict"] for row in listing] == ["accept", "accept", "refuse"]
    assert all(row["username"] == "bobby" for row in listing)
    texts = [message["text"] for message in a.messages(gid)]
    assert texts == [], "verdict records never render as chat"


def test_incomplete_measurement_refuses_and_pre_refusal_is_inert(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    cp0 = post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, {"loss": 0.5})
    _merge(b, a, gid)
    verdict = spot_check(b, gid, run["runId"], cp0["checkpointId"], measured={})
    assert verdict["verdict"] == "refuse"
    assert verdict["check"] == "spot-check incomplete",         "nothing is accepted unverified"

    # a second run for the pre-refusal attack
    run2 = start_run(a, gid, "Digits two", {"dataset": "mnist"})
    cp = post_checkpoint(a, gid, run2["runId"], 0, WEIGHTS, METRICS)
    _merge(b, a, gid)
    assert spot_check(b, gid, run2["runId"], cp["checkpointId"],
                      measured=dict(METRICS))["verdict"] == "accept"
    _merge(a, b, gid)

    # a griefer pre-computes round 1's id and refuses it before it exists
    next_id = checkpoint_id_for(run2["runId"], 1, "b" * 64,
                                cp["checkpointId"], {"loss": 0.4})
    b._get_group(gid)["feed"].append(
        b._public_key_hex(), b._private_key,
        verdict_body(run2["runId"], next_id, "refuse", "grief",
                     "refuse before it exists"))
    _merge(a, b, gid)
    posted = post_checkpoint(a, gid, run2["runId"], 1, "b" * 64, {"loss": 0.4})
    assert posted["checkpointId"] == next_id
    state = chain_state(a, gid, run2["runId"])
    assert state["head"] == next_id and state["refused"] == [], \
        "a refusal cannot pre-date its checkpoint"


def test_round_close_skips_stragglers_and_late_arrivals_are_stale(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    zero = post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, METRICS)
    _merge(b, a, gid)
    spot_check(b, gid, run["runId"], zero["checkpointId"],
               measured=dict(METRICS))
    _merge(a, b, gid)

    # B seals round 1: A submitted round 0 but nothing for round 1
    closed = close_round(b, gid, run["runId"], 1)
    assert closed["stragglerCount"] == 1
    assert closed["stragglers"] == [a.peer_id], "the slow member is named"

    # only the next open round can be closed — never a future one
    with pytest.raises(ValueError, match="next open round"):
        close_round(b, gid, run["runId"], 5)
    with pytest.raises(ValueError, match="already closed"):
        close_round(b, gid, run["runId"], 1)

    # A skips the sealed gap and links round 2 straight onto round 0
    _merge(a, b, gid)
    post_checkpoint(a, gid, run["runId"], 2, "c" * 64, {"loss": 0.2})
    state = chain_state(a, gid, run["runId"])
    assert state["headRound"] == 2 and state["ok"] is True
    assert state["closedRounds"] == [1]

    # the sealed round refuses late submissions — at the door and in history
    with pytest.raises(ValueError, match="closed with no accepted"):
        post_checkpoint(a, gid, run["runId"], 1, "b" * 64, {"loss": 0.9})
    late = checkpoint_body(run["runId"], 1, "b" * 64, zero["checkpointId"],
                           {"loss": 0.9})
    a._get_group(gid)["feed"].append(a._public_key_hex(), a._private_key, late)
    _merge(b, a, gid)
    for store in (a, b):
        state = chain_state(store, gid, run["runId"])
        assert state["headRound"] == 2 and state["ok"] is True, \
            "a skipped round never corrupts the chain"
        assert any("late straggler" in row["reason"]
                   for row in state["orphans"])
    closes = round_closes(a, gid, run["runId"])
    assert closes[0]["round"] == 1 and closes[0]["username"] == "bobby"
    assert closes[0]["stragglers"] == [a._public_key_hex()]
    texts = [message["text"] for message in a.messages(gid)]
    assert texts == [], "round closes never render as chat"


def test_restart_resumes_the_exact_chain(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    zero = post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, METRICS)
    _merge(b, a, gid)
    spot_check(b, gid, run["runId"], zero["checkpointId"],
               measured=dict(METRICS))
    _merge(a, b, gid)
    close_round(a, gid, run["runId"], 1)
    _merge(b, a, gid)
    two = post_checkpoint(a, gid, run["runId"], 2, "c" * 64, {"loss": 0.2})
    _merge(b, a, gid)
    spot_check(b, gid, run["runId"], two["checkpointId"],
               measured={"loss": 0.2})
    _merge(a, b, gid)

    a._save()   # product merges persist; the test helper works in memory
    before_state = chain_state(a, gid, run["runId"])
    before_verdicts = verdicts(a, gid, run["runId"])
    before_closes = round_closes(a, gid, run["runId"])
    before_runs = runs(a, gid)

    # "restart": a brand-new store instance over the same files — all
    # run state lives in the signed feed, nothing else to reload
    reopened = LanGroupStore(str(tmp_path / "a.json"),
                             identity_loader=lambda: a._identity())
    assert chain_state(reopened, gid, run["runId"]) == before_state
    assert verdicts(reopened, gid, run["runId"]) == before_verdicts
    assert round_closes(reopened, gid, run["runId"]) == before_closes
    assert runs(reopened, gid) == before_runs

    # and it keeps working: the reopened store continues the chain
    three = post_checkpoint(reopened, gid, run["runId"], 3, "d" * 64,
                            {"loss": 0.1})
    _merge(a, reopened, gid)
    state = chain_state(a, gid, run["runId"])
    assert state["head"] == three["checkpointId"] and state["headRound"] == 3


def test_run_and_checkpoint_records_never_render_as_chat(tmp_path):
    a, b, gid = _pair(tmp_path)
    run = start_run(a, gid, "Digits", {"dataset": "mnist"})
    post_checkpoint(a, gid, run["runId"], 0, WEIGHTS, METRICS)

    texts = [message["text"] for message in a.messages(gid)]
    assert texts == [], texts
    assert not any("train_run" in text or "train_checkpoint" in text
                   for text in texts)

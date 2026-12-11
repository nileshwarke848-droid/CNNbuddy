"""Wave 4 rung 4, item 1 — the checkpoint bridge.

A finished coordinated-LAN session posts its held-out accuracy and
weights hash into the group's tamper-proof chain: the run is created on
first use, every later session must wait behind the accept gate, and
sessions that name no group (or produce no measurable result) write
nothing. No torch is imported — the bridge is tested at the feed level,
exactly the layer that carries the claim.
"""
from app.identity import Identity
from app.lan_groups import LanGroupStore, _entry_from
from app.lan_training import LanTrainingManager
from app.wan_training import chain_state, run_id_for, spot_check, verdicts

WEIGHTS = "c" * 64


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


def _manager(store):
    manager = LanTrainingManager(identity=store)
    manager._torch_version = lambda: "2.5.1"
    return manager


def _done_event(weights=WEIGHTS, val=0.93, **extra):
    event = {"type": "done", "accuracy": val, "valAccuracy": val,
             "saved": True, "weightsHash": weights}
    event.update(extra)
    return event


def _config(dataset="mnist"):
    return {"dataset": dataset, "epochs": 2, "batchSize": 32,
            "learningRate": 0.001, "optimizer": "adam",
            "layers": [{"type": "flatten"}, {"type": "dense", "params": {"units": 10}}],
            "estimatedParameters": 7850}


def test_finished_session_lands_in_the_chain(tmp_path):
    a, _b, gid = _pair(tmp_path)
    manager = _manager(a)
    target = {"config": _config(), "group_id": gid, "logs": []}
    manager._record_event(target, _done_event())
    run_id = run_id_for("Shared training — mnist", _config())
    state = chain_state(a, gid, run_id)
    assert state["ok"] and state["headRound"] == 0
    assert state["canonical"][0]["metrics"] == {"accuracy": 0.93}
    assert state["canonical"][0]["weightsHash"] == WEIGHTS
    assert target["bridge"] == {"runId": run_id, "round": 0, "created": True}
    assert target["bridgeError"] == ""


def test_second_session_waits_behind_the_accept_gate(tmp_path):
    a, b, gid = _pair(tmp_path)
    manager = _manager(a)
    first = {"config": _config(), "group_id": gid, "logs": []}
    manager._record_event(first, _done_event())
    run_id = first["bridge"]["runId"]

    # same config again — round 1 cannot build until someone other than
    # the submitter spot-checks round 0
    second = {"config": _config(), "group_id": gid, "logs": []}
    manager._record_event(second, _done_event(weights="d" * 64, val=0.94))
    assert second["bridge"] is None
    assert "spot-check" in second["bridgeError"].lower() or \
        "accept" in second["bridgeError"].lower(), second["bridgeError"]
    assert chain_state(a, gid, run_id)["headRound"] == 0

    # an honest accept from the other member unblocks the next session:
    # b must see the run first, and a must receive b's verdict
    _merge(b, a, gid)
    checkpoint_id = chain_state(a, gid, run_id)["canonical"][0]["checkpointId"]
    b_spot = spot_check(b, gid, run_id, checkpoint_id,
                        measured={"accuracy": 0.93})
    assert b_spot["verdict"] == "accept", b_spot
    _merge(a, b, gid)
    assert any(v["verdict"] == "accept" for v in verdicts(a, gid, run_id))
    manager._record_event(second, _done_event(weights="d" * 64, val=0.94))
    assert second["bridge"] is not None and second["bridge"]["round"] == 1
    assert chain_state(a, gid, run_id)["headRound"] == 1


def test_session_without_a_group_writes_nothing(tmp_path):
    a, _b, gid = _pair(tmp_path)
    manager = _manager(a)
    target = {"config": _config(), "group_id": "", "logs": []}
    manager._record_event(target, _done_event())
    assert target.get("bridge") is None and target.get("bridgeError") == ""
    # no run exists for any title/spec pair
    from app.wan_training import runs
    assert runs(a, gid) == []


def test_missing_hash_or_held_out_metric_is_recorded_not_posted(tmp_path):
    a, _b, gid = _pair(tmp_path)
    manager = _manager(a)
    no_hash = {"config": _config(), "group_id": gid, "logs": []}
    manager._record_event(no_hash, _done_event(weights=None))
    assert no_hash["bridge"] is None and "hash-pinned" in no_hash["bridgeError"]
    no_val = {"config": _config("fashion"), "group_id": gid, "logs": []}
    manager._record_event(no_val, _done_event(val=None))
    assert no_val["bridge"] is None and "held-out" in no_val["bridgeError"]
    from app.wan_training import runs
    assert runs(a, gid) == [], "nothing was written to the chain"


def test_group_id_rides_the_signed_invite(tmp_path):
    a, _b, gid = _pair(tmp_path)
    manager = _manager(a)
    status = manager.create_session("http://192.168.1.9:8000", _config(),
                                    2, group_id=gid)
    assert status["groupId"] == gid
    invite = manager._decode_invite(status["inviteCode"])
    assert invite["group_id"] == gid, "the target group is signed into the invite"
    # a stripped group_id fails the signature check
    import base64 as _b64mod
    import json as _json
    raw = _json.loads(_b64mod.b64decode(status["inviteCode"]).decode())
    raw.pop("group_id", None)
    tampered = _b64mod.b64encode(_json.dumps(raw).encode()).decode()
    try:
        manager._decode_invite(tampered)
        raised = False
    except ValueError:
        raised = True
    assert raised, "removing the group from the invite breaks its signature"


def test_measure_refuses_by_name_without_torch_or_weights(tmp_path):
    """The measurement hook never invents a number: no PyTorch, no
    session, no weights file — each a named refusal the spot-check turns
    into 'spot-check incomplete'."""
    a, _b, gid = _pair(tmp_path)
    manager = _manager(a)
    # this sandbox's venv has no torch — the hook must say so by name
    try:
        from app.lan_training import measure_weights
        measure_weights(str(tmp_path / "missing.pt"))
        raised = None
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None and "PyTorch is not installed" in raised, raised
    # unknown session and finished-without-file are also named refusals
    try:
        manager.measure_session("nope")
        raised = None
    except ValueError as exc:
        raised = str(exc)
    assert raised is not None and "not found" in raised, raised

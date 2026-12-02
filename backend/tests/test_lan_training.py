import json
import time
from urllib.parse import urlsplit

import pytest

from app.lan_groups import LanGroupStore
from app.lan_training import LanTrainingManager, _b64, _canonical, _seal, validate_job_config


def _job(**overrides):
    value = {
        "dataset": "mnist", "epochs": 2, "batchSize": 16,
        "learningRate": 0.001, "optimizer": "adam",
        "layers": [{"type": "flatten"}, {"type": "dense", "params": {"units": 10}}],
    }
    value.update(overrides)
    return value


def _manager(tmp_path, name):
    manager = LanTrainingManager(LanGroupStore(str(tmp_path / f"{name}.json")))
    manager._torch_version = lambda: "2.5.1"
    return manager


def test_shared_training_accepts_global_pooling_and_se_blocks():
    config = validate_job_config(_job(layers=[
        {"type": "conv2d", "params": {"filters": 16, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "seblock", "params": {"reduction": 8}},
        {"type": "maxpool", "params": {"size": 2, "stride": 2}},
        {"type": "conv2d", "params": {"filters": 32, "kernel": 3, "stride": 1, "padding": 1}},
        {"type": "gap"},
        {"type": "dense", "params": {"units": 10}},
    ]))
    kinds = [layer["type"] for layer in config["layers"]]
    assert kinds == ["conv2d", "seblock", "maxpool", "conv2d", "gap", "dense"]
    # the SE gate is counted, and the Dense after GAP reads 32 numbers, not 32×14×14
    assert config["estimatedParameters"] < 20_000


def test_shared_training_refuses_an_se_block_after_flatten_and_a_silly_reduction():
    with pytest.raises(ValueError, match="SE block cannot come after Flatten"):
        validate_job_config(_job(layers=[{"type": "flatten"}, {"type": "seblock", "params": {"reduction": 8}},
                                        {"type": "dense", "params": {"units": 10}}]))
    with pytest.raises(ValueError, match="between 2 and 64"):
        validate_job_config(_job(layers=[
            {"type": "conv2d", "params": {"filters": 8, "kernel": 3, "stride": 1, "padding": 1}},
            {"type": "seblock", "params": {"reduction": 500}},
            {"type": "gap"}, {"type": "dense", "params": {"units": 10}}]))
    with pytest.raises(ValueError, match="Global average pooling cannot come after Flatten"):
        validate_job_config(_job(layers=[{"type": "flatten"}, {"type": "gap"},
                                        {"type": "dense", "params": {"units": 10}}]))


def test_config_validation_enforces_supported_job_and_bounds():
    config = validate_job_config(_job())
    assert config["dataset"] == "mnist"
    assert config["epochs"] == 2
    assert config["layers"][-1]["params"]["units"] == 10
    for invalid in (
        _job(dataset="custom:photos"), _job(epochs=21), _job(batchSize=1),
        _job(learningRate=1), _job(optimizer="arbitrary"), _job(layers=[{"type": "unknown"}]),
    ):
        with pytest.raises(ValueError):
            validate_job_config(invalid)


def test_invite_is_signed_bounded_and_expires(tmp_path):
    owner = _manager(tmp_path, "owner")
    created = owner.create_session("http://192.168.1.20:8000", _job())
    decoded = owner._decode_invite(created["inviteCode"])
    assert decoded["session_id"] == created["id"]
    assert decoded["config"]["dataset"] == "mnist"

    raw = json.loads(__import__("base64").urlsafe_b64decode(created["inviteCode"] + "=" * (-len(created["inviteCode"]) % 4)))
    raw["world_size"] = 5
    with pytest.raises(ValueError, match="invalid or expired"):
        owner._decode_invite(_b64(_canonical(raw)))

    fields = {key: value for key, value in raw.items() if key != "signature"}
    fields["world_size"] = raw["world_size"]
    fields["expires"] = int(time.time()) - 1
    fields["signature"] = owner.identity._private_key.sign(_canonical({key: value for key, value in fields.items() if key != "signature"})).hex()
    with pytest.raises(ValueError, match="invalid or expired"):
        owner._decode_invite(_b64(_canonical(fields)))


def test_join_requires_signed_private_peer_identity_and_both_consents(tmp_path, monkeypatch):
    owner = _manager(tmp_path, "owner")
    worker = _manager(tmp_path, "worker")
    created = owner.create_session("http://192.168.1.20:8000", _job())

    def route(url, envelope):
        path = urlsplit(url).path
        if path.endswith("/join/" + created["id"]):
            return owner.receive_join(created["id"], envelope, "192.168.1.21")["envelope"]
        if path.endswith("/worker-consent/" + created["id"]):
            return owner.receive_worker_consent(created["id"], envelope)["envelope"]
        if path.endswith("/control/" + created["id"]):
            return worker.receive_control(created["id"], envelope)["envelope"]
        raise AssertionError(f"Unexpected LAN test request: {url}")

    monkeypatch.setattr(LanTrainingManager, "_remote_post", staticmethod(route))
    joined = worker.join_session(created["inviteCode"])
    assert joined["phase"] == "waiting"
    peer_id = worker.identity.peer_id
    forged = _seal(worker._worker["secret"], created["id"], {
        "peer_id": peer_id, "allowed": True, "signature": "00" * 64,
    })
    with pytest.raises(ValueError, match="consent check"):
        owner.receive_worker_consent(created["id"], forged)
    with pytest.raises(ValueError, match="both people"):
        owner.start_session()

    owner.approve_peer(peer_id)
    assert owner.status()["ownerSession"]["participants"][0]["ownerApproved"] is True
    assert worker.status()["workerSession"]["phase"] == "waiting"
    worker.worker_consent(True)
    assert worker.status()["workerSession"]["phase"] == "approved"
    assert owner.status()["ownerSession"]["participants"][0]["ready"] is True
    control = owner._signed_control(owner._owner, {
        "action": "progress", "peer_id": peer_id,
        "event": {"type": "epoch", "point": {"epoch": 1, "valAccuracy": 0.5}},
    })
    worker.receive_control(created["id"], _seal(owner._owner["secret"], created["id"], control))
    assert worker.status()["workerSession"]["progress"]["epoch"] == 1


def test_decline_is_signed_and_does_not_count_as_approval(tmp_path, monkeypatch):
    owner = _manager(tmp_path, "owner")
    worker = _manager(tmp_path, "worker")
    created = owner.create_session("http://192.168.1.20:8000", _job())

    def route(url, envelope):
        if urlsplit(url).path.endswith("/join/" + created["id"]):
            return owner.receive_join(created["id"], envelope, "192.168.1.21")["envelope"]
        if urlsplit(url).path.endswith("/worker-consent/" + created["id"]):
            return owner.receive_worker_consent(created["id"], envelope)["envelope"]
        raise AssertionError(f"Unexpected LAN test request: {url}")

    monkeypatch.setattr(LanTrainingManager, "_remote_post", staticmethod(route))
    worker.join_session(created["inviteCode"])
    worker.worker_consent(False)
    peer = owner.status()["ownerSession"]["participants"][0]
    assert peer["workerApproved"] is False
    assert peer["phase"] == "declined"
    with pytest.raises(ValueError, match="both people"):
        owner.start_session()


def test_join_rejects_incompatible_pytorch_major_minor(tmp_path, monkeypatch):
    owner = _manager(tmp_path, "owner")
    worker = _manager(tmp_path, "worker")
    worker._torch_version = lambda: "2.6.0+cpu"
    created = owner.create_session("http://192.168.1.20:8000", _job())

    def route(url, envelope):
        if urlsplit(url).path.endswith("/join/" + created["id"]):
            return owner.receive_join(created["id"], envelope, "192.168.1.21")["envelope"]
        raise AssertionError(f"Unexpected LAN test request: {url}")

    monkeypatch.setattr(LanTrainingManager, "_remote_post", staticmethod(route))
    with pytest.raises(ValueError, match="compatible PyTorch versions"):
        worker.join_session(created["inviteCode"])

"""Wave 3 item 3 — quality controls: dispute queue, scores, dataset health.

Flags are signed and append-only; a moderator's dismiss clears what came
before it and a later flag reopens the queue. Scores are arithmetic over
the chain. Health says exactly what is wrong — pin, consent, chunks,
disputes — and delegates CSVs into the app's existing tooling.
"""
import importlib
import sys
from unittest.mock import MagicMock


def _load_datasets_with_stub():
    """Import app.datasets (health delegation) with torch stubbed, then put
    sys.modules back exactly as it was.

    The sandbox has no torch — the real app always does. The stub must not
    outlive this import: other test files pytest.importorskip("torch") and
    must keep seeing a genuinely missing torch, while app.datasets keeps its
    bound references (module globals survive the purge).
    """
    keys = ["torch", "torch.utils", "torch.utils.data",
            "torchvision", "torchvision.transforms"]
    saved = {key: sys.modules.get(key) for key in keys}
    torch_stub = MagicMock()
    torch_stub.utils.data.Dataset = type("Dataset", (), {})   # subclassed
    torch_stub.utils.data.DataLoader = type("DataLoader", (), {})
    sys.modules.update({
        "torch": torch_stub,
        "torch.utils": torch_stub.utils,
        "torch.utils.data": torch_stub.utils.data,
        "torchvision": MagicMock(),
        "torchvision.transforms": MagicMock(),
    })
    try:
        return importlib.import_module("app.datasets")
    finally:
        for key, value in saved.items():
            if value is None:
                sys.modules.pop(key, None)
            else:
                sys.modules[key] = value


_load_datasets_with_stub()

import io

import pytest

from app.group_data import (contribute, contribution_scores, flags,
                            flag_state, group_dataset_health, materialize,
                            parse_flag_body, parse_resolve_body, raise_flag,
                            resolve_flag)
from app.identity import Identity
from app.labeling import post_result, post_task
from app.lan_groups import LanGroupStore, _entry_from
from app.lan_files import FILE_STORE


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


CSV = b"city,temp\nPune,28\nMumbai,31\n"


def _with_files(a, b, gid, extra=None):
    contribute(a, FILE_STORE, gid, "weather.csv", io.BytesIO(CSV), "MIT")
    if extra:
        contribute(a, FILE_STORE, gid, "notes.txt", io.BytesIO(extra), "MIT")
    a.post_message(gid, "data here")
    _merge(b, a, gid)
    return FILE_STORE.list_files(a, gid)[0]["fileId"]


# ------------------------------------------------------------------ flags

def test_flag_and_resolve_records_are_strict():
    from app.group_data import flag_body, resolve_body
    assert parse_flag_body(flag_body("a" * 64, "wrong labels"))["reason"] == "wrong labels"
    assert parse_flag_body("please check this") is None
    assert parse_flag_body(flag_body("short", "x")) is None
    assert parse_resolve_body(resolve_body("a" * 64, "dismiss"))["action"] == "dismiss"
    assert parse_resolve_body(resolve_body("a" * 64, "delete-everything")) is None
    assert parse_resolve_body(flag_body("a" * 64, "x")) is None


def test_flag_queue_requires_shared_files_and_moderators_to_read(tmp_path):
    a, b, gid = _pair(tmp_path)
    with pytest.raises(ValueError, match="not shared"):
        raise_flag(a, gid, "0" * 64, "ghost")
    file_id = _with_files(a, b, gid)
    raise_flag(a, gid, file_id, "looks wrong")
    # only moderators see the queue with reasons
    queue = flags(a, gid)
    assert queue[0]["fileId"] == file_id and queue[0]["open"] == 1
    assert queue[0]["flags"][0]["reason"] == "looks wrong"
    with pytest.raises(ValueError, match="moderator"):
        flags(b, gid)


def test_dismiss_clears_older_flags_and_a_new_flag_reopens(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _with_files(a, b, gid)
    raise_flag(a, gid, file_id, "first concern")
    _merge(b, a, gid)
    assert flag_state(b, gid)[file_id]["open"] == 1, "every member agrees"

    resolve_flag(a, gid, file_id, "dismiss")
    _merge(b, a, gid)
    assert flag_state(a, gid) == {} and flag_state(b, gid) == {}, \
        "a moderator's dismiss clears the queue everywhere"

    raise_flag(a, gid, file_id, "still wrong")
    _merge(b, a, gid)
    assert flag_state(a, gid)[file_id]["open"] == 1, \
        "a flag after the dismiss reopens — the feed is append-only"

    # a non-moderator's dismiss is inert
    b._get_group(gid)["feed"].append(
        b._public_key_hex(), b._private_key,
        __import__("app.group_data", fromlist=["resolve_body"]).resolve_body(
            file_id, "dismiss"))
    _merge(a, b, gid)
    assert flag_state(a, gid)[file_id]["open"] == 1, \
        "only moderator resolves count"
    with pytest.raises(ValueError, match="moderator"):
        resolve_flag(b, gid, file_id, "dismiss")
    with pytest.raises(ValueError, match="uphold, dismiss"):
        resolve_flag(a, gid, file_id, "nuke")


def test_flags_never_render_as_chat(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _with_files(a, b, gid)
    raise_flag(a, gid, file_id, "suspect")
    texts = [m["text"] for m in a.messages(gid)]
    assert not any("data_flag" in text for text in texts), texts


# ----------------------------------------------------------------- scores

def test_scores_are_transparent_arithmetic(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _with_files(a, b, gid, extra=b"more data\n")
    # A: two files; B votes on a task A posts
    task = post_task(a, gid, file_id, ["good", "bad"], "quality?")
    b.post_message(gid, "voter speaking")
    _merge(b, a, gid)
    _merge(a, b, gid)
    post_result(b, gid, task["taskId"], "good")
    _merge(a, b, gid)

    scores = contribution_scores(a, gid)
    by_name = {item["username"]: item for item in scores}
    assert by_name["alice"]["files"] == 2
    assert by_name["alice"]["score"] == 2, "score = files + votes, nothing else"
    assert by_name["bobby"]["files"] == 0, "B contributed no files"
    assert by_name["bobby"]["votes"] == 1 and by_name["bobby"]["score"] == 1
    assert scores == contribution_scores(a, gid), "deterministic order"

    # a banned member is marked, not hidden from the accounting
    a.ban_member(gid, b.peer_id, "spam")
    _merge(b, a, gid)
    marked = {item["peerId"]: item for item in contribution_scores(a, gid)}
    assert marked[b.peer_id]["banned"] is True


# ------------------------------------------------- materialize + health

def test_materialize_writes_hash_verified_copies(tmp_path):
    a, b, gid = _pair(tmp_path)
    _with_files(a, b, gid)
    dest = tmp_path / "export"
    result = materialize(a, FILE_STORE, gid, dest=str(dest))
    assert result["files"] == 1
    written = result["written"][0]
    with open(written["path"], "rb") as handle:
        assert handle.read() == CSV
    assert written["fileId"] == __import__("hashlib").sha256(CSV).hexdigest()
    assert written["csvDataset"].startswith("csv:group-"), \
        "csvs land in the app's csv root so the existing tooling can read them"
    import os
    assert os.path.isfile(written["csvPath"]), "the csv-root copy must exist"


def test_health_reports_pin_consent_chunks_flags_and_delegates(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _with_files(a, b, gid)
    report = group_dataset_health(a, FILE_STORE, gid)
    assert report["ok"] is True and report["pin"]["ok"] is True
    assert report["consent"] == {"consented": 1, "missing": []}
    assert report["chunks"]["incomplete"] == []
    assert report["flags"]["open"] == 0
    assert report["labels"] == {"tasks": 0, "voted": 0}
    assert any("labeling tasks yet" in tip for tip in report["tips"])

    # materialise so the CSV delegation has something real to inspect
    materialize(a, FILE_STORE, gid, dest=str(tmp_path / "exp"))
    report = group_dataset_health(a, FILE_STORE, gid)
    assert report["health"], "the csv health report should be attached"
    csv_report = report["health"][0]
    assert csv_report["kind"] == "csv"
    assert "summary" in csv_report

    # an open dispute surfaces as a warning, not a silent pass
    raise_flag(a, gid, file_id, "labels look wrong")
    flagged = group_dataset_health(a, FILE_STORE, gid)
    assert flagged["flags"]["open"] == 1
    assert any("dispute" in warning for warning in flagged["warnings"])

    # a file without consent flips the pin section to a plain refusal
    FILE_STORE.share_file(a, gid, "raw.txt", io.BytesIO(b"no consent"))
    broken = group_dataset_health(a, FILE_STORE, gid)
    assert broken["pin"]["ok"] is False and "consent" in broken["pin"]["reason"]
    assert broken["ok"] is False
    assert broken["consent"]["missing"], "the unconsented file is named"


def test_health_counts_missing_chunks(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _with_files(a, b, gid)
    import os
    chunk_dir = FILE_STORE._file_dir(gid, file_id)
    for name in os.listdir(chunk_dir):
        os.unlink(os.path.join(chunk_dir, name))
    report = group_dataset_health(a, FILE_STORE, gid)
    assert report["ok"] is False
    assert report["chunks"]["incomplete"] == ["weather.csv"]
    assert any("Resync" in warning for warning in report["warnings"])

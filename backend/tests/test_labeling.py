"""Wave 3 item 2 — labeling tasks and signed votes in the group feed.

A task is one question about one shared file; a vote is a signed opinion.
The tally is rebuilt from the chain by every member with the same rules:
latest vote per author wins, banned authors are excluded, a vote for a
label the task does not have is inert, and none of it is chat.
"""
import io

import pytest

from app.group_data import contribute
from app.identity import Identity
from app.labeling import (MAX_LABELS, collect, normalize_labels, post_result,
                          post_task, parse_result_body, parse_task_body,
                          task_body, task_id_for, task_results)
from app.lan_groups import LanGroupStore, _entry_from
from app.lan_files import FILE_STORE


def _merge(destination, source, group_id):
    feed = source._get_group(group_id)["feed"]
    entries = [{**entry.payload(), "sig": entry.sig}
               for chain in feed.chains.values() for entry in chain]
    return destination._get_group(group_id)["feed"].apply(
        [_entry_from(value) for value in entries])


def _pair_with_file(tmp_path):
    alice = Identity.create(str(tmp_path / "a.id"), "alice")
    bobby = Identity.create(str(tmp_path / "b.id"), "bobby")
    a = LanGroupStore(str(tmp_path / "a.json"), identity_loader=lambda: alice)
    b = LanGroupStore(str(tmp_path / "b.json"), identity_loader=lambda: bobby)
    group = a.create_group("Team")
    b.join_group(group["inviteCode"])
    gid = group["id"]
    contribute(a, FILE_STORE, gid, "pictures.csv",
               io.BytesIO(b"label,answer\ncat,meow\n"), "cc-by-4.0")
    a.post_message(gid, "here is data")   # gives A a username claim
    return a, b, gid


# ---------------------------------------------------------------- parsing

def test_task_record_roundtrip_and_taskid_binds_content():
    body = task_body("a" * 64, ["cat", "dog"], "what animal?")
    record = parse_task_body(body)
    assert record["labels"] == ["cat", "dog"]
    assert record["taskId"] == task_id_for("a" * 64, ["cat", "dog"], "what animal?")
    # a record whose taskId does not describe its content is nothing
    tampered = body.replace(record["taskId"], "f" * 64)
    assert parse_task_body(tampered) is None
    assert parse_task_body("label me please") is None
    assert parse_task_body(
        task_body("a" * 64, ["cat", "dog"], "q").replace(
            '"labels":["cat","dog"]', '"labels":["cat","cat"]')) is None


def test_result_record_is_strict():
    from app.labeling import result_body
    record = parse_result_body(result_body("b" * 64, "cat"))
    assert record["choice"] == "cat" and record["taskId"] == "b" * 64
    assert parse_result_body('{"type": "label_result"}') is None
    assert parse_result_body(result_body("short", "cat")) is None
    assert parse_result_body('{"type": "label_task"}') is None


def test_normalize_labels_canonicalises():
    assert normalize_labels([" dog ", "cat", "dog"]) == ["cat", "dog"]
    with pytest.raises(ValueError, match="between 2 and 20"):
        normalize_labels(["only-one"])
    with pytest.raises(ValueError, match="between 2 and 20"):
        normalize_labels(["a", "b"] + [str(i) for i in range(MAX_LABELS)])
    with pytest.raises(ValueError, match="list"):
        normalize_labels("cat,dog")


# ------------------------------------------------------------ store flows

def test_task_requires_a_shared_file(tmp_path):
    a, b, gid = _pair_with_file(tmp_path)
    with pytest.raises(ValueError, match="not shared"):
        post_task(a, gid, "0" * 64, ["yes", "no"])


def test_vote_requires_existing_task_and_valid_choice(tmp_path):
    a, b, gid = _pair_with_file(tmp_path)
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    task = post_task(a, gid, file_id, ["cat", "dog"], "which?")
    with pytest.raises(ValueError, match="does not exist"):
        post_result(a, gid, "e" * 64, "cat")
    with pytest.raises(ValueError, match="Choose one of: cat, dog"):
        post_result(a, gid, task["taskId"], "bird")


def test_tally_latest_vote_wins_and_syncs(tmp_path):
    a, b, gid = _pair_with_file(tmp_path)
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    task = post_task(a, gid, file_id, ["cat", "dog"], "which?")

    post_result(a, gid, task["taskId"], "cat")
    post_result(a, gid, task["taskId"], "dog")      # A changes their mind
    _merge(b, a, gid)
    b.post_message(gid, "my vote")                   # B gets a username claim
    post_result(b, gid, task["taskId"], "cat")
    _merge(a, b, gid)

    result = task_results(a, gid, task["taskId"])
    assert result["tally"] == {"cat": 1, "dog": 1}, "latest per author"
    assert result["votes"] == 2
    names = {v["username"] for v in result["voters"]}
    assert names == {"alice", "bobby"}, "votes carry verified display names"

    # the other member rebuilds the identical tally from the same chain
    assert task_results(b, gid, task["taskId"])["tally"] == result["tally"]
    # and re-collecting twice is deterministic
    assert collect(a, gid) == collect(a, gid)


def test_banned_authors_votes_are_excluded_everywhere(tmp_path):
    a, b, gid = _pair_with_file(tmp_path)
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    task = post_task(a, gid, file_id, ["cat", "dog"])
    b.post_message(gid, "hi")                         # B known + claim
    _merge(b, a, gid)                                 # B learns the task
    _merge(a, b, gid)                                 # A learns B's chain
    post_result(b, gid, task["taskId"], "dog")
    _merge(a, b, gid)                                 # A receives the vote
    assert task_results(a, gid, task["taskId"])["tally"]["dog"] == 1

    a.ban_member(gid, b.peer_id, "spam")
    _merge(b, a, gid)
    for store in (a, b):
        assert task_results(store, gid, task["taskId"])["tally"]["dog"] == 0, \
            "a banned member's vote must vanish identically everywhere"
        assert task_results(store, gid, task["taskId"])["votes"] == 0


def test_tasks_and_votes_never_render_as_chat(tmp_path):
    a, b, gid = _pair_with_file(tmp_path)
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    task = post_task(a, gid, file_id, ["cat", "dog"], "which?")
    post_result(a, gid, task["taskId"], "cat")
    texts = [m["text"] for m in a.messages(gid)]
    # the file share keeps its usual attachment line; task and vote JSON
    # must never appear as chat
    assert texts == ["Shared file: pictures.csv (22 bytes)", "here is data"], texts
    assert not any("label_" in text for text in texts)


def test_banned_member_cannot_task_or_vote(tmp_path):
    a, b, gid = _pair_with_file(tmp_path)
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    b.post_message(gid, "hello")
    _merge(a, b, gid)
    a.ban_member(gid, b.peer_id, "spam")
    _merge(b, a, gid)
    with pytest.raises(ValueError, match="banned"):
        post_result(b, gid, "f" * 64, "cat")
    with pytest.raises(ValueError, match="banned"):
        post_task(b, gid, file_id, ["x", "y"])

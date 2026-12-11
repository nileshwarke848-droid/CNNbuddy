"""Wave 4 rung 1 — signed compute jobs, result claims, effort accounting.

A job is content-addressed over a shared file; results are signed batches;
the first claim on a task pays once, recomputed identically by every
member. Job and result records never render as chat.
"""
import io

import pytest

from app.group_jobs import (effort, job_body, job_id_for, job_status, jobs,
                            parse_job_body, parse_result_body, post_results,
                            result_body, submit_job)
from app.identity import Identity
from app.lan_files import FILE_STORE
from app.lan_groups import LanGroupStore, _entry_from

FILE = b"0123456789abcdef" * 64          # 1024 bytes
HASH = "a" * 64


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


def _shared(a, gid, content=FILE, name="data.bin"):
    FILE_STORE.share_file(a, gid, name, io.BytesIO(content))
    return FILE_STORE.list_files(a, gid)[0]["fileId"]


# --------------------------------------------------------------- records

def test_job_and_result_records_are_strict():
    file_id = "b" * 64
    body = job_body(file_id, 4)
    job = parse_job_body(body)
    assert job is not None and job["jobId"] == job_id_for(file_id, 4)
    # content-addressed: the same spec always means the same job
    assert job_id_for(file_id, 4) == job_id_for(file_id, 4)

    import json
    tampered = dict(json.loads(body))
    tampered["taskCount"] = 8          # jobId no longer matches content
    assert parse_job_body(json.dumps(tampered)) is None
    assert parse_job_body("just words") is None
    assert parse_job_body(json.dumps({"type": "compute_job_v1",
                                      "fileId": file_id, "kind": "gpu-mining",
                                      "taskCount": 4,
                                      "jobId": job_id_for(file_id, 4)})) is None
    zero = dict(json.loads(body)); zero["taskCount"] = 0
    assert parse_job_body(json.dumps(zero)) is None

    jid = job_id_for(file_id, 4)
    batch = [{"taskId": 0, "outputHash": HASH}]
    assert parse_result_body(result_body(jid, batch)) is not None
    too_many = [{"taskId": index, "outputHash": HASH} for index in range(26)]
    assert parse_result_body(result_body(jid, too_many)) is None
    dup = [{"taskId": 1, "outputHash": HASH}, {"taskId": 1, "outputHash": HASH}]
    assert parse_result_body(result_body(jid, dup)) is None
    bad_hash = [{"taskId": 0, "outputHash": "zz"}]
    assert parse_result_body(result_body(jid, bad_hash)) is None
    assert parse_result_body(result_body("not-hex", batch)) is None


def test_submit_job_needs_a_shared_file_and_caps_rate(tmp_path):
    a, b, gid = _pair(tmp_path)
    with pytest.raises(ValueError, match="not shared"):
        submit_job(a, gid, "f" * 64, 4)

    file_id = _shared(a, gid)
    posted = submit_job(a, gid, file_id, 4)
    assert posted["jobId"] == job_id_for(file_id, 4)
    listed = jobs(a, gid)
    assert listed[0]["taskCount"] == 4 and listed[0]["unclaimed"] == 4

    # rate: 20 jobs per window, then refuse
    for index in range(19):
        submit_job(a, gid, file_id, 4 + (index % 3) + 1)
    with pytest.raises(ValueError, match="Too many tries"):
        submit_job(a, gid, file_id, 4)

    # a banned member cannot submit jobs (b must be a known member first,
    # so b's chain has to reach A)
    b.post_message(gid, "hello")
    _merge(a, b, gid)
    a.ban_member(gid, b.peer_id, "spam")
    _merge(b, a, gid)
    with pytest.raises(ValueError, match="banned"):
        submit_job(b, gid, file_id, 4)


def test_post_results_validates_job_and_bounds(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _shared(a, gid)
    job = submit_job(a, gid, file_id, 4)
    _merge(b, a, gid)

    with pytest.raises(ValueError, match="does not exist"):
        post_results(b, gid, "c" * 64, [{"taskId": 0, "outputHash": HASH}])
    with pytest.raises(ValueError, match="outside this job"):
        post_results(b, gid, job["jobId"],
                     [{"taskId": 4, "outputHash": HASH}])
    with pytest.raises(ValueError, match="64-character"):
        post_results(b, gid, job["jobId"], [{"taskId": 0, "outputHash": "x"}])

    result = post_results(b, gid, job["jobId"],
                          [{"taskId": 0, "outputHash": HASH},
                           {"taskId": 1, "outputHash": "b" * 64}])
    assert result["tasks"] == 2

    _merge(a, b, gid)
    status = job_status(a, gid, job["jobId"])
    assert status["claimed"] == 2 and status["unclaimed"] == 2
    assert status["tasks"][0]["username"] == "bobby"
    assert status["tasks"][0]["outputHash"] == HASH
    assert status["tasks"][2] is None


def test_first_claim_wins_and_effort_is_deterministic(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _shared(a, gid)
    job = submit_job(a, gid, file_id, 3)
    _merge(b, a, gid)

    # both workers claim task 0 — B posts first, so B wins it
    post_results(b, gid, job["jobId"], [{"taskId": 0, "outputHash": HASH}])
    _merge(a, b, gid)
    post_results(a, gid, job["jobId"], [{"taskId": 0, "outputHash": "c" * 64}])
    _merge(b, a, gid)

    status = job_status(a, gid, job["jobId"])
    assert status["tasks"][0]["username"] == "bobby", "first claim in feed order wins"
    assert status["duplicateClaims"] == 1, "the second claim is recorded, not paid"

    tally = effort(a, gid)
    by_name = {row["username"]: row for row in tally}
    assert by_name["bobby"]["tasksWon"] == 1 and by_name["bobby"]["claims"] == 1
    assert by_name["alice"]["tasksWon"] == 0 and by_name["alice"]["claims"] == 1, \
        "a duplicate claim never pays twice"
    assert tally == effort(a, gid), "deterministic order and values"

    # both members compute the identical picture
    _merge(b, a, gid)
    assert effort(b, gid) == tally

    # a banned author's claims disappear identically everywhere
    a.ban_member(gid, b.peer_id, "spam")
    _merge(b, a, gid)
    assert all(row["peerId"] != b.peer_id for row in effort(a, gid))
    assert all(row["peerId"] != b.peer_id for row in effort(b, gid))


def test_jobs_and_results_never_render_as_chat(tmp_path):
    a, b, gid = _pair(tmp_path)
    file_id = _shared(a, gid)
    job = submit_job(a, gid, file_id, 2)
    _merge(b, a, gid)
    post_results(b, gid, job["jobId"], [{"taskId": 0, "outputHash": HASH}])
    _merge(a, b, gid)

    texts = [message["text"] for message in a.messages(gid)]
    assert not any("compute_job" in text or "compute_result" in text
                   for text in texts), texts
    assert texts == ["Shared file: data.bin (1,024 bytes)"], texts

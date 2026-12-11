"""Wave 4 rung 1, item 2 — live dispatch: consent/idle gate, verifiable
claims, real byte-range hashing, signed result batches.

A claim is a plan; the signed record is the result. Workers only ever
receive tasks over files they hold a complete verified copy of — a
missing copy is reported, never guessed at.
"""
import hashlib
import io

import pytest

from app.group_jobs import (claim_tasks, effort, execute_tasks, job_status,
                            submit_job)
from app.identity import Identity
from app.lan_files import FILE_STORE, LanFileStore
from app.lan_groups import LanGroupStore, _entry_from

FILE = b"0123456789abcdef" * 64          # 1024 bytes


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


def _expected(content: bytes, task_count: int) -> list[str]:
    size = len(content)
    return [hashlib.sha256(
        content[index * size // task_count:(index + 1) * size // task_count]
    ).hexdigest() for index in range(task_count)]


# ------------------------------------------------------------ claim gate

def test_claim_gate_is_consent_and_idle(tmp_path):
    a, b, gid = _pair(tmp_path)
    FILE_STORE.share_file(a, gid, "data.bin", io.BytesIO(FILE))
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    submit_job(a, gid, file_id, 4)

    refused = claim_tasks(a, FILE_STORE, gid, consent=False)
    assert refused["eligible"] is False and "consent" in refused["reason"]
    assert refused["tasks"] == []

    busy = claim_tasks(a, FILE_STORE, gid, consent=True, idle_percent=5)
    assert busy["eligible"] is False and "not offering work" in busy["reason"]
    assert busy["idlePercent"] == 5

    offered = claim_tasks(a, FILE_STORE, gid, consent=True,
                          idle_percent=60, threads=2)
    assert offered["eligible"] is True and offered["consented"] is True
    assert len(offered["tasks"]) == 4 and offered["capacity"] > 0
    # deterministic: the same state plans the same work
    again = claim_tasks(a, FILE_STORE, gid, consent=True,
                        idle_percent=60, threads=2)
    assert again["tasks"] == offered["tasks"]


def test_claim_refuses_jobs_over_missing_copies(tmp_path):
    a, b, gid = _pair(tmp_path)
    FILE_STORE.share_file(a, gid, "data.bin", io.BytesIO(FILE))
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    job = submit_job(a, gid, file_id, 4)
    _merge(b, a, gid)          # B learns the manifest and the job…

    b_files = LanFileStore(str(tmp_path / "b_files"))   # …but has no chunks
    claim = claim_tasks(b, b_files, gid, consent=True, idle_percent=60)
    assert claim["eligible"] is True, "the machine itself is fine"
    assert claim["tasks"] == [], "it must not be handed work it cannot verify"
    assert file_id in claim["missingFiles"], "the missing file is named"

    # …and execution refuses too, instead of hashing something it guesses
    with pytest.raises(ValueError, match="complete verified copy"):
        execute_tasks(b, b_files, gid,
                      [{"jobId": job["jobId"], "taskId": 0}])


# ------------------------------------------------------------ execute

def test_execute_hashes_real_byte_ranges_and_pays_once(tmp_path):
    a, b, gid = _pair(tmp_path)
    FILE_STORE.share_file(a, gid, "data.bin", io.BytesIO(FILE))
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    job = submit_job(a, gid, file_id, 4)
    _merge(b, a, gid)

    claim = claim_tasks(a, FILE_STORE, gid, consent=True, idle_percent=70)
    result = execute_tasks(a, FILE_STORE, gid, claim["tasks"])
    assert result["posted"] == 4 and result["batches"] == 1

    status = job_status(a, gid, job["jobId"])
    assert status["claimed"] == 4 and status["unclaimed"] == 0
    assert [row["outputHash"] for row in status["tasks"]] == \
        _expected(FILE, 4), "every output is the real sha256 of its range"
    assert all(row["username"] == "alice" for row in status["tasks"])

    tally = effort(a, gid)
    assert tally[0]["tasksWon"] == 4 and tally[0]["claims"] == 4

    # re-running the same tasks records duplicates but pays nothing extra
    execute_tasks(a, FILE_STORE, gid, claim["tasks"])
    status = job_status(a, gid, job["jobId"])
    assert status["duplicateClaims"] == 4
    tally = effort(a, gid)
    assert tally[0]["tasksWon"] == 4 and tally[0]["claims"] == 8, \
        "claims are counted, wins are not double-paid"


def test_two_workers_split_unclaimed_tasks(tmp_path):
    a, b, gid = _pair(tmp_path)
    FILE_STORE.share_file(a, gid, "data.bin", io.BytesIO(FILE))
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    b_files = LanFileStore(str(tmp_path / "b_files"))
    b_files.share_file(b, gid, "data.bin", io.BytesIO(FILE))  # same content
    assert b_files.list_files(b, gid)[0]["fileId"] == file_id, \
        "fileId is the content hash — identical bytes, identical id"
    job = submit_job(a, gid, file_id, 4)
    _merge(b, a, gid)
    _merge(a, b, gid)

    # B runs the first half
    claim_b = claim_tasks(b, b_files, gid, consent=True, idle_percent=60)
    assert len(claim_b["tasks"]) == 4
    execute_tasks(b, b_files, gid, claim_b["tasks"][:2])
    _merge(a, b, gid)

    # A only ever sees the unclaimed remainder
    claim_a = claim_tasks(a, FILE_STORE, gid, consent=True, idle_percent=60)
    assert [task["taskId"] for task in claim_a["tasks"]] == [2, 3], \
        "claimed tasks are not offered twice"
    execute_tasks(a, FILE_STORE, gid, claim_a["tasks"])
    _merge(b, a, gid)

    for store in (a, b):
        status = job_status(store, gid, job["jobId"])
        assert status["claimed"] == 4 and status["unclaimed"] == 0
    assert effort(a, gid) == effort(b, gid), "identical tally everywhere"
    by_name = {row["username"]: row for row in effort(a, gid)}
    assert by_name["alice"]["tasksWon"] == 2
    assert by_name["bobby"]["tasksWon"] == 2


def test_dispatch_records_never_render_as_chat(tmp_path):
    a, b, gid = _pair(tmp_path)
    FILE_STORE.share_file(a, gid, "data.bin", io.BytesIO(FILE))
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    submit_job(a, gid, file_id, 2)
    claim = claim_tasks(a, FILE_STORE, gid, consent=True, idle_percent=60)
    execute_tasks(a, FILE_STORE, gid, claim["tasks"])

    texts = [message["text"] for message in a.messages(gid)]
    assert texts == ["Shared file: data.bin (1,024 bytes)"], texts

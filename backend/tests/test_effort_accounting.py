"""Wave 4 rung 1, item 3 — effort accounting: the honest, recomputable
record of who helped.

Unique task wins (first claim pays once), total claims, jobs touched,
verified @names, deterministic order on every member's store. It is a
record, not a payment — nothing here converts into money.
"""
import io

from app.group_jobs import effort, post_results, submit_job
from app.identity import Identity
from app.lan_files import FILE_STORE
from app.lan_groups import LanGroupStore, _entry_from

FILE = b"0123456789abcdef" * 64
HASH = "a" * 64
HASH_B = "b" * 64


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


def test_effort_counts_jobs_touched_and_keeps_zero_win_rows(tmp_path):
    a, b, gid = _pair(tmp_path)
    FILE_STORE.share_file(a, gid, "data.bin", io.BytesIO(FILE))
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    job_one = submit_job(a, gid, file_id, 2)
    job_two = submit_job(a, gid, file_id, 3)   # different spec → different job
    _merge(b, a, gid)
    assert job_one["jobId"] != job_two["jobId"]

    # A wins every task of both jobs first…
    for job, count in ((job_one, 2), (job_two, 3)):
        post_results(a, gid, job["jobId"],
                     [{"taskId": index, "outputHash": HASH}
                      for index in range(count)])
    _merge(b, a, gid)
    # …B claims the same tasks afterwards: recorded, never paid twice
    for job, count in ((job_one, 2), (job_two, 3)):
        post_results(b, gid, job["jobId"],
                     [{"taskId": index, "outputHash": HASH_B}
                      for index in range(count)])
    _merge(a, b, gid)

    tally = effort(a, gid)
    by_name = {row["username"]: row for row in tally}
    assert by_name["alice"]["tasksWon"] == 5 and by_name["alice"]["jobs"] == 2
    assert by_name["bobby"]["tasksWon"] == 0, "all duplicates pay nothing"
    assert by_name["bobby"]["claims"] == 5, "the attempts stay on the record"
    assert by_name["bobby"]["jobs"] == 2, "jobs touched counts both jobs"
    assert all(row["banned"] is False for row in tally)
    assert tally == effort(a, gid), "deterministic"


def test_effort_is_identical_everywhere_and_sorted_by_help(tmp_path):
    a, b, gid = _pair(tmp_path)
    FILE_STORE.share_file(a, gid, "data.bin", io.BytesIO(FILE))
    file_id = FILE_STORE.list_files(a, gid)[0]["fileId"]
    job = submit_job(a, gid, file_id, 4)
    _merge(b, a, gid)

    # A wins 3, B wins 1 (B posts its single claim first for task 0)
    post_results(b, gid, job["jobId"], [{"taskId": 0, "outputHash": HASH}])
    _merge(a, b, gid)
    post_results(a, gid, job["jobId"],
                 [{"taskId": index, "outputHash": HASH_B}
                  for index in (1, 2, 3)])
    _merge(b, a, gid)

    tally_a = effort(a, gid)
    tally_b = effort(b, gid)
    assert tally_a == tally_b, "both stores compute the identical table"
    assert [row["username"] for row in tally_a] == ["alice", "bobby"], \
        "sorted by help: more unique wins first, ties by claims, then peer id"
    assert tally_a[0]["tasksWon"] == 3 and tally_a[1]["tasksWon"] == 1
    assert all(row["username"] for row in tally_a), "verified @names, not raw ids"

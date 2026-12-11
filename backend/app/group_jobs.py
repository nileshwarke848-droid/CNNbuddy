"""Signed independent-job records and effort accounting (Wave 4, Rung 1).

A job is a signed feed record over a file this group has shared. The v1 kind
is a byte-range scan: task *i* hashes its slice of the file, so every output
is checkable by anyone who holds the file — verification is arithmetic, not
the worker's word.

Rules every member recomputes identically:

  * jobId is content-derived — sha256 over (kind, fileId, taskCount) — so a
    record whose jobId does not match its own content parses as nothing;
  * results are signed batches of at most 25 task claims, each carrying the
    task's SHA-256 output;
  * a task pays **once**: the first claim in global (timestamp, author, seq)
    order wins; later claims — by anyone, including the same worker — are
    recorded as duplicates and never double-counted;
  * banned authors' claims are excluded, identically everywhere;
  * job and result records never render as chat.

Effort accounting is honest arithmetic over the feed, not a payment: the
docs say so plainly.
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from typing import Any, Optional

from .p2p import node_id

JOB_TYPE = "compute_job_v1"
RESULT_TYPE = "compute_result_v1"
JOB_KINDS = ("file-scan",)
MAX_TASKS = 1000
MAX_BATCH = 25
MAX_TITLE_CHARS = 80
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def job_id_for(file_id: str, task_count: int, kind: str = "file-scan") -> str:
    return hashlib.sha256(_canonical(
        {"fileId": str(file_id), "kind": str(kind),
         "taskCount": int(task_count)})).hexdigest()


def job_body(file_id: str, task_count: int, kind: str = "file-scan",
             issued_at: Optional[float] = None) -> str:
    payload = {
        "type": JOB_TYPE,
        "kind": str(kind),
        "fileId": str(file_id),
        "taskCount": int(task_count),
        "jobId": job_id_for(file_id, task_count, kind),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def result_body(job_id: str, tasks: list[dict[str, Any]],
                issued_at: Optional[float] = None) -> str:
    payload = {
        "type": RESULT_TYPE,
        "jobId": str(job_id),
        "tasks": list(tasks),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_job_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != JOB_TYPE:
        return None
    file_id, kind = value.get("fileId"), value.get("kind")
    task_count = value.get("taskCount")
    if not _hex64(file_id) or kind not in JOB_KINDS:
        return None
    if not isinstance(task_count, int) or isinstance(task_count, bool):
        return None
    if not 1 <= task_count <= MAX_TASKS:
        return None
    if value.get("jobId") != job_id_for(file_id, task_count, kind):
        return None   # jobId does not describe this content — tampered
    return {"kind": kind, "fileId": file_id, "taskCount": task_count,
            "jobId": value["jobId"], "issued_at": value.get("issued_at")}


def parse_result_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != RESULT_TYPE:
        return None
    job_id, tasks = value.get("jobId"), value.get("tasks")
    if not _hex64(job_id) or not isinstance(tasks, list):
        return None
    if not 1 <= len(tasks) <= MAX_BATCH:
        return None
    seen: set[int] = set()
    for task in tasks:
        if not isinstance(task, dict):
            return None
        task_id, output = task.get("taskId"), task.get("outputHash")
        if not isinstance(task_id, int) or isinstance(task_id, bool):
            return None
        if task_id < 0 or task_id in seen or not _hex64(output):
            return None
        seen.add(task_id)
    return {"jobId": job_id, "tasks": tasks,
            "issued_at": value.get("issued_at")}


def submit_job(groups, group_id: str, file_id: str, task_count: int,
               kind: str = "file-scan") -> dict[str, Any]:
    """Post a signed job over a file this group has shared."""
    from .lan_files import parse_manifest_body
    if kind not in JOB_KINDS:
        raise ValueError("Unknown job kind: " + str(kind))
    if not isinstance(task_count, int) or isinstance(task_count, bool) \
            or not 1 <= task_count <= MAX_TASKS:
        raise ValueError(f"Choose between 1 and {MAX_TASKS} tasks.")
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError(
                "This computer was removed from the group and cannot post jobs.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError(
                "This computer was banned from the group and cannot post jobs.")
        known = [parse_manifest_body(entry.body)
                 for chain in group["feed"].chains.values()
                 for entry in chain if entry.body is not None]
        if not any(manifest and manifest["fileId"] == file_id
                   for manifest in known):
            raise ValueError("That file is not shared in this group yet — "
                             "share it before submitting a job over it.")
        groups._ensure_own_claim(group)   # the name rides with the job
        groups._check_rate(group_id, groups.peer_id, "compute-job", 20)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             job_body(file_id, task_count, kind))
        groups._save()
        return {"jobId": job_id_for(file_id, task_count, kind),
                "fileId": file_id, "kind": kind, "taskCount": task_count}


def post_results(groups, group_id: str, job_id: str,
                 tasks: list[dict[str, Any]]) -> dict[str, Any]:
    """Post a signed batch of task claims for an existing job."""
    if not isinstance(tasks, list) or not 1 <= len(tasks) <= MAX_BATCH:
        raise ValueError(
            f"Send between 1 and {MAX_BATCH} task results per record.")
    for task in tasks:
        if not isinstance(task, dict):
            raise ValueError("Each result needs a taskId and an outputHash.")
        if not isinstance(task.get("taskId"), int) \
                or isinstance(task.get("taskId"), bool) or task["taskId"] < 0:
            raise ValueError("Each result needs a whole-number taskId.")
        if not _hex64(task.get("outputHash")):
            raise ValueError(
                "Each result needs a 64-character SHA-256 outputHash.")
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError(
                "This computer was removed from the group and cannot post results.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError(
                "This computer was banned from the group and cannot post results.")
        jobs = _scan_jobs(group)
        job = jobs.get(job_id)
        if job is None:
            raise ValueError("That compute job does not exist in this group.")
        limit = job[1]["taskCount"]
        for task in tasks:
            if task["taskId"] >= limit:
                raise ValueError(
                    f"taskId {task['taskId']} is outside this job (it has "
                    f"{limit} tasks, 0…{limit - 1}).")
        groups._ensure_own_claim(group)   # the name rides with the results
        groups._check_rate(group_id, groups.peer_id, "compute-result", 500)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             result_body(job_id, tasks))
        groups._save()
        return {"jobId": job_id, "tasks": len(tasks), "by": groups.peer_id}


def _scan_jobs(group) -> dict[str, tuple[tuple[float, str, int], dict]]:
    """First record per jobId in the global order (content-addressed, so
    re-submitted identical specs resolve to the same job)."""
    jobs: dict[str, tuple[tuple[float, str, int], dict]] = {}
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            job = parse_job_body(entry.body)
            if job is None:
                continue
            order = (entry.timestamp, author_pub, entry.seq)
            current = jobs.get(job["jobId"])
            if current is None or order < current[0]:
                jobs[job["jobId"]] = (
                    order, {**job, "author": author_pub, "seq": entry.seq})
    return jobs


def _scan_claims(group):
    """All result claims in the global order."""
    claims = []
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            result = parse_result_body(entry.body)
            if result is None:
                continue
            claims.append(((entry.timestamp, author_pub, entry.seq),
                           author_pub, result, entry.seq))
    claims.sort(key=lambda item: item[0])
    return claims


def job_status(groups, group_id: str, job_id: str) -> dict[str, Any]:
    """Per-task first-wins tally for one job — recomputed from the chain."""
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        jobs = _scan_jobs(group)
        job = jobs.get(job_id)
        if job is None:
            raise ValueError("That compute job does not exist in this group.")
        registry = groups._claim_registry(group, banned)
        winners: dict[int, dict] = {}
        duplicates: list[dict] = []
        for order, author, result, seq in _scan_claims(group):
            if author in banned or result["jobId"] != job_id:
                continue
            for task in result["tasks"]:
                claim = {"taskId": task["taskId"],
                         "worker": node_id(author),
                         "username": registry.display(author) or node_id(author),
                         "outputHash": task["outputHash"],
                         "at": result["issued_at"], "seq": seq}
                if task["taskId"] in winners:
                    duplicates.append(claim)
                else:
                    winners[task["taskId"]] = claim
        spec = job[1]
        return {"jobId": job_id, "kind": spec["kind"], "fileId": spec["fileId"],
                "taskCount": spec["taskCount"], "by": spec["author"],
                "seq": spec["seq"],
                "claimed": len(winners),
                "unclaimed": spec["taskCount"] - len(winners),
                "duplicateClaims": len(duplicates),
                "tasks": [winners[index] if index in winners else None
                          for index in range(spec["taskCount"])],
                "duplicates": duplicates}


def jobs(groups, group_id: str) -> list[dict[str, Any]]:
    """Every job with its claim counts — recomputed from the chain."""
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        jobs_found = _scan_jobs(group)
        claimed: dict[str, set[int]] = {}
        for _, author, result, _ in _scan_claims(group):
            if author in banned:
                continue
            claimed.setdefault(result["jobId"], set()).update(
                task["taskId"] for task in result["tasks"])
        out = []
        for job_id, (_, spec) in sorted(jobs_found.items()):
            done = len(claimed.get(job_id, set()))
            out.append({"jobId": job_id, "kind": spec["kind"],
                        "fileId": spec["fileId"],
                        "taskCount": spec["taskCount"],
                        "claimed": done,
                        "unclaimed": spec["taskCount"] - done,
                        "by": spec["author"], "seq": spec["seq"]})
        return out


def effort(groups, group_id: str) -> list[dict[str, Any]]:
    """Per-worker effort: unique task wins (first claim pays once), total
    claims, jobs touched — deterministic (-wins, -claims, peerId)."""
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)
        jobs_found = _scan_jobs(group)
        limits = {job_id_key: spec["taskCount"]
                  for job_id_key, (_, spec) in jobs_found.items()}
        wins: dict[str, set[tuple[str, int]]] = {}
        claims: dict[str, int] = {}
        touched: dict[str, set[str]] = {}
        seen: set[tuple[str, int]] = set()
        for _, author, result, _ in _scan_claims(group):
            if author in banned:
                continue
            peer = node_id(author)
            claims[peer] = claims.get(peer, 0) + len(result["tasks"])
            touched.setdefault(peer, set()).add(result["jobId"])
            limit = limits.get(result["jobId"])
            if limit is None:
                continue   # claim for a job this feed never recorded — inert
            for task in result["tasks"]:
                if task["taskId"] >= limit:
                    continue   # out of range — inert everywhere, same way
                key = (result["jobId"], task["taskId"])
                if key not in seen:
                    seen.add(key)
                    wins.setdefault(peer, set()).add(key)
        rows = []
        for peer in set(claims) | set(wins):
            rows.append({"peerId": peer,
                         "username": None,
                         "jobs": len(touched.get(peer, set())),
                         "tasksWon": len(wins.get(peer, set())),
                         "claims": claims.get(peer, 0),
                         "banned": False})
        name_by_peer = {}
        for author_pub in group["feed"].chains:
            if author_pub in banned:
                continue
            display = registry.display(author_pub)
            if display:
                name_by_peer[node_id(author_pub)] = display
        for row in rows:
            row["username"] = name_by_peer.get(row["peerId"])
        rows.sort(key=lambda row: (-row["tasksWon"], -row["claims"],
                                   row["peerId"]))
        return rows

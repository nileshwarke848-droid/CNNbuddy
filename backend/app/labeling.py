"""Labeling at group scale — tasks and signed votes in the group feed (Wave 3, item 2).

No annotation server: a task is a signed feed record naming a shared file, a
label space and a question; a vote is a signed record naming the task and one
label from that space. Every member rebuilds the same tally from the same
chain, in the same global order, with the same rules:

  * the taskId is content-derived — sha256 over (fileId, sorted labels,
    question) — so a task means exactly one thing to everyone, and a record
    whose taskId does not match its own content parses as nothing;
  * the latest vote per author wins (a vote is a current opinion, not a log);
  * banned authors' votes are excluded, identically everywhere;
  * votes and tasks never render as chat.

Verification is arithmetic over signatures — not a server's opinion.
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any, Optional

from .p2p import node_id

TASK_TYPE = "label_task"
RESULT_TYPE = "label_result"
MIN_LABELS, MAX_LABELS = 2, 20
MAX_LABEL_CHARS = 40
MAX_QUESTION_CHARS = 200


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def normalize_labels(labels: Any) -> list[str]:
    """Strip, drop empties, dedupe, sort — one canonical label space."""
    if not isinstance(labels, (list, tuple)):
        raise ValueError("Labels must be a list of short words.")
    cleaned = sorted({str(label).strip() for label in labels
                      if str(label).strip()})
    if not MIN_LABELS <= len(cleaned) <= MAX_LABELS:
        raise ValueError(
            f"Choose between {MIN_LABELS} and {MAX_LABELS} different labels.")
    if any(len(label) > MAX_LABEL_CHARS for label in cleaned):
        raise ValueError(f"Labels are limited to {MAX_LABEL_CHARS} characters.")
    return cleaned


def task_id_for(file_id: str, labels: list[str], question: str) -> str:
    return hashlib.sha256(_canonical(
        {"fileId": file_id, "labels": list(labels),
         "question": str(question)})).hexdigest()


def task_body(file_id: str, labels: list[str], question: str = "",
              issued_at: Optional[float] = None) -> str:
    payload = {
        "type": TASK_TYPE,
        "fileId": str(file_id),
        "labels": list(labels),
        "question": str(question)[:MAX_QUESTION_CHARS],
        "taskId": task_id_for(file_id, labels, str(question)[:MAX_QUESTION_CHARS]),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def result_body(task_id: str, choice: str, issued_at: Optional[float] = None) -> str:
    payload = {
        "type": RESULT_TYPE,
        "taskId": str(task_id),
        "choice": str(choice),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _hex64(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def parse_task_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != TASK_TYPE:
        return None
    file_id, labels, question = (value.get("fileId"), value.get("labels"),
                                 value.get("question"))
    if not _hex64(file_id) or not isinstance(question, str):
        return None
    if not isinstance(labels, list) or not MIN_LABELS <= len(labels) <= MAX_LABELS:
        return None
    if any(not isinstance(label, str) or not label or len(label) > MAX_LABEL_CHARS
           for label in labels):
        return None
    if len(set(labels)) != len(labels):
        return None
    if value.get("taskId") != task_id_for(file_id, labels, question):
        return None   # taskId does not describe this content — tampered
    return {"fileId": file_id, "labels": labels, "question": question,
            "taskId": value["taskId"], "issued_at": value.get("issued_at")}


def parse_result_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != RESULT_TYPE:
        return None
    task_id, choice = value.get("taskId"), value.get("choice")
    if not _hex64(task_id) or not isinstance(choice, str) or not choice:
        return None
    if len(choice) > MAX_LABEL_CHARS:
        return None
    return {"taskId": task_id, "choice": choice,
            "issued_at": value.get("issued_at")}


def _scan(groups, group_id: str):
    """All tasks and latest-per-author votes, in the global order."""
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        tasks: dict[str, tuple[tuple[float, str, int], dict]] = {}
        votes: dict[str, dict[str, tuple[tuple[float, str, int], dict]]] = {}
        for author_pub, chain in group["feed"].chains.items():
            for entry in chain:
                if entry.body is None:
                    continue
                order = (entry.timestamp, entry.author_pub, entry.seq)
                task = parse_task_body(entry.body)
                if task is not None:
                    current = tasks.get(task["taskId"])
                    if current is None or order < current[0]:
                        tasks[task["taskId"]] = (
                            order, {**task, "author": author_pub,
                                    "seq": entry.seq})
                    continue
                vote = parse_result_body(entry.body)
                if vote is None:
                    continue
                per_author = votes.setdefault(vote["taskId"], {})
                current = per_author.get(author_pub)
                if current is None or order > current[0]:
                    per_author[author_pub] = (order, {**vote,
                                                     "author": author_pub,
                                                     "seq": entry.seq})
        return group, banned, tasks, votes


def post_task(groups, group_id: str, file_id: str, labels: Any,
              question: str = "") -> dict[str, Any]:
    """Ask a labeling question about a file this group has shared."""
    from .lan_files import parse_manifest_body
    cleaned = normalize_labels(labels)
    question = str(question or "")[:MAX_QUESTION_CHARS]
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError("This computer was removed from the group and cannot post tasks.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError("This computer was banned from the group and cannot post tasks.")
        known = [parse_manifest_body(entry.body)
                 for chain in group["feed"].chains.values()
                 for entry in chain if entry.body is not None]
        if not any(manifest and manifest["fileId"] == file_id
                   for manifest in known):
            raise ValueError("That file is not shared in this group yet — "
                             "share it before asking for labels.")
        groups._check_rate(group_id, groups.peer_id, "label-task", 10)
        body = task_body(file_id, cleaned, question)
        group["feed"].append(groups._public_key_hex(), groups._private_key, body)
        groups._save()
        return {"taskId": task_id_for(file_id, cleaned, question),
                "fileId": file_id, "labels": cleaned, "question": question}


def post_result(groups, group_id: str, task_id: str, choice: str) -> dict[str, Any]:
    """Cast (or replace) this member's signed vote on a task."""
    choice = str(choice).strip()
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError("This computer was removed from the group and cannot vote.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError("This computer was banned from the group and cannot vote.")
        _, _, tasks, _ = _scan(groups, group_id)
        task = tasks.get(task_id)
        if task is None:
            raise ValueError("That labeling task does not exist in this group.")
        if choice not in task[1]["labels"]:
            raise ValueError(
                "Choose one of: " + ", ".join(task[1]["labels"]) + ".")
        groups._check_rate(group_id, groups.peer_id, "label-vote", 30)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             result_body(task_id, choice))
        groups._save()
        return {"taskId": task_id, "choice": choice, "by": groups.peer_id}


def collect(groups, group_id: str) -> list[dict[str, Any]]:
    """Every task with its tally and votes — recomputed from the chain."""
    group, banned, tasks, votes = _scan(groups, group_id)
    registry = groups._claim_registry(group, banned)
    out = []
    for task_id, (_, task) in sorted(tasks.items()):
        voters = []
        tally: dict[str, int] = {label: 0 for label in task["labels"]}
        for author, (order, vote) in sorted(votes.get(task_id, {}).items(),
                                            key=lambda item: item[1][0]):
            if author in banned:
                continue
            if vote["choice"] not in tally:
                continue   # vote for a label this task does not have — inert
            peer = node_id(author)
            tally[vote["choice"]] += 1
            voters.append({"peerId": peer,
                           "username": registry.display(author) or peer,
                           "choice": vote["choice"], "at": vote["issued_at"],
                           "seq": vote["seq"]})
        out.append({"taskId": task_id, "fileId": task["fileId"],
                    "labels": task["labels"], "question": task["question"],
                    "by": task["author"], "tally": tally,
                    "votes": len(voters), "voters": voters})
    return out


def task_results(groups, group_id: str, task_id: str) -> dict[str, Any]:
    for task in collect(groups, group_id):
        if task["taskId"] == task_id:
            return task
    raise ValueError("That labeling task does not exist in this group.")

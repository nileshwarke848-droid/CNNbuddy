"""Signed training runs and checkpoint chains (Wave 4, Rung 2, item 1).

Tamper-proof training starts with an append-only history nobody can
rewrite: a run is a signed, content-addressed record, and every
checkpoint links to the one before it — `checkpointId` =
sha256({runId, round, weightsHash, prevCheckpointId, metrics}). Skip a
round, reorder history, or edit a metric and the arithmetic stops
matching: verification names the break instead of trusting a story.

Chain rules every member recomputes identically (global
(timestamp, author, seq) order):

  * genesis is round 0 linked to the all-zero prev;
  * the first record that extends the current head is canonical;
  * a later record for a round the chain already has — a fork sibling or
    a stale late arrival — is an **orphan**: recorded, never applied;
  * a record that skips a round or links nowhere real is **broken** and
    fails verification with the exact mismatch;
  * run and checkpoint records never render as chat.

Weights bytes travel outside the feed (bundle protocol); the feed pins
their SHA-256, so acceptance is arithmetic over hashes, not trust.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from typing import Any, Optional

from .p2p import node_id

RUN_TYPE = "train_run_v1"
CHECKPOINT_TYPE = "train_checkpoint_v1"
GENESIS = "0" * 64
MAX_ROUNDS = 9999
MAX_TITLE_CHARS = 120
MAX_SPEC_CHARS = 2048
METRIC_KEYS = ("loss", "accuracy")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def _valid_metrics(metrics: Any) -> bool:
    if not isinstance(metrics, dict) or not metrics:
        return False
    if set(metrics) - set(METRIC_KEYS):
        return False
    for value in metrics.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)):
            return False
    return True


def run_id_for(title: str, spec: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(
        {"title": str(title), "spec": spec})).hexdigest()


def run_body(title: str, spec: dict[str, Any],
             issued_at: Optional[float] = None) -> str:
    payload = {
        "type": RUN_TYPE,
        "title": str(title),
        "spec": spec,
        "runId": run_id_for(title, spec),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def checkpoint_id_for(run_id: str, round_index: int, weights_hash: str,
                      prev: str, metrics: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical(
        {"metrics": metrics, "prevCheckpointId": str(prev),
         "round": int(round_index), "runId": str(run_id),
         "weightsHash": str(weights_hash)})).hexdigest()


def checkpoint_body(run_id: str, round_index: int, weights_hash: str,
                    prev: str, metrics: dict[str, Any],
                    issued_at: Optional[float] = None) -> str:
    """Build a checkpoint record — raises with a fix-it message on bad
    input so nothing inert ever reaches the feed."""
    if not _hex64(run_id) or not _hex64(weights_hash):
        raise ValueError("runId and weightsHash must be 64-character SHA-256 values.")
    if not _hex64(prev):
        raise ValueError("prevCheckpointId must be a 64-character SHA-256 "
                         "(the all-zero genesis for round 0).")
    if not isinstance(round_index, int) or isinstance(round_index, bool) \
            or not 0 <= round_index <= MAX_ROUNDS:
        raise ValueError(f"Round must be a whole number between 0 and {MAX_ROUNDS}.")
    if not _valid_metrics(metrics):
        raise ValueError("Declare at least one metric — loss and/or "
                         "accuracy — as a finite number.")
    payload = {
        "type": CHECKPOINT_TYPE,
        "runId": str(run_id),
        "round": int(round_index),
        "weightsHash": str(weights_hash),
        "prevCheckpointId": str(prev),
        "metrics": metrics,
        "checkpointId": checkpoint_id_for(run_id, round_index, weights_hash,
                                          prev, metrics),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_run_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != RUN_TYPE:
        return None
    title, spec = value.get("title"), value.get("spec")
    if not isinstance(title, str) or not 1 <= len(title) <= MAX_TITLE_CHARS:
        return None
    if not isinstance(spec, dict):
        return None
    try:
        encoded = _canonical(spec)
    except (TypeError, ValueError):
        return None
    if len(encoded) > MAX_SPEC_CHARS:
        return None
    if value.get("runId") != run_id_for(title, spec):
        return None   # runId does not describe this content — tampered
    return {"title": title, "spec": spec, "runId": value["runId"],
            "issued_at": value.get("issued_at")}


def parse_checkpoint_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != CHECKPOINT_TYPE:
        return None
    run_id = value.get("runId")
    round_index = value.get("round")
    weights_hash = value.get("weightsHash")
    prev = value.get("prevCheckpointId")
    metrics = value.get("metrics")
    if not _hex64(run_id) or not _hex64(weights_hash) or not _hex64(prev):
        return None
    if not isinstance(round_index, int) or isinstance(round_index, bool) \
            or not 0 <= round_index <= MAX_ROUNDS:
        return None
    if not _valid_metrics(metrics):
        return None
    if value.get("checkpointId") != checkpoint_id_for(
            run_id, round_index, weights_hash, prev, metrics):
        return None   # checkpointId does not describe this content — tampered
    return {"runId": run_id, "round": round_index,
            "weightsHash": weights_hash, "prevCheckpointId": prev,
            "metrics": metrics, "checkpointId": value["checkpointId"],
            "issued_at": value.get("issued_at")}


# ------------------------------------------------------------- feed access

def _scan_runs(group) -> dict[str, tuple[tuple[float, str, int], dict]]:
    runs: dict[str, tuple[tuple[float, str, int], dict]] = {}
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            run = parse_run_body(entry.body)
            if run is None:
                continue
            order = (entry.timestamp, author_pub, entry.seq)
            current = runs.get(run["runId"])
            if current is None or order < current[0]:
                runs[run["runId"]] = (
                    order, {**run, "author": author_pub, "seq": entry.seq})
    return runs


def _checkpoint_records(group, run_id: str):
    records = []
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            checkpoint = parse_checkpoint_body(entry.body)
            if checkpoint is None or checkpoint["runId"] != run_id:
                continue
            records.append(((entry.timestamp, author_pub, entry.seq),
                            author_pub, checkpoint, entry.seq))
    records.sort(key=lambda item: item[0])
    return records


def start_run(groups, group_id: str, title: str, spec: dict[str, Any]) -> dict[str, Any]:
    """Post a signed training run (content-addressed by title + spec)."""
    title = str(title or "").strip()[:MAX_TITLE_CHARS]
    if not title:
        raise ValueError("Give the run a short title.")
    if not isinstance(spec, dict):
        raise ValueError("The run spec must be a JSON object.")
    try:
        encoded = _canonical(spec)
    except (TypeError, ValueError) as exc:
        raise ValueError("The run spec must be JSON-serializable.") from exc
    if len(encoded) > MAX_SPEC_CHARS:
        raise ValueError(
            f"The run spec is too large (limit {MAX_SPEC_CHARS} characters "
            "of JSON — reference files by their hash, do not inline them).")
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError(
                "This computer was removed from the group and cannot start runs.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError(
                "This computer was banned from the group and cannot start runs.")
        groups._ensure_own_claim(group)   # the name rides with the run
        groups._check_rate(group_id, groups.peer_id, "train-run", 10)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             run_body(title, spec))
        groups._save()
        return {"runId": run_id_for(title, spec), "title": title, "spec": spec}


def chain_state(groups, group_id: str, run_id: str) -> dict[str, Any]:
    """Recompute the canonical checkpoint chain for a run: first record
    that extends the head wins, forks and stale rounds are orphans,
    skips and dead links are breaks — identical on every store."""
    with groups._lock:
        group = groups._get_group(group_id)
        runs = _scan_runs(group)
        run = runs.get(run_id)
        if run is None:
            raise ValueError("That training run does not exist in this group.")
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)

        def describe(author: str, checkpoint: dict, seq: int,
                     reason: str = "") -> dict:
            username = None if author in banned else registry.display(author)
            row = {"round": checkpoint["round"],
                   "checkpointId": checkpoint["checkpointId"],
                   "weightsHash": checkpoint["weightsHash"],
                   "metrics": checkpoint["metrics"],
                   "author": author,
                   "username": username or node_id(author),
                   "seq": seq, "at": checkpoint["issued_at"]}
            if reason:
                row["reason"] = reason
            return row

        head_id = GENESIS
        head_round = -1
        canonical: list[dict] = []
        orphans: list[dict] = []
        broken: list[dict] = []
        for order, author, checkpoint, seq in _checkpoint_records(group, run_id):
            if checkpoint["round"] == head_round + 1 \
                    and checkpoint["prevCheckpointId"] == head_id:
                canonical.append(describe(author, checkpoint, seq))
                head_id = checkpoint["checkpointId"]
                head_round = checkpoint["round"]
            elif checkpoint["round"] <= head_round:
                orphans.append(describe(
                    author, checkpoint, seq,
                    "a canonical checkpoint already exists for this round"))
            else:
                broken.append(describe(
                    author, checkpoint, seq,
                    f"links round {checkpoint['round']} to "
                    f"{checkpoint['prevCheckpointId'][:12]}… but the chain "
                    f"head is round {head_round} ({head_id[:12]}…)"))
        reasons = [row["reason"] for row in broken]
        return {
            "runId": run_id,
            "title": run[1]["title"],
            "head": head_id if canonical else None,
            "headRound": head_round if canonical else None,
            "canonical": canonical,
            "orphans": orphans,
            "broken": broken,
            "ok": not broken,
            "reasons": reasons,
        }


def verify_chain(groups, group_id: str, run_id: str) -> dict[str, Any]:
    """{ok, reasons} — never raises on a bad chain (only on unknown run)."""
    state = chain_state(groups, group_id, run_id)
    return {"ok": state["ok"], "reasons": state["reasons"],
            "head": state["head"], "headRound": state["headRound"],
            "orphans": len(state["orphans"])}


def post_checkpoint(groups, group_id: str, run_id: str, round_index: int,
                    weights_hash: str, metrics: dict[str, Any]) -> dict[str, Any]:
    """Append the next checkpoint, linked to this store's current head."""
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError(
                "This computer was removed from the group and cannot post checkpoints.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError(
                "This computer was banned from the group and cannot post checkpoints.")
        if not isinstance(round_index, int) or isinstance(round_index, bool) \
                or not 0 <= round_index <= MAX_ROUNDS:
            raise ValueError(
                f"Round must be a whole number between 0 and {MAX_ROUNDS}.")
        if not _hex64(weights_hash):
            raise ValueError(
                "weightsHash must be a 64-character SHA-256 of the "
                "submitted weights.")
        if not _valid_metrics(metrics):
            raise ValueError("Declare at least one metric — loss and/or "
                             "accuracy — as a finite number.")
        runs = _scan_runs(group)
        if run_id not in runs:
            raise ValueError("That training run does not exist in this group.")
        state = chain_state(groups, group_id, run_id)
        expected_round = (state["headRound"] + 1) if state["head"] else 0
        expected_prev = state["head"] or GENESIS
        if state["head"] is not None and state["headRound"] is not None \
                and round_index <= state["headRound"]:
            raise ValueError(
                f"Round {round_index} already has a canonical checkpoint on "
                f"this chain (head is round {state['headRound']}).")
        if round_index != expected_round:
            raise ValueError(
                f"The next checkpoint must be round {expected_round}, "
                f"linked to {expected_prev[:12]}… — got round {round_index}. "
                "Wait for or adopt the current head before adding to it.")
        body = checkpoint_body(run_id, round_index, weights_hash,
                               expected_prev, metrics)
        groups._ensure_own_claim(group)   # the name rides with the chain
        groups._check_rate(group_id, groups.peer_id, "train-checkpoint", 100)
        group["feed"].append(groups._public_key_hex(), groups._private_key, body)
        groups._save()
        checkpoint_id = checkpoint_id_for(run_id, round_index, weights_hash,
                                          expected_prev, metrics)
        return {"checkpointId": checkpoint_id, "runId": run_id,
                "round": round_index, "prevCheckpointId": expected_prev,
                "head": checkpoint_id}


def runs(groups, group_id: str) -> list[dict[str, Any]]:
    """Every run with its current chain head — recomputed from the chain."""
    with groups._lock:
        group = groups._get_group(group_id)
        found = _scan_runs(group)
        out = []
        for run_id, (_, run) in sorted(found.items()):
            state = _chain_state_locked(group, run_id)
            out.append({"runId": run_id, "title": run["title"],
                        "spec": run["spec"], "by": run["author"],
                        "seq": run["seq"], "head": state["head"],
                        "headRound": state["headRound"],
                        "ok": state["ok"], "reasons": state["reasons"]})
        return out


def _chain_state_locked(group, run_id: str) -> dict[str, Any]:
    """The chain walk for a caller that already holds the store lock."""
    runs_found = _scan_runs(group)
    if run_id not in runs_found:
        raise ValueError("That training run does not exist in this group.")
    head_id = GENESIS
    head_round = -1
    canonical: list[dict] = []
    orphans: list[dict] = []
    broken: list[dict] = []
    for order, author, checkpoint, seq in _checkpoint_records(group, run_id):
        if checkpoint["round"] == head_round + 1 \
                and checkpoint["prevCheckpointId"] == head_id:
            canonical.append(checkpoint)
            head_id = checkpoint["checkpointId"]
            head_round = checkpoint["round"]
        elif checkpoint["round"] <= head_round:
            orphans.append(checkpoint)
        else:
            broken.append(checkpoint)
    return {"head": head_id if canonical else None,
            "headRound": head_round if canonical else None,
            "canonical": canonical, "orphans": orphans,
            "broken": broken, "ok": not broken,
            "reasons": [
                f"round {row['round']} links round {row['round']} to "
                f"{row['prevCheckpointId'][:12]}… but the chain head is "
                f"round {head_round} ({head_id[:12]}…)"
                for row in broken]}

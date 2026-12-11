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

Spot-check verdicts (item 2): before round N+1 may build on round N, a
member OTHER than the submitter must post a signed accept verdict after
re-evaluating the weights on held-out data. A signed **refuse** verdict
excludes that checkpoint from the chain entirely — it never occupies its
round (so a clean re-submission of the round works), and any child that
linked to it breaks verification with the exact mismatch until the round
is re-posted. Refusals are final for that checkpoint id; the retry path
is a new checkpoint (new weights → new id). Verdicts are signed claims
with names on them — honest attribution, rate-limited, never anonymous.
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
VERDICT_TYPE = "train_verdict_v1"
VERDICTS = ("accept", "refuse")
CLOSE_TYPE = "train_round_close_v1"
MAX_STRAGGLERS = 50
GENESIS = "0" * 64
MAX_ROUNDS = 9999
MAX_TITLE_CHARS = 120
MAX_SPEC_CHARS = 2048
METRIC_KEYS = ("loss", "accuracy")
# Spot-check policy: declared vs held-out re-evaluation, and regression
# against the previous accepted round. Deliberately simple and stated in
# the docs — every number below is visible in refusal details.
MEASURED_TOLERANCE = {"loss": None,      # loss: max(0.05, 10% of declared)
                      "accuracy": 0.03}  # absolute
MAX_ACCURACY_DROP = 0.10
MAX_LOSS_GROWTH = 3.0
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


def verdict_body(run_id: str, checkpoint_id: str, verdict: str,
                 check: str, detail: str,
                 issued_at: Optional[float] = None) -> str:
    payload = {
        "type": VERDICT_TYPE,
        "runId": str(run_id),
        "checkpointId": str(checkpoint_id),
        "verdict": str(verdict),
        "check": str(check),
        "detail": str(detail),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_verdict_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != VERDICT_TYPE:
        return None
    run_id = value.get("runId")
    checkpoint_id = value.get("checkpointId")
    verdict = value.get("verdict")
    check, detail = value.get("check"), value.get("detail")
    if not _hex64(run_id) or not _hex64(checkpoint_id):
        return None
    if verdict not in VERDICTS:
        return None
    if not isinstance(check, str) or not 1 <= len(check) <= 80:
        return None
    if not isinstance(detail, str) or not 1 <= len(detail) <= 200:
        return None
    return {"runId": run_id, "checkpointId": checkpoint_id,
            "verdict": verdict, "check": check, "detail": detail,
            "issued_at": value.get("issued_at")}


def close_body(run_id: str, round_index: int, stragglers: list[str],
               issued_at: Optional[float] = None) -> str:
    payload = {
        "type": CLOSE_TYPE,
        "runId": str(run_id),
        "round": int(round_index),
        "stragglers": list(stragglers),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_close_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != CLOSE_TYPE:
        return None
    run_id = value.get("runId")
    round_index = value.get("round")
    stragglers = value.get("stragglers")
    if not _hex64(run_id):
        return None
    if not isinstance(round_index, int) or isinstance(round_index, bool) \
            or not 0 <= round_index <= MAX_ROUNDS:
        return None
    if not isinstance(stragglers, list) \
            or len(stragglers) > MAX_STRAGGLERS:
        return None
    if any(not _hex64(author) for author in stragglers) \
            or len(set(stragglers)) != len(stragglers):
        return None
    return {"runId": run_id, "round": round_index,
            "stragglers": stragglers,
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


def _verdict_records(group, run_id: str):
    records = []
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            verdict = parse_verdict_body(entry.body)
            if verdict is None or verdict["runId"] != run_id:
                continue
            records.append(((entry.timestamp, author_pub, entry.seq),
                            author_pub, verdict, entry.seq))
    records.sort(key=lambda item: item[0])
    return records


def _close_records(group, run_id: str):
    records = []
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            close = parse_close_body(entry.body)
            if close is None or close["runId"] != run_id:
                continue
            records.append(((entry.timestamp, author_pub, entry.seq),
                            author_pub, close, entry.seq))
    records.sort(key=lambda item: item[0])
    return records


def _has_accept(group, run_id: str, checkpoint_id: str, *,
                head_author: str, head_order: tuple, banned: set[str]) -> bool:
    """A usable accept: non-banned, not the submitter, posted after the
    checkpoint it judges."""
    for order, author, verdict, _ in _verdict_records(group, run_id):
        if verdict["verdict"] != "accept" \
                or verdict["checkpointId"] != checkpoint_id:
            continue
        if author in banned or author == head_author:
            continue
        if order <= head_order:
            continue
        return True
    return False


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


def checkpoint_from_session(groups, group_id: str, *, title: str,
                            spec: dict[str, Any], weights_hash: str,
                            metrics: dict[str, Any]) -> dict[str, Any]:
    """Bridge a finished training session into the tamper-proof chain.

    The first time this (title, spec) trains, the run is created; every
    finished session then posts its final weights as the next checkpoint
    — and the existing gates apply from then on: a member other than the
    submitter must accept round N before N+1 can build, refusals keep the
    round open for an honest re-submission, and closes seal gaps. This is
    what makes the from-scratch small-model path tamper-proof end to end.

    Returns {"runId", "created", "checkpoint"}. Raises ValueError with
    the gate's own wording when the chain refuses the post.
    """
    run_id = run_id_for(title, spec)
    created = False
    try:
        state = chain_state(groups, group_id, run_id)
    except ValueError:
        start_run(groups, group_id, title, spec)
        state = chain_state(groups, group_id, run_id)
        created = True
    round_index = (state["headRound"] + 1) if state["head"] else 0
    checkpoint = post_checkpoint(groups, group_id, run_id, round_index,
                                 weights_hash, metrics)
    return {"runId": run_id, "created": created, "checkpoint": checkpoint}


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

        records = _checkpoint_records(group, run_id)
        orders_by_id: dict[str, tuple] = {}
        for order, author, checkpoint, seq in records:
            orders_by_id.setdefault(checkpoint["checkpointId"], order)
        # Pre-pass: round closes (first non-banned per round) — a sealed
        # round never takes a late checkpoint, and sealed gaps are the
        # only way the chain skips a round.
        close_orders: dict[int, tuple] = {}
        for order, author, close, _ in _close_records(group, run_id):
            if author in banned:
                continue
            close_orders.setdefault(close["round"], order)
        # Pre-pass: signed refusals that post-date their checkpoint exclude
        # it from the chain — it never occupies its round. A refusal cannot
        # be written before the checkpoint exists (ids are predictable).
        refusals: dict[str, dict] = {}
        for order, author, verdict, seq in _verdict_records(group, run_id):
            if verdict["verdict"] != "refuse" or author in banned:
                continue
            target_order = orders_by_id.get(verdict["checkpointId"])
            if target_order is None or order <= target_order:
                continue
            refuser = registry.display(author)
            refusals.setdefault(verdict["checkpointId"], {
                "username": refuser or node_id(author),
                "check": verdict["check"], "detail": verdict["detail"]})
        head_id = GENESIS
        head_round = -1
        canonical: list[dict] = []
        orphans: list[dict] = []
        broken: list[dict] = []
        refused: list[dict] = []
        for order, author, checkpoint, seq in records:
            if checkpoint["checkpointId"] in refusals:
                info = refusals[checkpoint["checkpointId"]]
                refused.append(describe(
                    author, checkpoint, seq,
                    f"refused by {info['username']} ({info['check']}): "
                    f"{info['detail']}"))
                continue
            own_close = close_orders.get(checkpoint["round"])
            if own_close is not None and own_close < order:
                orphans.append(describe(
                    author, checkpoint, seq,
                    "this round was closed with no checkpoint before this "
                    "one arrived — a late straggler's submission is stale, "
                    "never the chain"))
                continue
            links_head = checkpoint["prevCheckpointId"] == head_id
            step = checkpoint["round"] == head_round + 1
            gap = (checkpoint["round"] > head_round + 1
                   and all(r in close_orders and close_orders[r] < order
                           for r in range(head_round + 1,
                                          checkpoint["round"])))
            if links_head and (step or gap):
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
        # Superseded: unlinkable records whose round now has a canonical
        # checkpoint (children of a later-refused link, then re-posted) —
        # informational, not a verification failure.
        canonical_rounds = {row["round"] for row in canonical}
        kept_broken: list[dict] = []
        for row in broken:
            if row["round"] in canonical_rounds:
                orphans.append({**row, "reason": (
                    "links to a refused or superseded checkpoint; this "
                    f"round has a canonical checkpoint instead")})
            else:
                kept_broken.append(row)
        broken = kept_broken
        reasons = [row["reason"] for row in broken]
        return {
            "runId": run_id,
            "title": run[1]["title"],
            "head": head_id if canonical else None,
            "headRound": head_round if canonical else None,
            "canonical": canonical,
            "orphans": orphans,
            "broken": broken,
            "refused": refused,
            "closedRounds": sorted(close_orders),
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
        canonical_rounds_now = {row["round"] for row in state["canonical"]}
        if round_index in canonical_rounds_now:
            raise ValueError(
                f"Round {round_index} already has a canonical checkpoint on "
                f"this chain (head is round {state['headRound']}).")
        closed_rounds = set(state["closedRounds"])
        if round_index in closed_rounds:
            raise ValueError(
                f"Round {round_index} was closed with no accepted "
                "checkpoint — a late submission becomes a stale orphan, "
                "not the chain. Submit the next open round instead.")
        if round_index > expected_round:
            missing = [r for r in range(expected_round, round_index)
                       if r not in closed_rounds]
            if missing:
                raise ValueError(
                    f"The next checkpoint must be round {expected_round} — "
                    f"round(s) {', '.join(str(r) for r in missing)} are "
                    "neither checkpointed nor closed. Close each empty "
                    f"round before skipping ahead; got round {round_index}.")
        elif round_index != expected_round:
            raise ValueError(
                f"The next checkpoint must be round {expected_round}, "
                f"linked to {expected_prev[:12]}… — got round {round_index}. "
                "Wait for or adopt the current head before adding to it.")
        if state["head"] is not None:
            head_id = state["head"]
            head_record = next(
                (row for row in _checkpoint_records(group, run_id)
                 if row[2]["checkpointId"] == head_id), None)
            if head_record is not None:
                banned = set(groups._ban_state(group))
                if not _has_accept(group, run_id, head_id,
                                   head_author=head_record[1],
                                   head_order=head_record[0], banned=banned):
                    raise ValueError(
                        f"Round {state['headRound']} has not passed its "
                        f"spot-check yet — a member other than its "
                        f"submitter must post an accept verdict for "
                        f"{head_id[:12]}… before round {round_index} can "
                        f"build on it.")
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


def close_round(groups, group_id: str, run_id: str,
                round_index: int) -> dict[str, Any]:
    """Seal the next open round when no checkpoint arrived: names the
    stragglers (members who submitted earlier rounds but not this one)
    and makes the gap skippable — the chain never waits forever on one
    slow computer. Closes are signed claims with names on them; only the
    next open round can be closed, never a future one."""
    if not isinstance(round_index, int) or isinstance(round_index, bool) \
            or not 0 <= round_index <= MAX_ROUNDS:
        raise ValueError(
            f"Round must be a whole number between 0 and {MAX_ROUNDS}.")
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError(
                "This computer was removed from the group and cannot close rounds.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError(
                "This computer was banned from the group and cannot close rounds.")
        if run_id not in _scan_runs(group):
            raise ValueError("That training run does not exist in this group.")
        state = chain_state(groups, group_id, run_id)
        expected_round = (state["headRound"] + 1) if state["head"] else 0
        if state["headRound"] is not None and round_index <= state["headRound"]:
            raise ValueError(
                f"Round {round_index} already has a canonical checkpoint — "
                "nothing to close.")
        if round_index in set(state["closedRounds"]):
            raise ValueError(f"Round {round_index} was already closed.")
        if round_index > expected_round:
            raise ValueError(
                f"Only the next open round can be closed (round "
                f"{expected_round}) — never a future one.")
        banned = set(groups._ban_state(group))
        prior: set[str] = set()
        present: set[str] = set()
        for _, author, checkpoint, _ in _checkpoint_records(group, run_id):
            if author in banned:
                continue
            if checkpoint["round"] < round_index:
                prior.add(author)
            elif checkpoint["round"] == round_index:
                present.add(author)
        stragglers = sorted(prior - present)[:MAX_STRAGGLERS]
        groups._ensure_own_claim(group)   # the name rides with the close
        groups._check_rate(group_id, groups.peer_id, "train-close", 50)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             close_body(run_id, round_index, stragglers))
        groups._save()
        return {"runId": run_id, "round": round_index,
                "stragglers": [node_id(author) for author in stragglers],
                "stragglerCount": len(stragglers)}


def round_closes(groups, group_id: str, run_id: str) -> list[dict[str, Any]]:
    """Every round close on a run, in feed order, with names."""
    with groups._lock:
        group = groups._get_group(group_id)
        if run_id not in _scan_runs(group):
            raise ValueError("That training run does not exist in this group.")
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)
        out = []
        for order, author, close, seq in _close_records(group, run_id):
            username = None if author in banned else registry.display(author)
            out.append({"round": close["round"],
                        "stragglers": close["stragglers"],
                        "author": author,
                        "username": username or node_id(author),
                        "seq": seq, "at": close["issued_at"]})
        return out


def spot_check(groups, group_id: str, run_id: str, checkpoint_id: str,
               *, measured: dict[str, Any]) -> dict[str, Any]:
    """Re-evaluate a chain checkpoint's declared metrics against the
    caller's held-out measurements, then post the signed verdict.

    `measured` must be the numbers from actually re-evaluating the
    submitted weights on held-out data — this function applies the
    policy and signs the result; it never invents a measurement. Any
    declared metric without a usable measurement refuses (nothing is
    accepted unverified). Accepts from the submitter never count.
    """
    if not isinstance(measured, dict):
        raise ValueError("measured must hold the held-out numbers from "
                         "re-evaluating the weights.")
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError(
                "This computer was removed from the group and cannot post verdicts.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError(
                "This computer was banned from the group and cannot post verdicts.")
        if run_id not in _scan_runs(group):
            raise ValueError("That training run does not exist in this group.")
        state = chain_state(groups, group_id, run_id)
        target = next((row for row in state["canonical"]
                       if row["checkpointId"] == checkpoint_id), None)
        if target is None:
            if any(row["checkpointId"] == checkpoint_id
                   for row in state["refused"]):
                raise ValueError(
                    "That checkpoint was already refused — re-submit the "
                    "round with new weights (a new checkpoint id).")
            raise ValueError(
                "That checkpoint is not on this run's chain — only a "
                "current chain checkpoint can be spot-checked.")
        previous = None
        for index, row in enumerate(state["canonical"]):
            if row["checkpointId"] == checkpoint_id and index > 0:
                previous = state["canonical"][index - 1]["metrics"]
        declared = target["metrics"]
        check: Optional[str] = None
        detail: Optional[str] = None
        for key in sorted(declared):
            value = measured.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) \
                    or not math.isfinite(float(value)):
                check, detail = (
                    "spot-check incomplete",
                    f"the held-out re-evaluation produced no usable {key} "
                    "number — nothing is accepted unverified")
                break
            declared_value, measured_value = float(declared[key]), float(value)
            tolerance = (max(0.05, 0.10 * abs(declared_value))
                         if key == "loss"
                         else MEASURED_TOLERANCE["accuracy"])
            if abs(declared_value - measured_value) > tolerance:
                check, detail = (
                    "declared-vs-measured",
                    f"{key} was declared {declared_value} but the held-out "
                    f"re-evaluation measured {measured_value} "
                    f"(tolerance {tolerance})")
                break
        if check is None and previous:
            if "accuracy" in measured and "accuracy" in previous:
                prev_acc = float(previous["accuracy"])
                meas_acc = float(measured["accuracy"])
                if meas_acc < prev_acc - MAX_ACCURACY_DROP:
                    check, detail = (
                        "regression",
                        f"held-out accuracy fell from {prev_acc} to "
                        f"{meas_acc} versus the previous round "
                        f"(max drop {MAX_ACCURACY_DROP})")
            if check is None and "loss" in measured and "loss" in previous:
                prev_loss = float(previous["loss"])
                meas_loss = float(measured["loss"])
                if meas_loss > prev_loss * MAX_LOSS_GROWTH + 0.1:
                    check, detail = (
                        "regression",
                        f"held-out loss grew from {prev_loss} to "
                        f"{meas_loss} versus the previous round "
                        f"(max growth x{MAX_LOSS_GROWTH})")
        verdict = "refuse" if check else "accept"
        if check is None:
            check = "spot-check"
            detail = ("declared metrics match the held-out re-evaluation; "
                      "no regression versus the previous round")
        if verdict == "accept" and target["author"] == groups._public_key_hex():
            raise ValueError(
                "You cannot accept your own checkpoint — another member "
                "must spot-check it.")
        detail = detail[:200]
        groups._ensure_own_claim(group)   # the name rides with the verdict
        groups._check_rate(group_id, groups.peer_id, "train-verdict", 100)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             verdict_body(run_id, checkpoint_id, verdict,
                                          check, detail))
        groups._save()
        return {"verdict": verdict, "check": check, "detail": detail,
                "checkpointId": checkpoint_id, "runId": run_id}


def verdicts(groups, group_id: str, run_id: str) -> list[dict[str, Any]]:
    """Every spot-check verdict on a run, in feed order, with names —
    recomputed from the chain."""
    with groups._lock:
        group = groups._get_group(group_id)
        if run_id not in _scan_runs(group):
            raise ValueError("That training run does not exist in this group.")
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)
        out = []
        for order, author, verdict, seq in _verdict_records(group, run_id):
            username = None if author in banned else registry.display(author)
            out.append({"checkpointId": verdict["checkpointId"],
                        "verdict": verdict["verdict"],
                        "check": verdict["check"],
                        "detail": verdict["detail"],
                        "author": author,
                        "username": username or node_id(author),
                        "seq": seq, "at": verdict["issued_at"]})
        return out


def runs(groups, group_id: str) -> list[dict[str, Any]]:
    """Every run with its current chain head — recomputed from the chain."""
    with groups._lock:
        group = groups._get_group(group_id)
        found = _scan_runs(group)
        out = []
        for run_id, (_, run) in sorted(found.items()):
            state = chain_state(groups, group_id, run_id)
            out.append({"runId": run_id, "title": run["title"],
                        "spec": run["spec"], "by": run["author"],
                        "seq": run["seq"], "head": state["head"],
                        "headRound": state["headRound"],
                        "ok": state["ok"], "reasons": state["reasons"],
                        "refused": len(state["refused"])})
        return out



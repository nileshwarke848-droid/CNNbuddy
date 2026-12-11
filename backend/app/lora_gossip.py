"""Rung 3 of the compute-sharing ladder — large-group fine-tuning by
gossiping small signed adapter artifacts (LoRA) instead of models.

Large groups cannot sync weights: constant per-step model sync is the
WAN wall (GROUPS_AT_SCALE §7 has the arithmetic). Instead:

  * every member posts small signed **adapter artifacts** — parent hash
    (genesis or an artifact this group can see), rank, alpha, steps,
    weights SHA-256 — that travel the feed the group already syncs
    (tail-sync delivers each artifact to each member at most once);
  * every member's **latest un-merged artifact** forms one merge plan,
    computed identically on every store (banned members excluded,
    superseded artifacts never re-enter), sorted by artifactId;
  * a **low-frequency merge** pins the sorted input ids and the merged
    output SHA-256 — re-running the merge over the same artifacts must
    produce the same bytes.

Records are feed entries like everything else: append-only, signed,
verified @names on read. This records what happened; it is not payment.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import time
from typing import Any, Optional

ARTIFACT_TYPE = "lora_artifact_v1"
MERGE_TYPE = "lora_merge_v1"
GENESIS = "0" * 64
MAX_RANK = 128
MAX_STEPS = 1_000_000
MAX_MERGE_INPUTS = 64
MAX_ALPHA = 1_000_000.0
MAX_ROUNDS = 9999
METRIC_KEYS = ("loss", "accuracy")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _hex64(value: Any) -> bool:
    return isinstance(value, str) and bool(_HEX64.match(value))


def _valid_metrics(metrics: Any) -> bool:
    """loss and/or accuracy as finite numbers — an empty dict is fine
    (an adapter may legitimately declare no metrics)."""
    if not isinstance(metrics, dict):
        return False
    if set(metrics) - set(METRIC_KEYS):
        return False
    for value in metrics.values():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return False
        if not math.isfinite(float(value)):
            return False
    return True


def artifact_id_for(parent: str, rank: int, alpha: float, steps: int,
                    weights_hash: str, metrics: dict[str, Any]) -> str:
    return hashlib.sha256(_canonical({
        "type": ARTIFACT_TYPE, "parent": str(parent), "rank": int(rank),
        "alpha": float(alpha), "steps": int(steps),
        "weightsHash": str(weights_hash), "metrics": metrics})).hexdigest()


def _check_artifact_fields(parent: Any, rank: Any, alpha: Any, steps: Any,
                           weights_hash: Any, metrics: Any) -> None:
    if not _hex64(parent):
        raise ValueError("parent must be a 64-character SHA-256 — the "
                         "all-zero genesis for an adapter trained from the "
                         "base model, or an artifact this group can see.")
    if not isinstance(rank, int) or isinstance(rank, bool) \
            or not 1 <= rank <= MAX_RANK:
        raise ValueError(f"Rank must be a whole number between 1 and {MAX_RANK}.")
    if isinstance(alpha, bool) or not isinstance(alpha, (int, float)) \
            or not math.isfinite(float(alpha)) or not 0 < float(alpha) <= MAX_ALPHA:
        raise ValueError("Alpha must be a finite number greater than 0 "
                         f"(and at most {MAX_ALPHA:g}).")
    if not isinstance(steps, int) or isinstance(steps, bool) \
            or not 1 <= steps <= MAX_STEPS:
        raise ValueError(f"Steps must be a whole number between 1 and {MAX_STEPS:,}.")
    if not _hex64(weights_hash):
        raise ValueError("weightsHash must be a 64-character SHA-256 of "
                         "the submitted adapter weights.")
    if not _valid_metrics(metrics):
        raise ValueError("Metrics may only declare loss and/or accuracy "
                         "as finite numbers.")


def artifact_body(parent: str, rank: int, alpha: float, steps: int,
                  weights_hash: str, metrics: dict[str, Any],
                  issued_at: Optional[float] = None) -> str:
    """Build an adapter-artifact record — raises with a fix-it message on
    bad input so nothing inert ever reaches the feed."""
    _check_artifact_fields(parent, rank, alpha, steps, weights_hash, metrics)
    payload = {
        "type": ARTIFACT_TYPE,
        "parent": str(parent),
        "rank": int(rank),
        "alpha": float(alpha),
        "steps": int(steps),
        "weightsHash": str(weights_hash),
        "metrics": metrics,
        "artifactId": artifact_id_for(parent, rank, alpha, steps,
                                      weights_hash, metrics),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_artifact_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != ARTIFACT_TYPE:
        return None
    parent = value.get("parent")
    rank = value.get("rank")
    alpha = value.get("alpha")
    steps = value.get("steps")
    weights_hash = value.get("weightsHash")
    metrics = value.get("metrics")
    try:
        _check_artifact_fields(parent, rank, alpha, steps, weights_hash,
                               metrics)
    except ValueError:
        return None
    if value.get("artifactId") != artifact_id_for(parent, rank, alpha,
                                                  steps, weights_hash,
                                                  metrics):
        return None   # artifactId does not describe this content — tampered
    return {"parent": parent, "rank": rank, "alpha": alpha, "steps": steps,
            "weightsHash": weights_hash, "metrics": metrics,
            "artifactId": value["artifactId"],
            "issued_at": value.get("issued_at")}


def merge_id_for(round_index: int, inputs: list[str],
                 output_weights_hash: str) -> str:
    return hashlib.sha256(_canonical({
        "type": MERGE_TYPE, "inputs": list(inputs),
        "outputWeightsHash": str(output_weights_hash),
        "round": int(round_index)})).hexdigest()


def _check_merge_fields(round_index: Any, inputs: Any,
                        output_weights_hash: Any) -> None:
    if not isinstance(round_index, int) or isinstance(round_index, bool) \
            or not 0 <= round_index <= MAX_ROUNDS:
        raise ValueError(f"Round must be a whole number between 0 and {MAX_ROUNDS}.")
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= MAX_MERGE_INPUTS:
        raise ValueError(f"A merge carries between 1 and {MAX_MERGE_INPUTS} inputs.")
    if any(not _hex64(item) for item in inputs):
        raise ValueError("Every merge input must be a 64-character SHA-256 "
                         "artifact id.")
    if inputs != sorted(set(inputs)):
        raise ValueError("Merge inputs must be unique and sorted — every "
                         "store pins the same list.")
    if not _hex64(output_weights_hash):
        raise ValueError("outputWeightsHash must be a 64-character "
                         "SHA-256 of the merged adapter.")


def merge_body(round_index: int, inputs: list[str],
               output_weights_hash: str,
               issued_at: Optional[float] = None) -> str:
    """Build a merge record — raises with a fix-it message on bad input."""
    _check_merge_fields(round_index, inputs, output_weights_hash)
    payload = {
        "type": MERGE_TYPE,
        "round": int(round_index),
        "inputs": list(inputs),
        "outputWeightsHash": str(output_weights_hash),
        "mergeId": merge_id_for(round_index, inputs, output_weights_hash),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_merge_body(body: Any) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != MERGE_TYPE:
        return None
    round_index = value.get("round")
    inputs = value.get("inputs")
    output_hash = value.get("outputWeightsHash")
    if not isinstance(round_index, int) or isinstance(round_index, bool) \
            or not 0 <= round_index <= MAX_ROUNDS:
        return None
    if not isinstance(inputs, list) or not 1 <= len(inputs) <= MAX_MERGE_INPUTS:
        return None
    if any(not _hex64(item) for item in inputs):
        return None
    if inputs != sorted(set(inputs)):
        return None
    if not _hex64(output_hash):
        return None
    if value.get("mergeId") != merge_id_for(round_index, inputs, output_hash):
        return None   # mergeId does not describe this content — tampered
    return {"round": round_index, "inputs": list(inputs),
            "outputWeightsHash": output_hash,
            "mergeId": value["mergeId"], "issued_at": value.get("issued_at")}


# ---------------------------------------------------------------- reading

def _artifact_records(group) -> list[tuple[tuple, str, dict, int]]:
    """Every valid artifact in global (timestamp, author, seq) order."""
    records = []
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            artifact = parse_artifact_body(entry.body)
            if artifact is None:
                continue
            records.append(((entry.timestamp, author_pub, entry.seq),
                            author_pub, artifact, entry.seq))
    records.sort(key=lambda item: item[0])
    return records


def _merge_records(group) -> list[tuple[tuple, str, dict, int]]:
    records = []
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            merge = parse_merge_body(entry.body)
            if merge is None:
                continue
            records.append(((entry.timestamp, author_pub, entry.seq),
                            author_pub, merge, entry.seq))
    records.sort(key=lambda item: item[0])
    return records


def plan_merge(groups, group_id: str) -> list[dict[str, Any]]:
    """The pending merge plan: each member's LATEST un-merged artifact.

    Latest-per-author is computed over ALL non-banned artifacts in global
    order first, then authors whose latest is already consumed by an
    earlier merge are dropped — superseded artifacts never re-enter the
    plan. The result is sorted by artifactId, so every store computes the
    byte-identical list.
    """
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)
        latest: dict[str, dict] = {}
        for _order, author, artifact, _seq in _artifact_records(group):
            if author in banned:
                continue
            latest[author] = artifact
        consumed: set[str] = set()
        for _order, _author, merge, _seq in _merge_records(group):
            consumed.update(merge["inputs"])
        rows = []
        for author, artifact in latest.items():
            if artifact["artifactId"] in consumed:
                continue
            username = None
            try:
                username = registry.display(author)
            except Exception:
                username = None
            rows.append({"artifactId": artifact["artifactId"],
                         "parent": artifact["parent"],
                         "rank": artifact["rank"],
                         "weightsHash": artifact["weightsHash"],
                         "author": author,
                         "username": username or author[:12]})
        rows.sort(key=lambda row: row["artifactId"])
        return rows


def artifacts(groups, group_id: str) -> list[dict[str, Any]]:
    """Every adapter artifact in feed order, with verified @names."""
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)
        out = []
        for _author_pub, chain in group["feed"].chains.items():
            for entry in chain:
                if entry.body is None:
                    continue
                artifact = parse_artifact_body(entry.body)
                if artifact is None:
                    continue
                author = entry.author_id()
                username = None
                if author not in banned:
                    try:
                        username = registry.display(author)
                    except Exception:
                        username = None
                out.append({**artifact, "author": author,
                            "username": username or author[:12],
                            "seq": entry.seq})
        return out


def merges(groups, group_id: str) -> list[dict[str, Any]]:
    """Every merge record in feed order, with verified @names."""
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)
        out = []
        for _author_pub, chain in group["feed"].chains.items():
            for entry in chain:
                if entry.body is None:
                    continue
                merge = parse_merge_body(entry.body)
                if merge is None:
                    continue
                author = entry.author_id()
                username = None
                if author not in banned:
                    try:
                        username = registry.display(author)
                    except Exception:
                        username = None
                out.append({**merge, "author": author,
                            "username": username or author[:12],
                            "seq": entry.seq})
        return out


# ---------------------------------------------------------------- writing

def post_artifact(groups, group_id: str, *, parent: str, rank: int,
                  alpha: float, steps: int, weights_hash: str,
                  metrics: dict[str, Any]) -> dict[str, Any]:
    """Post a signed adapter artifact. The parent must already be in this
    group's feed (or the all-zero genesis) — lineage is refused by name
    otherwise, so nobody can graft an adapter onto a chain the group has
    never seen.
    """
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError("This computer was removed from the group and "
                             "cannot post adapter artifacts.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError("This computer was banned from the group and "
                             "cannot post adapter artifacts.")
        _check_artifact_fields(parent, rank, alpha, steps, weights_hash,
                               metrics)
        if parent != GENESIS:
            known = any(artifact["artifactId"] == parent
                        for _o, _a, artifact, _s in _artifact_records(group))
            if not known:
                raise ValueError("That parent adapter is not in this "
                                 "group's feed — train from the base model "
                                 "(genesis) or an adapter this group can see.")
        groups._ensure_own_claim(group)   # the name rides with the record
        groups._check_rate(group_id, groups.peer_id, "lora-artifact", 50)
        body = artifact_body(parent, rank, alpha, steps, weights_hash,
                             metrics)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             body)
        groups._save()
        parsed = parse_artifact_body(body)
        return {**parsed, "author": groups._public_key_hex()}


def post_merge(groups, group_id: str, round_index: int,
               output_weights_hash: str) -> dict[str, Any]:
    """Pin a merge over the current plan.

    The torch-side merge produces the output bytes (run the same inputs,
    get the same hash — that hash is what gets pinned here). This refuses
    empty plans, already-consumed inputs and duplicate rounds by name.
    """
    with groups._lock:
        group = groups._get_group(group_id)
        if groups.peer_id in group.get("revoked_peers", []):
            raise ValueError("This computer was removed from the group and "
                             "cannot post merges.")
        if groups._public_key_hex() in groups._ban_state(group):
            raise ValueError("This computer was banned from the group and "
                             "cannot post merges.")
        _check_merge_fields(round_index, ["a" * 64], output_weights_hash)
        existing_rounds = [merge["round"]
                           for _o, _a, merge, _s in _merge_records(group)]
        if round_index in existing_rounds:
            raise ValueError(
                f"Merge round {round_index} already exists — the next "
                f"round is {max(existing_rounds) + 1}.")
        plan = plan_merge(groups, group_id)
        if not plan:
            raise ValueError("Nothing to merge — every member's latest "
                             "adapter is already merged (or none have "
                             "posted one yet).")
        inputs = sorted(row["artifactId"] for row in plan)
        consumed = {item for _o, _a, merge, _s in _merge_records(group)
                    for item in merge["inputs"]}
        overlap = sorted(set(inputs) & consumed)
        if overlap:
            raise ValueError("Some of these adapters are already merged "
                             f"({overlap[0][:10]}…) — fetch the current "
                             "plan first.")
        groups._ensure_own_claim(group)   # the name rides with the record
        groups._check_rate(group_id, groups.peer_id, "lora-merge", 50)
        body = merge_body(round_index, inputs, output_weights_hash)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             body)
        groups._save()
        parsed = parse_merge_body(body)
        return {**parsed, "coverage": len(inputs),
                "author": groups._public_key_hex()}

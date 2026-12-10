"""Consented, hash-pinned group datasets — the fuel (Wave 3, item 1).

Three guarantees, none of them trusting the group owner:

1. **Consent is signed and scoped.** A contribution is the existing signed
   file receipt (its `fileId` is already the SHA-256 of the content) plus a
   `data_consent` record naming an allowlisted license and purpose — signed
   by the SAME key that shared the file. You cannot consent someone else's
   data; a consent record from any other key is ignored.
2. **The dataset is content-addressed.** `build_manifest` re-hashes every
   byte it holds against the signed receipts and emits a canonical entry
   list plus a **pin** (SHA-256 — the `data/native/ MANIFEST.sha256`
   discipline). Any member recomputes the same pin from the same feed and
   bytes; a flipped byte, an edited manifest or a forged consent all fail.
3. **Provenance is the feed itself.** Every entry cites the receipt and
   consent records (author, seq) it stands on — the append-only,
   hash-chained, Ed25519-signed group feed is the provenance ledger, and
   verification walks back to signatures, not to anyone's say-so.

Scope honesty (v1): consent is append-only — withdrawal is documented as
out of scope, not modelled quietly. Building requires a complete local copy
of every file (you verify what you actually hold).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from typing import Any, BinaryIO, Optional

from .lan_files import parse_manifest_body
from .p2p import node_id

CONSENT_TYPE = "data_consent"
DATASET_TYPE = "cnnbuddy_group_dataset.v1"
FLAG_TYPE = "data_flag"
RESOLVE_TYPE = "data_flag_resolve"
FLAG_ACTIONS = ("uphold", "dismiss")

# Allowlist, not free text: training on "whatever was in the box" is how
# lawsuits start. Extend deliberately, never by accepting arbitrary strings.
LICENSES = ("cc0-1.0", "cc-by-4.0", "cc-by-sa-4.0", "MIT", "Apache-2.0",
            "group-internal")
PURPOSES = ("training", "any-purpose")


def consent_body(file_id: str, license: str, purpose: str = "training",
                 issued_at: Optional[float] = None) -> str:
    payload = {
        "type": CONSENT_TYPE,
        "fileId": str(file_id),
        "license": str(license),
        "purpose": str(purpose),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_consent_body(body: Any) -> Optional[dict]:
    """The consent record when a feed body is one, else None.

    Strict: exact type, 64-hex fileId, license and purpose from the
    allowlists. Anything else is not consent — it is noise.
    """
    if not isinstance(body, str):
        return None
    text = body.strip()
    if not text.startswith("{"):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != CONSENT_TYPE:
        return None
    file_id = value.get("fileId")
    if not isinstance(file_id, str) or len(file_id) != 64:
        return None
    try:
        bytes.fromhex(file_id)
    except ValueError:
        return None
    if value.get("license") not in LICENSES or value.get("purpose") not in PURPOSES:
        return None
    return {"fileId": file_id, "license": value["license"],
            "purpose": value["purpose"], "issued_at": value.get("issued_at")}


def _scan_feed(group: dict) -> tuple[dict[str, dict], dict[str, dict[str, dict]]]:
    """Receipts and consents from the signed chain.

    Returns fileId -> receipt {author, seq, name, size, manifest} and
    fileId -> author -> latest consent {author, seq, record}. Picks are
    made in the global order (timestamp, author, seq) so every member
    scans the same result.
    """
    receipts: dict[str, tuple[tuple[float, str, int], dict]] = {}
    consents: dict[str, dict[str, tuple[tuple[float, str, int], dict]]] = {}
    for author_pub, chain in group["feed"].chains.items():
        for entry in chain:
            if entry.body is None:
                continue
            order = (entry.timestamp, entry.author_pub, entry.seq)
            manifest = parse_manifest_body(entry.body)
            if manifest is not None:
                current = receipts.get(manifest["fileId"])
                if current is None or order < current[0]:
                    receipts[manifest["fileId"]] = (
                        order, {**manifest, "author": author_pub,
                                "seq": entry.seq})
                continue
            record = parse_consent_body(entry.body)
            if record is None:
                continue
            per_author = consents.setdefault(record["fileId"], {})
            current = per_author.get(author_pub)
            if current is None or order > current[0]:
                per_author[author_pub] = (order, {**record,
                                                 "author": author_pub,
                                                 "seq": entry.seq})
    return ({file_id: item[1] for file_id, item in receipts.items()},
            {file_id: {author: item[1] for author, item in per_author.items()}
             for file_id, per_author in consents.items()})


def contribute(groups, files, group_id: str, original_name: str,
               source: BinaryIO, license: str,
               purpose: str = "training") -> dict[str, Any]:
    """Share a file and record THIS computer's consent for it.

    License and purpose are validated before a single byte is stored. The
    receipt and the consent are two feed entries moments apart; a crash in
    between leaves a file without consent, which `build_manifest` refuses —
    re-running contribute heals it (the receipt already exists).
    """
    if license not in LICENSES:
        raise ValueError("Choose a license from: " + ", ".join(LICENSES) + ".")
    if purpose not in PURPOSES:
        raise ValueError("Choose a purpose from: " + ", ".join(PURPOSES) + ".")
    with groups._lock:
        groups._check_rate(group_id, groups.peer_id, "contribute", 20)
        manifest = files.share_file(groups, group_id, original_name, source)
        group = groups._get_group(group_id)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             consent_body(manifest["fileId"], license, purpose))
        groups._save()
        return {**manifest, "license": license, "purpose": purpose,
                "consentedBy": groups.peer_id}


def build_manifest(groups, files, group_id: str) -> dict[str, Any]:
    """Content-addressed dataset manifest with a recomputable pin.

    Refuses (by name) any shared file lacking consent from the key that
    shared it, and refuses any file whose local bytes do not hash to the
    signed receipt — tampering and incomplete syncs are the same failure
    from the caller's point of view: "cannot verify".
    """
    with groups._lock:
        group = groups._get_group(group_id)
        receipts, consents = _scan_feed(group)
        if not receipts:
            raise ValueError("This group has shared no files yet, so there is nothing to build a dataset from.")
        entries: list[dict[str, Any]] = []
        unconsented: list[str] = []
        for file_id, receipt in receipts.items():
            consent = consents.get(file_id, {}).get(receipt["author"])
            if consent is None:
                unconsented.append(file_id)
                continue
            entries.append({
                "fileId": file_id,
                "name": receipt["name"],
                "size": receipt["size"],
                "license": consent["license"],
                "purpose": consent["purpose"],
                "by": node_id(receipt["author"]),
                "receipt": {"author": receipt["author"], "seq": receipt["seq"]},
                "consent": {"author": consent["author"], "seq": consent["seq"]},
            })
        if unconsented:
            raise ValueError(
                f"{len(unconsented)} shared file(s) have no consent from the "
                f"computer that shared them: "
                f"{', '.join(sorted(unconsented)[:3])}"
                f"{'…' if len(unconsented) > 3 else ''}. Ask the sharer to "
                "contribute them with a license, or leave them out.")
        entries.sort(key=lambda item: item["fileId"])

    # Hash every byte against its signed receipt — outside the store lock,
    # because this can take a while on large files.
    for entry in entries:
        try:
            digest = hashlib.sha256()
            total = 0
            for chunk in files.iter_file(groups, group_id, entry["fileId"]):
                digest.update(chunk)
                total += len(chunk)
        except Exception as exc:
            raise ValueError(
                f"The stored bytes for '{entry['name']}' could not be "
                "verified against its signed receipt (missing, corrupt or "
                "still syncing) — resync the file and build again. Nothing "
                "unverified enters the dataset.") from exc
        if digest.hexdigest() != entry["fileId"] or total != entry["size"]:
            raise ValueError(
                f"'{entry['name']}' does not hash to its signed receipt — "
                "the stored content was altered. Refusing to build.")

    canonical = json.dumps({"groupId": group_id, "entries": entries},
                           sort_keys=True, separators=(",", ":"),
                           ensure_ascii=False).encode("utf-8")
    pin = hashlib.sha256(canonical).hexdigest()
    return {
        "type": DATASET_TYPE,
        "groupId": group_id,
        "entries": entries,
        "files": len(entries),
        "bytes": sum(entry["size"] for entry in entries),
        "pin": pin,
        "builtAt": time.time(),
    }


def verify_manifest(groups, files, group_id: str,
                    manifest: Any) -> dict[str, Any]:
    """Recompute everything; say exactly what failed. Never raises for a
    bad manifest — a verification answer is the point of this function."""
    reasons: list[str] = []
    if not isinstance(manifest, dict) or manifest.get("type") != DATASET_TYPE:
        return {"ok": False, "reasons": ["That is not a CNNbuddy group dataset manifest."],
                "pin": None}
    if manifest.get("groupId") != group_id:
        reasons.append("The manifest belongs to a different group.")
    entries = manifest.get("entries")
    if not isinstance(entries, list) or not entries:
        reasons.append("The manifest has no entries.")
        entries = []
    expected = json.dumps({"groupId": group_id, "entries": entries},
                          sort_keys=True, separators=(",", ":"),
                          ensure_ascii=False).encode("utf-8")
    recomputed = hashlib.sha256(expected).hexdigest()
    if manifest.get("pin") != recomputed:
        reasons.append("The pin does not match the manifest's own entries — it was edited after building.")
    try:
        current = build_manifest(groups, files, group_id)
    except ValueError as exc:
        current = None
        reasons.append(str(exc))
    if current is not None and current["pin"] != manifest.get("pin"):
        reasons.append(
            f"The dataset changed since this manifest was built "
            f"(now {current['files']} files, pin {current['pin'][:12]}…).")
    return {"ok": not reasons, "reasons": reasons,
            "pin": manifest.get("pin"),
            "currentPin": current["pin"] if current else None,
            "files": manifest.get("files"), "bytes": manifest.get("bytes")}


def flag_body(file_id: str, reason: str = "",
              issued_at: Optional[float] = None) -> str:
    payload = {"type": FLAG_TYPE, "fileId": str(file_id),
               "reason": str(reason or "")[:200],
               "issued_at": time.time() if issued_at is None else float(issued_at)}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def resolve_body(file_id: str, action: str,
                 issued_at: Optional[float] = None) -> str:
    payload = {"type": RESOLVE_TYPE, "fileId": str(file_id),
               "action": str(action),
               "issued_at": time.time() if issued_at is None else float(issued_at)}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def _file_record(body: Any, kind: str) -> Optional[dict]:
    if not isinstance(body, str) or not body.strip().startswith("{"):
        return None
    try:
        value = json.loads(body)
    except ValueError:
        return None
    if not isinstance(value, dict) or value.get("type") != kind:
        return None
    file_id = value.get("fileId")
    if not isinstance(file_id, str) or len(file_id) != 64:
        return None
    try:
        bytes.fromhex(file_id)
    except ValueError:
        return None
    if kind == FLAG_TYPE:
        reason = value.get("reason", "")
        if not isinstance(reason, str):
            return None
        return {"fileId": file_id, "reason": reason[:200],
                "issued_at": value.get("issued_at")}
    action = value.get("action")
    if action not in FLAG_ACTIONS:
        return None
    return {"fileId": file_id, "action": action,
            "issued_at": value.get("issued_at")}


def parse_flag_body(body: Any) -> Optional[dict]:
    """A dispute flag when the body is one, else None (strict)."""
    return _file_record(body, FLAG_TYPE)


def parse_resolve_body(body: Any) -> Optional[dict]:
    """A moderator's resolve record when the body is one, else None."""
    return _file_record(body, RESOLVE_TYPE)


def raise_flag(groups, group_id: str, file_id: str,
               reason: str = "") -> dict[str, Any]:
    """Any member can dispute a shared contribution — signed, rate-limited."""
    with groups._lock:
        group = groups._get_group(group_id)
        receipts, _ = _scan_feed(group)
        if file_id not in receipts:
            raise ValueError("That file is not shared in this group.")
        groups._check_rate(group_id, groups.peer_id, "flag", 10)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             flag_body(file_id, reason))
        groups._save()
        return {"flagged": True, "fileId": file_id,
                "reason": str(reason or "")[:200]}


def resolve_flag(groups, group_id: str, file_id: str,
                 action: str) -> dict[str, Any]:
    """Moderators only: 'dismiss' clears flags raised before it, 'uphold'
    records that the concern stands. A flag raised AFTER a dismiss reopens
    the queue — the feed is append-only, so state is order, not memory."""
    if action not in FLAG_ACTIONS:
        raise ValueError("Choose: " + ", ".join(FLAG_ACTIONS) + ".")
    with groups._lock:
        group = groups._get_group(group_id)
        groups._require_moderator(group)
        group["feed"].append(groups._public_key_hex(), groups._private_key,
                             resolve_body(file_id, action))
        groups._save()
        return {"resolved": action, "fileId": file_id}


def flag_state(groups, group_id: str) -> dict[str, dict[str, Any]]:
    """Open dispute state per fileId — recomputed from the chain everywhere.

    A flag is open when no moderator 'dismiss' with a later global order
    exists. Non-moderator resolves are inert; 'uphold' never clears.
    """
    with groups._lock:
        group = groups._get_group(group_id)
        moderators = set(groups._moderator_keys(group))
        events: dict[str, list] = {}
        for author_pub, chain in group["feed"].chains.items():
            for entry in chain:
                if entry.body is None:
                    continue
                flag = parse_flag_body(entry.body)
                if flag is not None:
                    events.setdefault(flag["fileId"], []).append(
                        ((entry.timestamp, entry.author_pub, entry.seq),
                         "flag", author_pub, flag))
                    continue
                resolve = parse_resolve_body(entry.body)
                if resolve is not None:
                    events.setdefault(resolve["fileId"], []).append(
                        ((entry.timestamp, entry.author_pub, entry.seq),
                         "resolve", author_pub, resolve))
        state: dict[str, dict[str, Any]] = {}
        for file_id, items in events.items():
            items.sort(key=lambda item: item[0])
            # Pass 1: the latest moderator dismiss (order, not memory).
            dismissed_at = None
            for order, kind, author, record in items:
                if (kind == "resolve" and author in moderators
                        and record["action"] == "dismiss"
                        and (dismissed_at is None or order > dismissed_at)):
                    dismissed_at = order
            # Pass 2: a flag is open unless a LATER dismiss clears it —
            # flags raised after that dismiss reopen the queue.
            open_flags = [
                {"by": author, "reason": record["reason"],
                 "at": record["issued_at"], "seq": None}
                for order, kind, author, record in items
                if kind == "flag"
                and (dismissed_at is None or order > dismissed_at)]
            if open_flags:
                state[file_id] = {"open": len(open_flags),
                                  "flags": open_flags}
        return state


def flags(groups, group_id: str) -> list[dict[str, Any]]:
    """The review queue — moderators only, with reasons and who raised them."""
    with groups._lock:
        group = groups._get_group(group_id)
        groups._require_moderator(group)
        state = flag_state(groups, group_id)
    receipts, _ = _scan_feed(group)
    out = []
    for file_id, info in sorted(state.items()):
        out.append({"fileId": file_id,
                    "name": receipts.get(file_id, {}).get("name", "?"),
                    "open": info["open"], "flags": info["flags"]})
    return out


def contribution_scores(groups, group_id: str) -> list[dict[str, Any]]:
    """Transparent, recomputable counts — a score is arithmetic over the
    signed chain, not anyone's opinion. score = files + votes (documented,
    boring, hard to game without actually contributing)."""
    from .labeling import parse_task_body as _task
    from .p2p import node_id as _node_id
    with groups._lock:
        group = groups._get_group(group_id)
        banned = set(groups._ban_state(group))
        registry = groups._claim_registry(group, banned)
        stats: dict[str, dict[str, int]] = {}
        for author_pub, chain in group["feed"].chains.items():
            bucket = stats.setdefault(author_pub, {
                "files": 0, "consents": 0, "tasks": 0, "votes": 0, "flags": 0})
            for entry in chain:
                if entry.body is None:
                    continue
                if parse_manifest_body(entry.body) is not None:
                    bucket["files"] += 1
                elif parse_consent_body(entry.body) is not None:
                    bucket["consents"] += 1
                elif _task(entry.body) is not None:
                    bucket["tasks"] += 1
                elif parse_flag_body(entry.body) is not None:
                    bucket["flags"] += 1
        # votes are counted with labeling's own latest-per-author rule
        from .labeling import collect as _collect
        votes_by_peer: dict[str, int] = {}
        for task in _collect(groups, group_id):
            for voter in task["voters"]:
                votes_by_peer[voter["peerId"]] = votes_by_peer.get(voter["peerId"], 0) + 1
        out = []
        for author_pub, bucket in stats.items():
            peer = _node_id(author_pub)
            out.append({
                "peerId": peer,
                "username": registry.display(author_pub) or peer,
                **bucket,
                "votes": votes_by_peer.get(peer, 0),
                "score": bucket["files"] + votes_by_peer.get(peer, 0),
                "banned": author_pub in banned,
            })
        out.sort(key=lambda item: (-item["score"], item["peerId"]))
        return out


def materialize(groups, files, group_id: str,
                dest: Optional[str] = None) -> dict[str, Any]:
    """Write hash-verified copies of every consented file to this computer.

    The same gate as build_manifest (consent + bytes), then each file is
    re-hashed WHILE writing. CSVs also land in the app's csv root under a
    group-prefixed name so the existing health tooling can read them —
    that tooling only ever reads its own roots.
    """
    from .paths import data_path
    manifest = build_manifest(groups, files, group_id)
    base = str(dest) if dest else data_path("group_datasets", str(group_id))
    os.makedirs(base, exist_ok=True)
    csv_prefix = f"group-{str(group_id)[:12]}-"
    written = []
    for entry in manifest["entries"]:
        name = os.path.basename(entry["name"])
        target = os.path.join(base, name)
        digest = hashlib.sha256()
        with open(target, "wb") as handle:
            for chunk in files.iter_file(groups, group_id, entry["fileId"]):
                handle.write(chunk)
                digest.update(chunk)
        if digest.hexdigest() != entry["fileId"]:
            os.unlink(target)
            raise ValueError(
                f"'{entry['name']}' changed while writing — the copy does "
                "not match its signed receipt. Nothing unverified is kept.")
        record = {"name": name, "path": target, "fileId": entry["fileId"],
                  "size": entry["size"]}
        if name.lower().endswith(".csv"):
            from .datasets import CSV_ROOT
            os.makedirs(CSV_ROOT, exist_ok=True)
            csv_path = os.path.join(CSV_ROOT, csv_prefix + name)
            shutil.copyfile(target, csv_path)
            record["csvPath"] = csv_path
            record["csvDataset"] = "csv:" + csv_prefix + name
        written.append(record)
    return {"pin": manifest["pin"], "files": len(written),
            "bytes": manifest["bytes"], "dir": base, "written": written}


def group_dataset_health(groups, files, group_id: str) -> dict[str, Any]:
    """Plain-English health for a group dataset: pin, consent coverage,
    chunk completeness, open disputes, label coverage — plus a delegation
    into the existing health tooling for any CSVs already materialised."""
    with groups._lock:
        group = groups._get_group(group_id)
        receipts, consents = _scan_feed(group)
    consented = {file_id for file_id, receipt in receipts.items()
                 if receipt["author"] in consents.get(file_id, {})}
    missing_consent = sorted(set(receipts) - consented)
    listed = files.list_files(groups, group_id)
    incomplete = [item["name"] for item in listed if not item["complete"]]
    try:
        built = build_manifest(groups, files, group_id)
        pin = {"ok": True, "pin": built["pin"], "files": built["files"],
               "bytes": built["bytes"]}
        entries = built["entries"]
    except ValueError as exc:
        pin = {"ok": False, "reason": str(exc)}
        entries = []
    from .labeling import collect as _collect
    tasks = _collect(groups, group_id)
    open_flags = flag_state(groups, group_id)
    warnings, tips = [], []
    if missing_consent:
        warnings.append(f"{len(missing_consent)} shared file(s) lack consent "
                        "from their sharer and are excluded from the dataset.")
    if incomplete:
        warnings.append("Not fully synced locally: " + ", ".join(incomplete[:3])
                        + ("…" if len(incomplete) > 3 else "")
                        + ". Resync to verify those bytes.")
    if open_flags:
        warnings.append(f"{len(open_flags)} file(s) under member dispute — "
                        "moderators should review the flag queue.")
    if not tasks:
        tips.append("No labeling tasks yet: ask a question about a shared "
                    "file to start collecting signed votes.")
    elif not any(task["votes"] for task in tasks):
        tips.append("Tasks exist but nobody has voted yet.")
    reports = []
    try:
        from .datasets import dataset_health
        for entry in entries[:3]:
            if entry["name"].lower().endswith(".csv"):
                stem = f"group-{str(group_id)[:12]}-{entry['name']}"
                reports.append(dataset_health(f"csv:{stem}"))
    except Exception as exc:  # health tooling needs the full app installed
        reports.append({"dataset": "group-csv", "kind": "unavailable",
                        "ok": False,
                        "summary": f"The spreadsheet health tool could not "
                                   f"run here: {exc}",
                        "warnings": ["health tooling unavailable"], "tips": []})
    return {
        "ok": pin["ok"] and not incomplete,
        "pin": pin,
        "files": len(receipts),
        "consent": {"consented": len(consented),
                    "missing": missing_consent},
        "chunks": {"incomplete": incomplete},
        "flags": {"open": len(open_flags), "fileIds": sorted(open_flags)},
        "labels": {"tasks": len(tasks),
                   "voted": sum(1 for task in tasks if task["votes"] > 0)},
        "health": reports,
        "warnings": warnings,
        "tips": tips,
    }

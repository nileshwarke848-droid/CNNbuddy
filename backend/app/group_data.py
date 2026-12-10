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
import time
from typing import Any, BinaryIO, Optional

from .lan_files import parse_manifest_body
from .p2p import node_id

CONSENT_TYPE = "data_consent"
DATASET_TYPE = "cnnbuddy_group_dataset.v1"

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

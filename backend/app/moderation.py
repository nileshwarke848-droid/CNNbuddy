"""Per-group moderation records that ride the signed, hash-chained feed.

A ban is not a server command — it is an ordinary feed entry written by a
moderator key, so it syncs with messages, is covered by the chain's
signatures, and any member can re-verify who banned whom. Clients rebuild the
same ban state from the same entries in the same global order, which means
every member hides exactly the same messages without trusting anyone.

Rules encoded here (all enforced by `build_ban_state`):
  * only entries whose author is in the group's moderator keys count;
  * a claim may not ban its own author, and moderators cannot be banned
    through the feed (removing a moderator is the owner's remove-member flow);
  * subjects must be full 64-hex account keys;
  * the last action in global order wins, so unban-after-ban restores the
    member on every computer identically.
"""
from __future__ import annotations

import json
import time
from typing import Any, Iterable, Optional

BAN_TYPE = "mod_ban"
UNBAN_TYPE = "mod_unban"
REPORT_TYPE = "mod_report"


def ban_body(subject_pub: str, reason: str = "", issued_at: Optional[float] = None) -> str:
    payload = {
        "type": BAN_TYPE,
        "subject": str(subject_pub),
        "reason": str(reason or "")[:200],
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def unban_body(subject_pub: str, issued_at: Optional[float] = None) -> str:
    payload = {
        "type": UNBAN_TYPE,
        "subject": str(subject_pub),
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def report_body(subject_pub: str, reason: str = "", issued_at: Optional[float] = None) -> str:
    """Any member may report — the record is signed by the reporter's own
    chain key and carries no power of its own; it only becomes actionable
    when a moderator reads it via `reports()`."""
    payload = {
        "type": REPORT_TYPE,
        "subject": str(subject_pub),
        "reason": str(reason or "")[:500],
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def parse_moderation_body(body: Any) -> Optional[dict]:
    """Return the moderation record when a feed body is one, else None.

    Plain chat (or any other JSON) is never mistaken for a ban: the type must
    be exactly one of ours, with a well-formed subject.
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
    if not isinstance(value, dict) or value.get("type") not in (BAN_TYPE, UNBAN_TYPE, REPORT_TYPE):
        return None
    subject = value.get("subject")
    if not isinstance(subject, str) or len(subject) != 64:
        return None
    return value


def is_hex_key(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    try:
        bytes.fromhex(value)
    except ValueError:
        return False
    return True


def build_ban_state(
    records: Iterable[tuple[tuple[float, str, int], str, dict]],
    mod_keys: Iterable[str],
) -> dict[str, dict]:
    """Rebuild the active-ban map from (order_key, author_pub, record) tuples.

    `order_key` must be the global order every member sorts by —
    (timestamp, author_pub, seq) — so the result is identical everywhere.
    Returns subject_pub -> {"by", "reason", "at"} for currently banned keys.
    """
    moderators = {key for key in mod_keys if is_hex_key(key)}
    state: dict[str, dict] = {}
    ordered = sorted(records, key=lambda item: item[0])
    for _, author_pub, record in ordered:
        if author_pub not in moderators:
            continue  # not a moderator: the record is inert, not an error
        subject = record["subject"]
        if not is_hex_key(subject) or subject == author_pub or subject in moderators:
            continue  # malformed, self-directed, or aimed at a moderator
        if record["type"] == BAN_TYPE:
            state[subject] = {
                "by": author_pub,
                "reason": str(record.get("reason", ""))[:200],
                "at": record.get("issued_at"),
            }
        else:  # unban
            state.pop(subject, None)
    return state

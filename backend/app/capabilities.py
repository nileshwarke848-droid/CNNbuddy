"""Signed capability announcements — the matchmaking layer for Waves 3–4.

A member announces what they hold and what they seek as an ordinary signed
feed entry: no server, no directory, no trust beyond the chain everyone
already verifies. Rules encoded here:

  * exactly three boolean flags — `gpu`, `compute`, `label` — plus an
    optional free-text detail (≤200 chars, e.g. "RTX 3060, 8 GB");
  * anything else (strings-as-flags, unknown keys, wrong types) parses as
    NOT a capability record, so a malformed body is inert, never half-read;
  * the latest announcement per author wins — it is a status, not a log;
  * only the author's own chain can carry their announcement (the feed's
    signature guarantees this; parsers double-check the shape).
"""
from __future__ import annotations

import json
import time
from typing import Any, Optional

CAPABILITY_TYPE = "capability"
CAPABILITY_FLAGS = ("gpu", "compute", "label")
MAX_CAPABILITY_DETAIL = 200


def capability_body(gpu: bool = False, compute: bool = False,
                    label: bool = False, detail: str = "",
                    issued_at: Optional[float] = None) -> str:
    payload = {
        "type": CAPABILITY_TYPE,
        "caps": {"gpu": bool(gpu), "compute": bool(compute), "label": bool(label)},
        "detail": str(detail or "")[:MAX_CAPABILITY_DETAIL],
        "issued_at": time.time() if issued_at is None else float(issued_at),
    }
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)


def parse_capability_body(body: Any) -> Optional[dict]:
    """Return the capability record when a feed body is one, else None.

    Plain chat, claims and moderation records are never mistaken for an
    announcement: the type must be exactly ours and every flag must be a
    real boolean from the allowed set.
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
    if not isinstance(value, dict) or value.get("type") != CAPABILITY_TYPE:
        return None
    caps = value.get("caps")
    if not isinstance(caps, dict) or not caps:
        return None
    if any(key not in CAPABILITY_FLAGS for key in caps):
        return None
    if any(type(caps[key]) is not bool for key in caps):
        return None
    detail = value.get("detail", "")
    if not isinstance(detail, str):
        return None
    return {"caps": {key: bool(caps[key]) for key in CAPABILITY_FLAGS if key in caps},
            "detail": detail[:MAX_CAPABILITY_DETAIL],
            "issued_at": value.get("issued_at")}

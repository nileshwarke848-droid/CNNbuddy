"""Wave 2 item 3 — signed capability announcements (the matchmaking layer).

Announcements are ordinary feed entries: signed by the announcer's key,
latest-per-author, invisible as chat, and hidden for banned authors. A
malformed record parses as nothing at all — inert, never half-read.
"""
import pytest

from app.capabilities import (MAX_CAPABILITY_DETAIL, capability_body,
                              parse_capability_body)
from app.identity import Identity
from app.lan_groups import LanGroupStore, _entry_from


def _merge(destination, source, group_id):
    feed = source._get_group(group_id)["feed"]
    entries = [{**entry.payload(), "sig": entry.sig}
               for chain in feed.chains.values() for entry in chain]
    return destination._get_group(group_id)["feed"].apply(
        [_entry_from(value) for value in entries])


def _joined_pair(tmp_path):
    alice = Identity.create(str(tmp_path / "a.id"), "alice")
    bobby = Identity.create(str(tmp_path / "b.id"), "bobby")
    a = LanGroupStore(str(tmp_path / "a.json"), identity_loader=lambda: alice)
    b = LanGroupStore(str(tmp_path / "b.json"), identity_loader=lambda: bobby)
    group = a.create_group("Team")
    b.join_group(group["inviteCode"])
    return a, b, group["id"]


# ---------------------------------------------------------------- parsing

def test_capability_body_roundtrip():
    body = capability_body(gpu=True, label=True, detail="RTX 3060, 8 GB")
    record = parse_capability_body(body)
    assert record["caps"] == {"gpu": True, "compute": False, "label": True}
    assert record["detail"] == "RTX 3060, 8 GB"
    assert isinstance(record["issued_at"], float)


def test_malformed_announcements_parse_as_nothing():
    assert parse_capability_body("I have a GPU") is None
    assert parse_capability_body(None) is None
    assert parse_capability_body('{"type": "capability"}') is None       # no caps
    assert parse_capability_body(
        '{"type": "capability", "caps": {"gpu": "yes"}}') is None        # string flag
    assert parse_capability_body(
        '{"type": "capability", "caps": {"gpu": true, "mining": true}}') is None  # unknown key
    assert parse_capability_body(
        '{"type": "capability", "caps": {}}') is None                    # empty
    assert parse_capability_body(
        '{"type": "capability", "caps": {"gpu": true}, "detail": 7}') is None
    assert parse_capability_body('{"type": "mod_ban"}') is None          # other record


def test_detail_is_truncated_not_rejected():
    record = parse_capability_body(capability_body(gpu=True, detail="x" * 500))
    assert len(record["detail"]) == MAX_CAPABILITY_DETAIL


# ------------------------------------------------------------- store API

def test_announce_lists_and_never_renders_as_chat(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    result = a.announce_capabilities(gid, gpu=True, label=True,
                                     detail="laptop GPU")
    assert result["announced"] is True

    a.post_message(gid, "hello")
    # the announcement is not a chat message
    texts = [m["text"] for m in a.messages(gid)]
    assert texts == ["hello"], f"capability JSON leaked into chat: {texts}"

    listed = a.capabilities(gid)
    assert len(listed) == 1
    assert listed[0]["username"] == "alice", "display name, not a raw key"
    assert listed[0]["peerId"] == a.peer_id
    assert listed[0]["caps"] == {"gpu": True, "compute": False, "label": True}
    assert listed[0]["detail"] == "laptop GPU"


def test_latest_announcement_wins(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    a.announce_capabilities(gid, gpu=True)
    a.announce_capabilities(gid, label=True, detail="labeling crew")
    listed = a.capabilities(gid)
    assert len(listed) == 1, "a status replaces itself, it does not accumulate"
    assert listed[0]["caps"] == {"gpu": False, "compute": False, "label": True}
    assert listed[0]["detail"] == "labeling crew"


def test_announcements_sync_and_survive_as_signed_records(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    b.post_message(gid, "hello from bobby")   # posts the signed username claim
    b.announce_capabilities(gid, compute=True, detail="needs GPUs")
    _merge(a, b, gid)   # the announcement travels like any feed entry
    listed = a.capabilities(gid)
    assert len(listed) == 1
    assert listed[0]["username"] == "bobby"
    assert listed[0]["caps"]["compute"] is True


def test_banned_authors_announcements_disappear(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    b.post_message(gid, "here")             # gives B a chain to resolve
    _merge(a, b, gid)
    b.announce_capabilities(gid, gpu=True)
    _merge(a, b, gid)
    assert len(a.capabilities(gid)) == 1

    a.ban_member(gid, b.peer_id, "spam")
    _merge(b, a, gid)                       # the ban reaches B's view too
    assert a.capabilities(gid) == [], "a banned member must not be advertised"
    assert b.capabilities(gid) == [], "and every member agrees, including B"

    a.unban_member(gid, b.peer_id)
    _merge(b, a, gid)
    assert len(a.capabilities(gid)) == 1, "unban restores the announcement"


def test_malformed_record_in_the_feed_is_inert(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    # a body that CLAIMS to be an announcement but fails validation
    a._get_group(gid)["feed"].append(
        a._public_key_hex(), a._private_key,
        '{"type": "capability", "caps": {"gpu": "yes"}}')
    assert a.capabilities(gid) == [], "an invalid record must never be listed"
    # it IS genuinely in the feed, so members see it as plain text — hiding
    # unverified bodies silently would be its own kind of dishonesty
    assert any("capability" in m["text"] for m in a.messages(gid))

def test_announce_rate_is_limited(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    for _ in range(10):
        a.announce_capabilities(gid, gpu=True)
    with pytest.raises(ValueError, match="Wait a minute"):
        a.announce_capabilities(gid, compute=True)

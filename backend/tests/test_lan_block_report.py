"""Local block, signed reports, and username adoption (Wave 1 item 6)."""
import pytest

from app.identity import Identity
from app.lan_groups import LanGroupStore, _entry_from


def _identity_loader(path):
    return lambda: Identity.load(str(path))


def _merge(destination, source, group_id):
    """Share every entry source has with destination (the tests' stand-in
    for a real sync round-trip)."""
    feed = source._get_group(group_id)["feed"]
    entries = [{**entry.payload(), "sig": entry.sig}
               for chain in feed.chains.values() for entry in chain]
    return destination._get_group(group_id)["feed"].apply(
        [_entry_from(value) for value in entries])


def _joined_pair(tmp_path):
    alice = Identity.create(str(tmp_path / "ida.json"), "alice")
    bobby = Identity.create(str(tmp_path / "idb.json"), "bobby")
    a = LanGroupStore(str(tmp_path / "a.json"), identity_loader=lambda: alice)
    b = LanGroupStore(str(tmp_path / "b.json"), identity_loader=lambda: bobby)
    group = a.create_group("Team")
    b.join_group(group["inviteCode"])
    return a, b, group["id"]


# ------------------------------------------------------- adopt_identity

def test_adopt_identity_becomes_the_account_key(tmp_path):
    ident_path = tmp_path / "who.json"
    Identity.create(str(ident_path), "alice")
    store = LanGroupStore(tmp_path / "s", identity_loader=_identity_loader(ident_path))
    # created BEFORE the store opened, so it was already adopted at init:
    assert store.peer_id  # sanity
    result = store.adopt_identity()
    assert result == {"adopted": True, "username": "alice",
                      "peerId": store.peer_id}
    from cryptography.hazmat.primitives import serialization
    mine = store._private_key.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
        serialization.NoEncryption())
    theirs = Identity.load(str(ident_path)).private_key.private_bytes(
        serialization.Encoding.Raw, serialization.PrivateFormat.Raw,
        serialization.NoEncryption())
    assert mine == theirs, "the store must sign with the identity's key"


def test_adopt_identity_refused_once_groups_exist(tmp_path):
    ident_path = tmp_path / "who.json"
    store = LanGroupStore(tmp_path / "s")           # opens with no identity
    store.create_group("Early")                     # signed with the store key
    Identity.create(str(ident_path), "late")
    store._identity_loader = _identity_loader(ident_path)
    with pytest.raises(ValueError, match="before creating or joining groups"):
        store.adopt_identity()
    # the group still works under the original key
    assert store.list_groups()


def test_adopt_identity_without_an_identity_says_what_to_do(tmp_path):
    store = LanGroupStore(tmp_path / "s")
    with pytest.raises(ValueError, match="Choose a username first"):
        store.adopt_identity()


# ---------------------------------------------------------------- block

def test_block_hides_locally_and_never_touches_the_feed(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    a.post_message(gid, "hello from A")
    b.post_message(gid, "hello from B")
    _merge(b, a, gid)                      # B receives A's message
    assert len(b.messages(gid)) == 2

    result = b.block_member(gid, a.peer_id)
    assert result["count"] == 1
    shown = b.messages(gid)
    assert [m["text"] for m in shown] == ["hello from B"], "A's words must vanish for B"
    # the entry itself is untouched — this is a view filter, not a deletion
    chains = b._groups[gid]["feed"].chains
    assert sum(len(chain) for chain in chains.values()) >= 2
    # A is unaffected: blocks are per-computer (A never heard of B's block)
    _merge(a, b, gid)
    assert len(a.messages(gid)) == 2
    # and unblocking brings the words back
    b.unblock_member(gid, a.peer_id)
    assert len(b.messages(gid)) == 2


def test_block_survives_a_restart_and_refuses_self(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    a.post_message(gid, "ping")
    _merge(b, a, gid)
    b.block_member(gid, a.peer_id)
    with pytest.raises(ValueError, match="yourself"):
        b.block_member(gid, b.peer_id)
    with pytest.raises(ValueError, match="yourself"):
        b.block_member(gid, b._public_key_hex())

    reopened = LanGroupStore(str(tmp_path / "b.json"),
                             identity_loader=_identity_loader(tmp_path / "idb.json"))
    assert reopened.list_blocked(gid) == [a.peer_id]
    assert reopened.messages(gid) == [], "the block must still apply after reopen"
    reopened.unblock_member(gid, a.peer_id)
    assert reopened.list_blocked(gid) == []
    with pytest.raises(ValueError, match="not blocked"):
        reopened.unblock_member(gid, a.peer_id)


def test_block_caps_and_block_of_unknown_author_is_allowed(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    # blocking an author nobody has heard of yet is fine — their words would
    # be hidden if they ever arrive
    b.block_member(gid, "f" * 64)
    assert b.list_blocked(gid) == ["f" * 64]
    for index in range(99):
        b.block_member(gid, f"{index:064x}")
    with pytest.raises(ValueError, match="up to 100"):
        b.block_member(gid, "e" * 64)


# --------------------------------------------------------------- report

def test_report_is_signed_visible_to_moderators_only_and_not_chat(tmp_path):
    a, b, gid = _joined_pair(tmp_path)   # a = owner = moderator
    a.post_message(gid, "group owner here")
    b.post_message(gid, "something suspicious")
    _merge(b, a, gid)                    # B knows A's chain (can name A)
    _merge(a, b, gid)                    # A knows B (and later gets the report)
    result = b.report_member(gid, a.peer_id, "testing the report path")
    assert result["reported"] is True and result["subject"] == a._public_key_hex()
    _merge(a, b, gid)                    # the report reaches the moderator

    # the moderator (owner) sees it, in order, with the reporter identified
    reports = a.reports(gid)
    assert len(reports) == 1
    assert reports[0]["reason"] == "testing the report path"
    assert reports[0]["by"] == b.peer_id
    assert reports[0]["subject"] == a._public_key_hex()

    # a plain member cannot read the report inbox
    with pytest.raises(ValueError, match="moderator"):
        b.reports(gid)

    # reports never render as chat messages
    assert all("mod_report" not in m["text"] for m in b.messages(gid))
    assert all("mod_report" not in m["text"] for m in a.messages(gid))

    # more reports land in the same inbox, in arrival order
    assert b.report_member(gid, a.peer_id, "second one")["reported"] is True
    _merge(a, b, gid)
    assert len(a.reports(gid)) == 2


def test_report_guards(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    _merge(b, a, gid)
    with pytest.raises(ValueError, match="yourself"):
        b.report_member(gid, b.peer_id)
    with pytest.raises(ValueError, match="known group member"):
        b.report_member(gid, "9" * 64)
    with pytest.raises(ValueError, match="known group member"):
        b.report_member(gid, "not-a-peer-id")


def test_reports_are_ordered_and_ignore_other_record_types(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    a.post_message(gid, "plain chat")
    b.post_message(gid, "hello from guest")           # gives B a chain to resolve
    _merge(a, b, gid)
    a.ban_member(gid, b.peer_id, "test ban")          # a moderation record
    a.unban_member(gid, b.peer_id)
    _merge(b, a, gid)
    b.report_member(gid, a.peer_id, "first")
    b.report_member(gid, a.peer_id, "second")
    _merge(a, b, gid)
    reports = a.reports(gid)
    assert [r["reason"] for r in reports] == ["first", "second"], \
        "bans/unbans must not leak into the report inbox"

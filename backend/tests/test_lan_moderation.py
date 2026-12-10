"""Wave 1 item 3 — moderation keys and blocklists as signed feed records.

Bans live inside the hash chain like everything else: they sync with messages,
any member can re-verify them, and forged records are inert rather than
dangerous. Every computer rebuilds the same ban state from the same entries in
the same order, so everyone hides exactly the same messages.
"""
import pytest

from app.identity import Identity
from app.lan_groups import LanGroupStore, _entry_from, node_id
from app.moderation import ban_body, build_ban_state, parse_moderation_body, unban_body


def _entries(store, group_id):
    feed = store._get_group(group_id)["feed"]
    return [{**entry.payload(), "sig": entry.sig}
            for chain in feed.chains.values() for entry in chain]


def _merge(destination, source, group_id):
    return destination._get_group(group_id)["feed"].apply(
        [_entry_from(value) for value in _entries(source, group_id)])


def _pair(tmp_path, owner_name="alice", guest_name="bob"):
    owner_id = Identity.create(str(tmp_path / "owner.identity.json"), owner_name)
    guest_id = Identity.create(str(tmp_path / "guest.identity.json"), guest_name)
    owner = LanGroupStore(str(tmp_path / "owner.json"), identity_loader=lambda: owner_id)
    guest = LanGroupStore(str(tmp_path / "guest.json"), identity_loader=lambda: guest_id)
    group = owner.create_group("Team")
    guest.join_group(group["inviteCode"])
    return owner, guest, owner_id, guest_id, group["id"]


# ---------------------------------------------------------------- pure ban state

def test_ban_state_follows_global_order_and_last_action_wins():
    owner = "a" * 64
    member = "b" * 64
    records = [
        ((2.0, owner, 1), owner, {"type": "mod_ban", "subject": member,
                                  "reason": "spam", "issued_at": 2.0}),
        ((1.0, owner, 0), owner, {"type": "mod_unban", "subject": member,
                                  "issued_at": 1.0}),  # older: applied first
    ]
    state = build_ban_state(records, [owner])
    assert set(state) == {member}
    assert state[member]["reason"] == "spam"

    # unban AFTER ban clears it on every member
    records.append(((3.0, owner, 2), owner,
                    {"type": "mod_unban", "subject": member, "issued_at": 3.0}))
    assert build_ban_state(records, [owner]) == {}


def test_only_moderators_ban_and_moderators_are_protected():
    owner, guest, victim = "a" * 64, "b" * 64, "c" * 64
    forged = [((1.0, guest, 0), guest,
               {"type": "mod_ban", "subject": victim, "reason": "", "issued_at": 1.0})]
    assert build_ban_state(forged, [owner]) == {}          # guest is no moderator

    self_ban = [((1.0, owner, 0), owner,
                 {"type": "mod_ban", "subject": owner, "reason": "", "issued_at": 1.0})]
    assert build_ban_state(self_ban, [owner]) == {}        # cannot ban yourself

    mod_ban = [((1.0, owner, 0), owner,
                {"type": "mod_ban", "subject": guest, "reason": "", "issued_at": 1.0})]
    assert build_ban_state(mod_ban, [owner, guest]) == {}  # moderators protected

    junk = [((1.0, owner, 0), owner,
             {"type": "mod_ban", "subject": "not-a-key", "reason": "", "issued_at": 1.0})]
    assert build_ban_state(junk, [owner]) == {}            # malformed subject


def test_parse_ignores_plain_chat_and_broken_json():
    assert parse_moderation_body("hello everyone") is None
    assert parse_moderation_body('{"type": "username_claim"}') is None
    assert parse_moderation_body('{"type": "mod_ban"}') is None  # no subject
    assert parse_moderation_body(None) is None
    record = parse_moderation_body(ban_body("d" * 64, "spam"))
    assert record["type"] == "mod_ban" and record["subject"] == "d" * 64
    assert parse_moderation_body(unban_body("d" * 64))["type"] == "mod_unban"


# ---------------------------------------------------------------- store behaviour

def test_owner_ban_hides_messages_everywhere_and_unban_restores_them(tmp_path):
    owner, guest, _owner_id, _guest_id, gid = _pair(tmp_path)
    owner.post_message(gid, "from owner")
    guest.post_message(gid, "from guest")
    _merge(owner, guest, gid)
    assert {m["text"] for m in owner.messages(gid)} == {"from owner", "from guest"}

    outcome = owner.ban_member(gid, guest.peer_id, reason="spam")
    assert outcome["banned"] is True
    assert [m["text"] for m in owner.messages(gid)] == ["from owner"]
    bans = owner.list_bans(gid)
    assert bans[0]["peerId"] == guest.peer_id and bans[0]["reason"] == "spam"

    # the ban syncs as an entry; the guest's own view hides them too
    _merge(guest, owner, gid)
    assert [m["text"] for m in guest.messages(gid)] == ["from owner"]
    with pytest.raises(ValueError, match="banned"):
        guest.post_message(gid, "sneaking back in")

    owner.unban_member(gid, guest.peer_id)
    _merge(guest, owner, gid)
    assert {m["text"] for m in owner.messages(gid)} == {"from owner", "from guest"}


def test_forged_ban_in_a_regular_member_chain_is_inert(tmp_path):
    owner, guest, _owner_id, guest_id, gid = _pair(tmp_path)
    owner.post_message(gid, "from owner")
    guest.post_message(gid, "from guest")
    # guest writes a ban-shaped body into their OWN chain
    guest._get_group(gid)["feed"].append(
        guest._public_key_hex(), guest._private_key,
        ban_body(owner._public_key_hex(), "nice try"))
    _merge(owner, guest, gid)

    assert owner.list_bans(gid) == []
    assert {m["text"] for m in owner.messages(gid)} == {"from owner", "from guest"}
    assert owner._public_key_hex() not in owner._ban_state(owner._get_group(gid))


def test_a_ban_releases_a_squatted_username(tmp_path):
    """First-seen normally favours whoever claimed first — until a moderator
    bans them, at which point the name is free for everyone again."""
    owner, guest, _owner_id, _guest_id, gid = _pair(tmp_path, owner_name="alice",
                                                    guest_name="alice")
    guest.post_message(gid, "squatting")     # guest is first: keeps plain alice
    owner.post_message(gid, "hello")
    _merge(owner, guest, gid)
    names = {m["text"]: m["username"] for m in owner.messages(gid)}
    assert names["squatting"] == "alice"
    assert names["hello"].startswith("alice#")

    owner.ban_member(gid, guest.peer_id)
    _merge(guest, owner, gid)
    names = {m["text"]: m["username"] for m in owner.messages(gid)}
    assert names == {"hello": "alice"}       # squatter hidden, name released


def test_moderation_guards_and_older_groups(tmp_path):
    owner, guest, _owner_id, _guest_id, gid = _pair(tmp_path)
    with pytest.raises(ValueError, match="cannot ban yourself"):
        owner.ban_member(gid, owner.peer_id)
    with pytest.raises(ValueError, match="moderator"):
        guest.ban_member(gid, owner.peer_id)

    # a group file written before mod_keys existed still moderates via owner_pub
    guest.post_message(gid, "hello")  # makes the guest a known member
    _merge(owner, guest, gid)          # ... in the owner's view too
    group = owner._get_group(gid)
    del group["mod_keys"]
    owner.ban_member(gid, guest.peer_id)
    assert [b["peerId"] for b in owner.list_bans(gid)] == [guest.peer_id]

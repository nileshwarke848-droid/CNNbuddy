"""Wave 1 item 2 — usernames ride the existing signed feed and show up in messages.

The group store stays transport-agnostic: claims are ordinary feed entries, so
they sync, verify and tamper-evaluate exactly like messages do. Nothing here
trusts a name that is not signed by the key that carries it.
"""
import pytest

from app.identity import Identity, claim_body, make_claim
from app.lan_groups import LanGroupStore, _entry_from


def _entries(store, group_id):
    feed = store._get_group(group_id)["feed"]
    return [
        {**entry.payload(), "sig": entry.sig}
        for chain in feed.chains.values()
        for entry in chain
    ]


def _merge(destination, source, group_id):
    """Apply the source store's feed entries into the destination (the same
    FeedStore.apply path the encrypted exchange uses, without the HTTP)."""
    return destination._get_group(group_id)["feed"].apply(
        [_entry_from(value) for value in _entries(source, group_id)]
    )


def _store(tmp_path, label, username):
    identity = Identity.create(str(tmp_path / f"{label}.identity.json"), username)
    store = LanGroupStore(str(tmp_path / f"{label}.json"), identity_loader=lambda: identity)
    return store, identity


def test_first_post_attaches_a_signed_claim_and_chat_stays_clean(tmp_path):
    owner, identity = _store(tmp_path, "owner", "alice")
    group = owner.create_group("Team")
    owner.post_message(group["id"], "hello team")

    chain = owner._get_group(group["id"])["feed"].chains[identity.pub_hex]
    assert len(chain) == 2, "claim entry + message entry"

    messages = owner.messages(group["id"])
    assert len(messages) == 1, "the claim itself is never shown as chat"
    assert messages[0]["text"] == "hello team"
    assert messages[0]["username"] == "alice"
    assert messages[0]["author"] == owner.peer_id
    assert messages[0]["mine"] is True


def test_two_members_with_the_same_name_get_the_same_renames_everywhere(tmp_path):
    owner, owner_identity = _store(tmp_path, "owner", "alice")
    guest, guest_identity = _store(tmp_path, "guest", "alice")
    group = owner.create_group("Team")
    guest.join_group(group["inviteCode"])
    gid = group["id"]

    owner.post_message(gid, "from owner")
    guest.post_message(gid, "from guest")
    assert _merge(owner, guest, gid)["applied"] > 0
    assert _merge(guest, owner, gid)["applied"] > 0

    renamed = f"alice#{guest_identity.pub_hex[:4]}"
    for store in (owner, guest):
        names = {m["text"]: m["username"] for m in store.messages(gid)}
        assert names == {"from owner": "alice", "from guest": renamed}


def test_a_claim_replayed_into_another_chain_is_ignored(tmp_path):
    """A genuine claim only counts inside its own key's chain — otherwise a
    backdated replay could steal first-seen order."""
    owner, owner_identity = _store(tmp_path, "owner", "alice")
    guest, guest_identity = _store(tmp_path, "guest", "bob")
    group = owner.create_group("Team")
    guest.join_group(group["inviteCode"])
    gid = group["id"]

    owner.post_message(gid, "from owner")
    guest.post_message(gid, "from guest")

    # attacker replays the owner's genuine claim into their own chain
    replayed = owner_identity.make_claim(issued_at=1.0)  # backdated
    guest._get_group(gid)["feed"].append(
        guest_identity.pub_hex, guest_identity.private_key, claim_body(replayed),
    )
    _merge(owner, guest, gid)

    names = {m["text"]: m["username"] for m in owner.messages(gid)}
    # the replay does not bind the guest to the owner's name, and does not
    # change the owner's own binding either
    assert names["from owner"] == "alice"
    assert names["from guest"] == "bob"


def test_a_forged_claim_body_falls_back_to_the_plain_author_id(tmp_path):
    owner, owner_identity = _store(tmp_path, "owner", "alice")
    guest, guest_identity = _store(tmp_path, "guest", "bob")
    group = owner.create_group("Team")
    guest.join_group(group["inviteCode"])
    gid = group["id"]

    guest.post_message(gid, "from guest")
    # guest signs an entry claiming the victim's key — signature cannot match
    forged = make_claim("alice", guest_identity.private_key, issued_at=100.0)
    forged["pub"] = owner_identity.pub_hex
    guest._get_group(gid)["feed"].append(
        guest_identity.pub_hex, guest_identity.private_key, claim_body(forged),
    )
    _merge(owner, guest, gid)

    names = {m["text"]: m["username"] for m in owner.messages(gid)}
    # the forged claim is rejected; the guest's own genuine claim still shows,
    # and it can never rebind or displace the owner's name
    assert names["from guest"] == "bob"
    assert "from owner" not in names


def test_stores_without_an_identity_behave_exactly_as_before(tmp_path):
    owner = LanGroupStore(str(tmp_path / "plain.json"))  # default loader: no identity file
    group = owner.create_group("Team")
    owner.post_message(group["id"], "hello")

    chain = owner._get_group(group["id"])["feed"].chains[owner._public_key_hex()]
    assert len(chain) == 1, "no identity means no claim entry"
    messages = owner.messages(group["id"])
    assert messages[0]["username"] == messages[0]["author"]
    assert messages[0]["text"] == "hello"

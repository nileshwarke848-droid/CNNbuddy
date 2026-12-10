"""Wave 1 item 4 — the tiny optional relay: ciphertext-only store-and-forward.

Two things must hold or the whole idea is a lie:
  1. the relay (server memory, responses, logs) never contains a readable
     word of any message — everything on it is AES-GCM under a key it lacks;
  2. members still get their messages, with the feed's signature and
     hash-chain verification running exactly as it does peer-to-peer.
"""
import json

import pytest

from app.identity import Identity
from app.lan_groups import LanGroupStore
from app.relay import (
    RelayClient,
    _RelayState,
    decrypt_blob,
    encrypt_blob,
    mailbox_id,
    make_server,
    relay_auth,
    serve_in_thread,
)


@pytest.fixture()
def relay():
    server, url = serve_in_thread()
    yield server, url
    server.shutdown()
    server.server_close()


# ---------------------------------------------------------------- crypto unit

def test_blob_roundtrip_and_wrong_key_refusal():
    key_a = "aa" * 32
    key_b = "bb" * 32
    blob = encrypt_blob(key_a, {"entries": [{"body": "secret plan"}]})
    assert decrypt_blob(key_a, blob) == {"entries": [{"body": "secret plan"}]}
    with pytest.raises(ValueError, match="could not be decrypted"):
        decrypt_blob(key_b, blob)

    tampered = {**blob, "ciphertext": ("0" if blob["ciphertext"][0] != "0" else "1")
                + blob["ciphertext"][1:]}
    with pytest.raises(ValueError, match="could not be decrypted"):
        decrypt_blob(key_a, tampered)
    with pytest.raises(ValueError, match="relay blob"):
        decrypt_blob(key_a, {"nonce": "short", "ciphertext": "00"})
    with pytest.raises(ValueError, match="relay blob"):
        decrypt_blob(key_a, "not-a-dict")


def test_mailbox_and_auth_derive_only_from_the_group_key():
    key = "cc" * 32
    assert mailbox_id(key) == mailbox_id(key)
    assert mailbox_id(key) != mailbox_id("dd" * 32)
    assert relay_auth(key) != relay_auth("dd" * 32)
    assert len(mailbox_id(key)) == 64 and len(relay_auth(key)) == 64


# ---------------------------------------------------------------- server protocol

def test_push_pull_roundtrip_and_auth_gates(relay):
    _server, url = relay
    key = "11" * 32
    box, auth = mailbox_id(key), relay_auth(key)
    client = RelayClient(url)
    blob = encrypt_blob(key, {"entries": ["one"]})

    assert client.push(box, auth, [blob]) == {"stored": 1}
    got = client.pull(box, auth)
    assert len(got) == 1 and got[0]["blob"] == blob

    wrong = "22" * 32
    with pytest.raises(ValueError, match="relay token"):
        client.pull(box, wrong)
    with pytest.raises(ValueError, match="relay token"):
        client.push(box, wrong, [blob])
    # a pull on a mailbox nobody has pushed to must NOT register the caller's
    # token — learning a mailbox id must not let anyone claim it
    unseen = mailbox_id("ff" * 32)
    with pytest.raises(ValueError, match="relay token"):
        client.pull(unseen, wrong)


def test_malformed_pushes_are_refused(relay):
    _server, url = relay
    key = "33" * 32
    box, auth = mailbox_id(key), relay_auth(key)
    client = RelayClient(url)

    with pytest.raises(ValueError, match="1–100 blobs"):
        client.push(box, auth, [])
    with pytest.raises(ValueError, match="nonce|ciphertext|hex"):
        client.push(box, auth, [{"nonce": "zz", "ciphertext": "00"}])
    with pytest.raises(ValueError, match="not a valid http"):
        RelayClient("ftp://relay.example")


def test_mailbox_keeps_only_the_newest_blobs():
    key = "44" * 32
    state = _RelayState(max_blobs_per_mailbox=5)
    server = make_server("127.0.0.1", 0, state=state)
    import threading
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        client = RelayClient(url)
        box, auth = mailbox_id(key), relay_auth(key)
        blobs = [encrypt_blob(key, {"n": i}) for i in range(10)]
        client.push(box, auth, blobs[:5])
        client.push(box, auth, blobs[5:])
        assert len(client.pull(box, auth)) == 5
    finally:
        server.shutdown()
        server.server_close()


# ---------------------------------------------------------------- group sync

def _pair(tmp_path):
    owner_id = Identity.create(str(tmp_path / "owner.identity.json"), "alice")
    guest_id = Identity.create(str(tmp_path / "guest.identity.json"), "bob")
    owner = LanGroupStore(str(tmp_path / "owner.json"), identity_loader=lambda: owner_id)
    guest = LanGroupStore(str(tmp_path / "guest.json"), identity_loader=lambda: guest_id)
    group = owner.create_group("Team")
    guest.join_group(group["inviteCode"])
    return owner, guest, group["id"]


def test_two_computers_sync_through_the_relay_and_the_relay_reads_nothing(tmp_path, relay):
    server, url = relay
    owner, guest, gid = _pair(tmp_path)
    owner.post_message(gid, "relay secret from owner")
    guest.post_message(gid, "relay secret from guest")

    assert owner.relay_push(gid, url) == {"pushed": 2, "blobs": 1}
    pulled = guest.relay_pull(gid, url)
    assert pulled["applied"] >= 1 and pulled["undecryptable"] == 0
    assert {m["text"] for m in guest.messages(gid)} == {
        "relay secret from owner", "relay secret from guest"}

    # the other direction: guest's chain reaches the owner
    guest.relay_push(gid, url)
    pulled = owner.relay_pull(gid, url)
    assert pulled["applied"] >= 1
    assert {m["text"] for m in owner.messages(gid)} == {
        "relay secret from owner", "relay secret from guest"}

    # nothing readable anywhere in the relay's memory
    dumped = json.dumps(server.relay_state.mailboxes, ensure_ascii=False)
    assert "relay secret" not in dumped
    assert '"body"' not in dumped
    assert dumped.count("ciphertext") >= 1


def test_foreign_and_tampered_blobs_are_counted_and_dropped(tmp_path, relay):
    _server, url = relay
    owner, guest, gid = _pair(tmp_path)
    owner.post_message(gid, "keep me")

    # a blob encrypted under a different group key lands in our mailbox
    client = RelayClient(url)
    key = owner._get_group(gid)["key"]
    box, auth = mailbox_id(key), relay_auth(key)
    foreign = encrypt_blob("ee" * 32, {"entries": [{"body": "intruder"}]})
    good = encrypt_blob(key, {"entries": []})
    client.push(box, auth, [foreign, good])

    result = owner.relay_pull(gid, url)
    assert result["undecryptable"] == 1
    assert result["applied"] == 0  # the empty-but-valid blob applies nothing
    # and the real message is untouched
    assert [m["text"] for m in owner.messages(gid)] == ["keep me"]


def test_pull_is_idempotent_like_everywhere_else(tmp_path, relay):
    _server, url = relay
    owner, guest, gid = _pair(tmp_path)
    owner.post_message(gid, "only once")
    owner.relay_push(gid, url)
    first = guest.relay_pull(gid, url)
    second = guest.relay_pull(gid, url)
    assert first["applied"] >= 1
    assert second["applied"] == 0 and second["skipped"] >= first["applied"]
    assert len(guest.messages(gid)) == 1

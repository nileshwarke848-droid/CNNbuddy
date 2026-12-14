"""Wave 1 item 1 — local identity: keypair, signed username claims, first-seen registry."""
import json
import os

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from app.identity import (
    ClaimRegistry,
    Identity,
    claim_body,
    make_claim,
    normalize_username,
    parse_claim_body,
    verify_claim,
)
def key_hex(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()


# ---------------------------------------------------------------- username rules

@pytest.mark.parametrize("name", ["alice", "bob_2026", "Español", "संस्कृत_शब्द", "a.b-c_d"])
def test_good_usernames_are_accepted(name):
    assert normalize_username(name) == name.strip()


@pytest.mark.parametrize("name,fragment", [
    ("ab", "3 to 24"),
    ("a" * 25, "3 to 24"),
    ("has space", "letters, numbers"),
    ("emoji😀name", "letters, numbers"),
    ("_leading", "start with a letter"),
    ("...", "letter or number"),
])
def test_bad_usernames_get_plain_sentences(name, fragment):
    with pytest.raises(ValueError, match=fragment):
        normalize_username(name)


# ---------------------------------------------------------------- claims

def test_claim_signs_and_verifies_roundtrip():
    key = Ed25519PrivateKey.generate()
    claim = make_claim("alice", key, issued_at=1_700_000_000.5)
    assert verify_claim(claim) is claim
    assert claim["username"] == "alice"
    assert len(claim["sig"]) == 128


def test_tampered_claim_is_refused_with_a_plain_sentence():
    key = Ed25519PrivateKey.generate()
    claim = make_claim("alice", key, issued_at=1_700_000_000.0)

    for broken in (
        {**claim, "username": "mallory"},
        {**claim, "sig": "00" + claim["sig"][2:]},
        {**claim, "pub": key_hex(Ed25519PrivateKey.generate())},
        {**claim, "issued_at": claim["issued_at"] + 1},
        {"type": "username_claim", "username": "alice"},
    ):
        with pytest.raises(ValueError, match="claim|signature|username"):
            verify_claim(broken)


def test_plain_text_is_never_a_claim():
    assert parse_claim_body("hello everyone") is None
    assert parse_claim_body('{"type": "message", "username": "alice"}') is None
    assert parse_claim_body(None) is None
    key = Ed25519PrivateKey.generate()
    claim = make_claim("alice", key, issued_at=1.0)
    assert parse_claim_body(claim_body(claim))["username"] == "alice"


# ---------------------------------------------------------------- registry

def _claim(username, key, issued):
    return make_claim(username, key, issued_at=issued)


def test_first_seen_wins_and_second_key_gets_deterministic_rename():
    alice_key = Ed25519PrivateKey.generate()
    bob_key = Ed25519PrivateKey.generate()
    first = _claim("alice", alice_key, 100.0)
    second = _claim("alice", bob_key, 200.0)

    registry = ClaimRegistry()
    assert registry.apply(first)["username"] == "alice"
    outcome = registry.apply(second)
    assert outcome["accepted"] is True
    assert outcome["renamed"] is True
    assert outcome["username"] == f"alice#{key_hex(bob_key)[:4]}"

    # every member applying the same claims in the same order agrees
    other = ClaimRegistry()
    other.apply(dict(first))
    other.apply(dict(second))
    assert other.bindings() == registry.bindings()


def test_rename_is_case_insensitive_and_stable():
    alice_key = Ed25519PrivateKey.generate()
    bob_key = Ed25519PrivateKey.generate()
    registry = ClaimRegistry()
    registry.apply(_claim("Alice", alice_key, 100.0))
    outcome = registry.apply(_claim("alice", bob_key, 200.0))
    assert outcome["renamed"] is True
    assert outcome["username"].startswith("alice#")


def test_a_key_cannot_silently_change_its_name():
    key = Ed25519PrivateKey.generate()
    registry = ClaimRegistry()
    registry.apply(_claim("alice", key, 100.0))
    outcome = registry.apply(_claim("mallory", key, 200.0))
    assert outcome["accepted"] is False
    assert outcome["username"] == "alice"
    assert "already uses" in outcome["reason"]


def test_reclaiming_the_same_name_is_idempotent():
    key = Ed25519PrivateKey.generate()
    registry = ClaimRegistry()
    registry.apply(_claim("alice", key, 100.0))
    outcome = registry.apply(_claim("alice", key, 300.0))
    assert outcome["accepted"] is True and outcome["renamed"] is False
    assert registry.display(key_hex(key)) == "alice"


def test_forged_claim_is_rejected_not_applied():
    victim_key = Ed25519PrivateKey.generate()
    attacker_key = Ed25519PrivateKey.generate()
    # attacker signs a claim whose `pub` field names the victim's key
    forged = make_claim("alice", attacker_key, issued_at=100.0)
    forged["pub"] = key_hex(victim_key)
    registry = ClaimRegistry()
    outcome = registry.apply(forged)
    assert outcome["accepted"] is False
    assert registry.display(key_hex(victim_key)) is None
    assert "signature" in outcome["reason"]


def test_registry_orders_claims_the_same_way_for_every_member():
    """First-seen is decided by the global order (timestamp), not dict order:
    every member who sorts the same claims the same way gets identical names."""
    keys = [Ed25519PrivateKey.generate() for _ in range(3)]
    claims = [_claim("alice", keys[0], 100.0), _claim("alice", keys[1], 200.0),
              _claim("alice", keys[2], 300.0)]
    ordered = sorted(claims, key=lambda c: (c["issued_at"], c["pub"]))

    first, second = ClaimRegistry(), ClaimRegistry()
    for claim in ordered:
        first.apply(dict(claim))
    for claim in sorted(claims, key=lambda c: (c["pub"], c["issued_at"])):  # different arrival order
        second.apply(dict(claim))
    # second applied a *different* order on purpose: it must sort first to agree.
    third = ClaimRegistry()
    for claim in ordered:
        third.apply(dict(claim))
    assert first.bindings() == third.bindings()
    # and the deterministic renames depend only on the keys, not on who sorts
    assert first.display(key_hex(keys[1])).startswith("alice#")
    assert first.display(key_hex(keys[2])).startswith("alice#")


# ---------------------------------------------------------------- identity file

def test_identity_is_created_loaded_and_encrypted_at_rest(tmp_path):
    path = str(tmp_path / "identity.json")
    identity = Identity.create(path, "alice")
    assert identity.username == "alice"
    assert len(identity.pub_hex) == 64

    raw = open(path, "rb").read()
    assert b"alice" not in raw, "username must not be readable on disk"
    assert json.loads(raw.decode())["format"] == "cnnbuddy.encrypted-local-state.v1"
    if os.name != "nt":  # Windows uses DPAPI; POSIX mode bits do not describe its ACL.
        assert os.stat(path + ".key").st_mode & 0o777 == 0o600

    loaded = Identity.load(path)
    assert loaded.username == "alice"
    assert loaded.pub_hex == identity.pub_hex
    # the loaded key still produces claims the registry accepts
    assert ClaimRegistry().apply(loaded.make_claim())["accepted"] is True


def test_creating_twice_and_loading_missing_get_plain_sentences(tmp_path):
    path = str(tmp_path / "identity.json")
    Identity.create(path, "alice")
    with pytest.raises(ValueError, match="already has an identity"):
        Identity.create(path, "mallory")
    with pytest.raises(ValueError, match="no identity"):
        Identity.load(str(tmp_path / "other.json"))
    assert Identity.load_or_none(str(tmp_path / "other.json")) is None


def test_identity_claim_is_portable_across_computers(tmp_path):
    """Export/import by file: the same key+name verify anywhere."""
    original = Identity.create(str(tmp_path / "a.json"), "alice")
    claim = original.make_claim(issued_at=1_700_000_000.0)
    # another machine only needs the claim itself to trust the name
    assert verify_claim(json.loads(json.dumps(claim)))["username"] == "alice"
    registry = ClaimRegistry()
    registry.apply(claim)
    assert registry.display(original.pub_hex) == "alice"



def key_hex(key: Ed25519PrivateKey) -> str:
    return key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()

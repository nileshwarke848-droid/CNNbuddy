"""Wave 3 item 1 — consent receipts and the hash-pinned group dataset.

The pin is arithmetic anyone can redo: signed receipts bind fileId to bytes,
consents bind a license to the sharing key, and the manifest cites the feed
entries it stands on. Nothing here trusts the group owner — including the
owner's own tests.
"""
import io

import pytest

from app.group_data import (LICENSES, build_manifest, contribute,
                            consent_body, parse_consent_body, verify_manifest)
from app.identity import Identity
from app.lan_groups import LanGroupStore
from app.lan_files import FILE_STORE


def _joined_pair(tmp_path):
    alice = Identity.create(str(tmp_path / "a.id"), "alice")
    bobby = Identity.create(str(tmp_path / "b.id"), "bobby")
    a = LanGroupStore(str(tmp_path / "a.json"), identity_loader=lambda: alice)
    b = LanGroupStore(str(tmp_path / "b.json"), identity_loader=lambda: bobby)
    group = a.create_group("Team")
    b.join_group(group["inviteCode"])
    return a, b, group["id"]


def _bytes(content: bytes) -> io.BytesIO:
    return io.BytesIO(content)


# ---------------------------------------------------------------- records

def test_consent_record_roundtrip_and_strictness():
    body = consent_body("a" * 64, "cc-by-4.0", "training")
    record = parse_consent_body(body)
    assert record["license"] == "cc-by-4.0" and record["purpose"] == "training"
    assert parse_consent_body("please train on my data") is None
    assert parse_consent_body('{"type": "data_consent"}') is None
    assert parse_consent_body(
        consent_body("a" * 64, "public-domain-everything")) is None, \
        "licenses are an allowlist, not free text"
    assert parse_consent_body(
        '{"type": "data_consent", "fileId": "short", "license": "MIT", "purpose": "training"}') is None
    assert parse_consent_body(
        '{"type": "mod_ban", "subject": "' + "a" * 64 + '"}') is None


def test_contribute_records_consent_and_keeps_it_out_of_chat(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    result = contribute(a, FILE_STORE, gid, "cats.csv",
                        _bytes(b"a,b\n1,2\n"), "cc-by-4.0")
    assert result["license"] == "cc-by-4.0"
    assert len(result["fileId"]) == 64
    assert result["consentedBy"] == a.peer_id

    texts = [m["text"] for m in a.messages(gid)]
    # the file share shows as its usual attachment line; the consent record
    # itself must never appear as chat
    assert texts == ["Shared file: cats.csv (8 bytes)"], texts
    assert not any("data_consent" in text for text in texts)


def test_unknown_license_refuses_before_storing_anything(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    with pytest.raises(ValueError, match="Choose a license"):
        contribute(a, FILE_STORE, gid, "x.csv", _bytes(b"1,2\n"),
                   "do-whatever-you-want")
    assert FILE_STORE.list_files(a, gid) == [], "nothing may be stored unconsented"


# ------------------------------------------------------------- building

def test_build_manifest_is_deterministic_and_pin_bound(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    contribute(a, FILE_STORE, gid, "one.csv", _bytes(b"a,b\n1,2\n"), "MIT")
    contribute(a, FILE_STORE, gid, "two.csv", _bytes(b"x,y\n3,4\n"), "cc0-1.0")

    first = build_manifest(a, FILE_STORE, gid)
    second = build_manifest(a, FILE_STORE, gid)
    assert first["pin"] == second["pin"], "same feed + bytes => same pin"
    assert first["files"] == 2 and first["bytes"] == 16
    assert [e["name"] for e in first["entries"]] == ["one.csv", "two.csv"]
    for entry in first["entries"]:
        assert entry["license"] in LICENSES
        assert entry["receipt"]["author"] and entry["consent"]["author"]
        assert entry["by"] == a.peer_id

    ok = verify_manifest(a, FILE_STORE, gid, first)
    assert ok["ok"] is True and ok["reasons"] == []


def test_build_refuses_files_without_consent_from_the_sharer(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    # a raw share with no consent record at all
    FILE_STORE.share_file(a, gid, "sneaky.csv", _bytes(b"1,2\n"))
    with pytest.raises(ValueError, match="no consent"):
        build_manifest(a, FILE_STORE, gid)


def test_another_members_consent_cannot_cover_your_file(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    content = b"shared,bytes\n"
    # A shares raw (receipt only, NO consent) ...
    FILE_STORE.share_file(a, gid, "data.csv", _bytes(content))
    # ... then B contributes IDENTICAL bytes: same fileId, no new receipt
    # (A's is first-seen), but B's consent record lands — it must not count.
    contribute(b, FILE_STORE, gid, "data.csv", _bytes(content), "cc0-1.0")
    with pytest.raises(ValueError, match="no consent"):
        build_manifest(a, FILE_STORE, gid)


def test_tampered_or_missing_bytes_never_enter_the_dataset(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    contribute(a, FILE_STORE, gid, "weights.csv", _bytes(b"1,2\n3,4\n"), "MIT")
    manifest = build_manifest(a, FILE_STORE, gid)   # sanity: builds clean

    file_id = manifest["entries"][0]["fileId"]
    chunk_dir = FILE_STORE._file_dir(gid, file_id)
    import os
    names = os.listdir(chunk_dir)
    assert names, "expected stored chunks"
    # corrupt every stored chunk: the GCM/auth check must fail the rebuild
    for name in names:
        path = os.path.join(chunk_dir, name)
        with open(path, "r+b") as handle:
            handle.write(b"\x00" * 8)
    with pytest.raises(ValueError, match="could not be verified"):
        build_manifest(a, FILE_STORE, gid)


def test_verify_manifest_names_edits_and_staleness(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    contribute(a, FILE_STORE, gid, "one.csv", _bytes(b"a,b\n"), "MIT")
    manifest = build_manifest(a, FILE_STORE, gid)

    # 1) an edited manifest no longer matches its own pin
    edited = dict(manifest)
    edited["entries"] = [dict(manifest["entries"][0], license="cc0-1.0")]
    result = verify_manifest(a, FILE_STORE, gid, edited)
    assert result["ok"] is False
    assert any("pin does not match" in r for r in result["reasons"])

    # 2) a fresh contribution makes the old manifest stale, not silently ok
    contribute(a, FILE_STORE, gid, "two.csv", _bytes(b"x,y\n"), "MIT")
    stale = verify_manifest(a, FILE_STORE, gid, manifest)
    assert stale["ok"] is False
    assert any("changed since" in r for r in stale["reasons"])

    # 3) wrong group id is refused
    foreign = verify_manifest(a, FILE_STORE, gid, {**manifest, "groupId": "not-the-group"})
    assert foreign["ok"] is False

    # 4) non-manifest junk is refused without raising
    junk = verify_manifest(a, FILE_STORE, gid, {"hello": "world"})
    assert junk["ok"] is False and junk["pin"] is None

    # 5) the CURRENT manifest still verifies
    fresh = build_manifest(a, FILE_STORE, gid)
    assert verify_manifest(a, FILE_STORE, gid, fresh)["ok"] is True


def test_consent_from_an_unrelated_key_in_the_feed_is_inert(tmp_path):
    a, b, gid = _joined_pair(tmp_path)
    # a well-formed consent for a file that does not exist — ignored
    a._get_group(gid)["feed"].append(
        a._public_key_hex(), a._private_key,
        consent_body("f" * 64, "MIT", "training"))
    with pytest.raises(ValueError, match="nothing to build"):
        build_manifest(a, FILE_STORE, gid)

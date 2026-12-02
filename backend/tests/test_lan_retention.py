import json
import time

from app.lan_files import LanFileStore
from app.lan_groups import LanGroupStore
from app.local_storage_crypto import load_json


def test_temporary_history_redacts_expired_content_and_attachment_after_reopen(tmp_path, monkeypatch):
    path = str(tmp_path / "lan_groups.json")
    groups = LanGroupStore(path)
    files = LanFileStore(str(tmp_path / "lan_group_files"))
    monkeypatch.setattr("app.lan_files.FILE_STORE", files)
    group = groups.create_group("Temporary")
    real_time = time.time
    old_time = real_time() - 90_000
    monkeypatch.setattr("app.lan_groups.time.time", lambda: old_time)
    groups.post_message(group["id"], "old disappearing secret")
    receipt = files.share_file(groups, group["id"], "old.txt", __import__("io").BytesIO(b"old attachment bytes"))
    monkeypatch.setattr("app.lan_groups.time.time", real_time)

    groups.set_retention(group["id"], 86_400)
    assert groups.messages(group["id"]) == []
    assert not files.list_files(groups, group["id"])
    stored = load_json(path, groups._storage_key, purpose="lan-groups")
    entries = stored["groups"][group["id"]]["entries"]
    assert all(item.get("body") is None for item in entries)
    assert b"old disappearing secret" not in open(path, "rb").read()
    assert not (tmp_path / "lan_group_files" / group["id"] / receipt["fileId"]).exists()

    reopened = LanGroupStore(path)
    assert reopened.messages(group["id"]) == []
    assert reopened._get_group(group["id"])["retention_seconds"] == 86_400


def test_redacted_checkpoints_preserve_hash_chain_and_accept_new_messages(tmp_path, monkeypatch):
    from app.lan_groups import _entry_dict, _entry_from

    sender = LanGroupStore(str(tmp_path / "sender.json"))
    receiver = LanGroupStore(str(tmp_path / "receiver.json"))
    group = sender.create_group("Checkpoint")
    receiver.join_group(group["inviteCode"])
    real_time = time.time
    old_time = real_time() - 90_000
    monkeypatch.setattr("app.lan_groups.time.time", lambda: old_time)
    sender.post_message(group["id"], "this body will expire")
    monkeypatch.setattr("app.lan_groups.time.time", real_time)
    sender.set_retention(group["id"], 86_400)
    assert sender.messages(group["id"]) == []

    sender.post_message(group["id"], "new message after checkpoint")
    entries = [_entry_from(_entry_dict(entry)) for chain in sender._get_group(group["id"])["feed"].chains.values() for entry in chain]
    applied = receiver._get_group(group["id"])["feed"].apply(entries)
    assert applied["applied"] == 2
    assert all(receiver._get_group(group["id"])["feed"].verify_all().values())
    assert [message["text"] for message in receiver.messages(group["id"])] == ["new message after checkpoint"]


def test_permanent_messages_remain_visible_after_reload(tmp_path):
    path = str(tmp_path / "groups.json")
    group = LanGroupStore(path)
    created = group.create_group("Permanent")
    group.post_message(created["id"], "keep this one")
    loaded = LanGroupStore(path)
    assert loaded.messages(created["id"])[0]["text"] == "keep this one"
    assert loaded._get_group(created["id"])["retention_seconds"] == 0

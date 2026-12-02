import json
import os

import pytest

from app.lan_groups import LanGroupStore
from app.local_storage_crypto import load_json


def test_group_state_is_authenticated_encrypted_and_migrates_legacy_plaintext(tmp_path):
    path = str(tmp_path / "lan_groups.json")
    store = LanGroupStore(path)
    group = store.create_group("Private test")
    store.post_message(group["id"], "secret chat text must not be readable in the file")

    raw = open(path, "rb").read()
    assert b"secret chat text" not in raw
    assert b"Private test" not in raw
    assert json.loads(raw.decode())["format"] == "cnnbuddy.encrypted-local-state.v1"
    if os.name != "nt":
        assert os.stat(path + ".key").st_mode & 0o777 == 0o600

    legacy = load_json(path, store._storage_key, purpose="lan-groups")
    with open(path, "w", encoding="utf-8") as output:
        json.dump(legacy, output)
    upgraded = LanGroupStore(path)
    assert upgraded.messages(group["id"])[0]["text"] == "secret chat text must not be readable in the file"
    assert json.loads(open(path, "rb").read().decode())["format"] == "cnnbuddy.encrypted-local-state.v1"


def test_encrypted_state_tampering_or_missing_key_fails_safely(tmp_path):
    path = str(tmp_path / "lan_groups.json")
    store = LanGroupStore(path)
    store.create_group("Do not overwrite")
    with open(path, "r+", encoding="utf-8") as state:
        envelope = json.load(state)
        envelope["data"] = "00" + envelope["data"][2:]
        state.seek(0); json.dump(envelope, state); state.truncate()
    with pytest.raises(ValueError, match="could not decrypt"):
        LanGroupStore(path)

    path2 = str(tmp_path / "missing-key.json")
    store2 = LanGroupStore(path2)
    store2.create_group("Preserve me")
    os.remove(path2 + ".key")
    with pytest.raises(ValueError, match="key is missing"):
        LanGroupStore(path2)
    assert os.path.exists(path2)

import json
import os

import pytest

from app.local_vault import LocalVault, VaultError


PROJECT = {
    "projectName": "Secret project title",
    "layers": [{"id": "layer-1", "type": "conv2d", "params": {"filters": 8}}],
    "settings": {"dataset": "mnist", "epochs": 5},
}
PASSWORD = "correct horse battery staple"


def test_vault_encrypts_projects_and_round_trips_after_reopen(tmp_path):
    path = tmp_path / ".private" / "vault.json"
    vault = LocalVault(str(path))
    session = vault.setup("Local user", PASSWORD)
    token = session["sessionToken"]
    vault.save_project(token, "project_1", PROJECT)

    raw = path.read_text()
    assert "Secret project title" not in raw
    assert "Local user" not in raw
    assert PASSWORD not in raw
    envelope = json.loads(raw)
    assert envelope["version"] == 1
    if os.name != "nt":  # Windows permissions are ACLs, not POSIX mode bits.
        assert path.stat().st_mode & 0o077 == 0

    vault.lock(token)
    assert vault.status()["initialized"] is True
    assert vault.status()["unlocked"] is False
    assert vault.status()["vaultFile"] == str(path)
    reopened = LocalVault(str(path))
    with pytest.raises(VaultError, match="Unlock"):
        reopened.list_projects(None)
    new_session = reopened.unlock(PASSWORD)
    assert new_session["username"] == "Local user"
    assert reopened.get_project(new_session["sessionToken"], "project_1")["project"] == PROJECT
    assert reopened.list_projects(new_session["sessionToken"])[0]["projectName"] == "Secret project title"


def test_wrong_password_and_tampering_fail_closed(tmp_path):
    path = tmp_path / "vault.json"
    vault = LocalVault(str(path))
    vault.setup("owner", PASSWORD)
    with pytest.raises(VaultError) as wrong:
        LocalVault(str(path)).unlock("wrong password that is long enough")
    assert wrong.value.status == 401
    data = json.loads(path.read_text())
    data["ciphertext"] = data["ciphertext"][:-4] + "AAAA"
    path.write_text(json.dumps(data))
    with pytest.raises(VaultError) as corrupt:
        LocalVault(str(path)).unlock(PASSWORD)
    assert corrupt.value.status == 401


def test_invalid_password_and_project_are_rejected(tmp_path):
    vault = LocalVault(str(tmp_path / "vault.json"))
    with pytest.raises(VaultError, match="12 characters"):
        vault.setup("owner", "short")
    token = vault.setup("owner", PASSWORD)["sessionToken"]
    with pytest.raises(VaultError, match="Project name"):
        vault.save_project(token, "id", {**PROJECT, "projectName": ""})
    with pytest.raises(VaultError, match="Project ID"):
        vault.save_project(token, "../bad", PROJECT)


def test_unlock_attempts_are_throttled(tmp_path):
    now = [1.0]
    vault = LocalVault(str(tmp_path / "vault.json"), clock=lambda: now[0])
    vault.setup("owner", PASSWORD)
    for _ in range(5):
        with pytest.raises(VaultError) as wrong:
            vault.unlock("a wrong password that is long")
        assert wrong.value.status == 401
    with pytest.raises(VaultError) as blocked:
        vault.unlock(PASSWORD)
    assert blocked.value.status == 429
    now[0] += 61
    assert vault.unlock(PASSWORD)["username"] == "owner"


def test_session_expires_and_deletion_persists(tmp_path):
    now = [10.0]
    vault = LocalVault(str(tmp_path / "vault.json"), clock=lambda: now[0])
    token = vault.setup("owner", PASSWORD)["sessionToken"]
    vault.save_project(token, "id", PROJECT)
    vault.delete_project(token, "id")
    assert vault.list_projects(token) == []
    now[0] += 16 * 60
    with pytest.raises(VaultError, match="Unlock"):
        vault.list_projects(token)
    assert LocalVault(str(tmp_path / "vault.json")).unlock(PASSWORD)["username"] == "owner"

import base64
import json
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from app.lan_groups import LanGroupStore, _decode_invite, _decrypt_payload, _encrypt_payload, _entry_from, is_local_browser_request


def _encrypted_request(store, group_id, payload, nonce="a-safe-test-nonce-1234", timestamp=None):
    timestamp = timestamp or str(int(time.time()))
    group = store._get_group(group_id)
    envelope = _encrypt_payload(group_id, group["key"], timestamp, nonce, "request", payload)
    return timestamp, nonce, envelope


def _entries(store, group_id):
    feed = store._get_group(group_id)["feed"]
    return [
        {**entry.payload(), "sig": entry.sig}
        for chain in feed.chains.values()
        for entry in chain
    ]


def test_invite_join_messages_and_persistence(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    guest_path = str(tmp_path / "guest.json")
    created = owner.create_group("Family")
    guest = LanGroupStore(guest_path)
    joined = guest.join_group(created["inviteCode"])

    owner.post_message(created["id"], "Hello from the first computer")
    assert owner.messages(created["id"])[0]["mine"] is True
    assert guest.messages(joined["id"]) == []

    loaded_again = LanGroupStore(guest_path)
    assert loaded_again.list_groups()[0]["name"] == "Family"
    assert loaded_again.peer_id == guest.peer_id


def test_opt_in_auto_sync_is_persisted_and_only_runs_due_trusted_peers(tmp_path, monkeypatch):
    from app.lan_files import FILE_STORE

    path = str(tmp_path / "auto-sync.json")
    store = LanGroupStore(path)
    created = store.create_group("Auto sync")
    peer = "http://192.168.1.42:8000"
    with pytest.raises(ValueError, match="at least one trusted peer"):
        store.configure_auto_sync(created["id"], True, [], 300)

    configured = store.configure_auto_sync(created["id"], True, [peer], 300)
    assert configured["enabled"] is True
    assert configured["peerUrls"] == ["http://192.168.1.42:8000"]
    assert configured["intervalSeconds"] == 300

    calls = []
    monkeypatch.setattr(store, "sync_with_peer", lambda gid, url: calls.append(("messages", gid, url)) or {"received": 2})
    monkeypatch.setattr(FILE_STORE, "sync_with_peer", lambda groups, gid, url: calls.append(("files", gid, url)) or {"filesSent": 1, "filesReceived": 0})
    assert store.run_auto_sync_once(now=1000) == 1
    assert [call[0] for call in calls] == ["messages", "files"]
    assert store.run_auto_sync_once(now=1100) == 0
    assert store.run_auto_sync_once(now=1300) == 1

    restored = LanGroupStore(path)
    assert restored.list_groups()[0]["autoSync"]["enabled"] is True
    assert restored.list_groups()[0]["autoSync"]["peerUrls"] == [peer]
    restored.configure_auto_sync(created["id"], False, [], 300)
    assert restored.list_groups()[0]["autoSync"]["enabled"] is False


def test_turning_auto_sync_off_cancels_queued_file_exchange(tmp_path, monkeypatch):
    from app.lan_files import FILE_STORE

    store = LanGroupStore(str(tmp_path / "cancel-auto-sync.json"))
    created = store.create_group("Cancel sync")
    peer = "http://192.168.1.42:8000"
    store.configure_auto_sync(created["id"], True, [peer], 60)
    calls = []

    def sync_messages(group_id, peer_url):
        calls.append("messages")
        store.configure_auto_sync(group_id, False, [], 60)
        return {"received": 0}

    monkeypatch.setattr(store, "sync_with_peer", sync_messages)
    monkeypatch.setattr(FILE_STORE, "sync_with_peer", lambda *args: calls.append("files") or {})
    assert store.run_auto_sync_once(now=1000) == 0
    assert calls == ["messages"]


def test_auto_sync_reports_each_trusted_peer_separately(tmp_path, monkeypatch):
    from app.lan_files import FILE_STORE

    store = LanGroupStore(str(tmp_path / "multi-peer.json"))
    created = store.create_group("Two peers")
    reachable = "http://192.168.1.42:8000"
    offline = "http://192.168.1.43:8000"
    configured = store.configure_auto_sync(created["id"], True, [reachable, offline], 300)
    assert configured["maxPeers"] == 10
    assert [peer["url"] for peer in configured["peers"]] == [reachable, offline]

    def fake_message_sync(group_id, peer_url):
        if peer_url == offline:
            raise ValueError("Could not reach that peer for message sync.")
        return {"received": 3}

    monkeypatch.setattr(store, "sync_with_peer", fake_message_sync)
    monkeypatch.setattr(FILE_STORE, "sync_with_peer", lambda groups, gid, url: {"filesSent": 1, "filesReceived": 2})
    assert store.run_auto_sync_once(now=1000) == 1

    summary = store.list_groups()[0]["autoSync"]
    by_url = {peer["url"]: peer for peer in summary["peers"]}
    assert by_url[reachable]["newMessages"] == 3
    assert by_url[reachable]["filesSent"] == 1
    assert by_url[reachable]["filesReceived"] == 2
    assert by_url[reachable]["lastError"] == ""
    assert by_url[reachable]["lastSuccess"] == summary["lastSuccess"]
    assert "Could not reach" in by_url[offline]["lastError"]
    assert by_url[offline]["lastSuccess"] is None


def test_unsaving_a_trusted_peer_forgets_its_run_history(tmp_path, monkeypatch):
    from app.lan_files import FILE_STORE

    store = LanGroupStore(str(tmp_path / "unsaved-peer.json"))
    created = store.create_group("Forget peer")
    dropped = "http://192.168.1.42:8000"
    kept = "http://192.168.1.44:8000"
    store.configure_auto_sync(created["id"], True, [dropped, kept], 60)

    def offline(group_id, peer_url):
        raise ValueError("offline")

    monkeypatch.setattr(store, "sync_with_peer", offline)
    monkeypatch.setattr(FILE_STORE, "sync_with_peer", lambda groups, gid, url: {})
    assert store.run_auto_sync_once(now=1000) == 0
    assert store._auto_sync_runtime[(created["id"], dropped)]["lastError"] == "offline"

    updated = store.configure_auto_sync(created["id"], True, [kept], 60)
    assert [peer["url"] for peer in updated["peers"]] == [kept]
    assert (created["id"], dropped) not in store._auto_sync_runtime


def test_auto_sync_time_budget_leaves_unstarted_peers_due(tmp_path, monkeypatch):
    from app.lan_files import FILE_STORE

    store = LanGroupStore(str(tmp_path / "budget.json"))
    created = store.create_group("Budget")
    first, second = "http://192.168.1.50:8000", "http://192.168.1.51:8000"
    store.configure_auto_sync(created["id"], True, [first, second], 60)
    calls = []
    monkeypatch.setattr(store, "sync_with_peer", lambda gid, url: calls.append(url) or {"received": 1})
    monkeypatch.setattr(FILE_STORE, "sync_with_peer", lambda groups, gid, url: {})

    assert store.run_auto_sync_once(now=1000, budget_seconds=0) == 1
    assert calls == [first]
    assert store.run_auto_sync_once(now=1001, budget_seconds=0) == 1
    assert calls == [first, second]


def test_older_unsigned_invites_still_join_but_cannot_manage_members(tmp_path):
    import base64
    import uuid

    legacy = {
        "version": 1, "group_id": str(uuid.uuid4()), "name": "Old group", "key": "ab" * 32,
    }
    code = base64.urlsafe_b64encode(json.dumps(legacy, sort_keys=True, separators=(",", ":")).encode()).decode().rstrip("=")
    store = LanGroupStore(str(tmp_path / "legacy.json"))
    joined = store.join_group(code)
    assert joined["name"] == "Old group"
    assert store.list_groups()[0]["ownerSupported"] is False
    with pytest.raises(ValueError, match="Older groups must be recreated"):
        store.rotate_invite(joined["id"])


def test_signed_invite_detects_tampering(tmp_path):
    import base64

    owner = LanGroupStore(str(tmp_path / "owner.json"))
    group = owner.create_group("Signed invite")
    decoded = json.loads(base64.urlsafe_b64decode(group["inviteCode"] + "=" * (-len(group["inviteCode"]) % 4)))
    decoded["key"] = "00" * 32
    changed = base64.urlsafe_b64encode(json.dumps(decoded, sort_keys=True, separators=(",", ":")).encode()).decode().rstrip("=")
    with pytest.raises(ValueError, match="signature"):
        _decode_invite(changed)


def test_removing_member_rotates_key_and_retained_member_updates(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    removed = LanGroupStore(str(tmp_path / "removed.json"))
    keeper = LanGroupStore(str(tmp_path / "keeper.json"))
    group = owner.create_group("Home")
    old_code = group["inviteCode"]
    removed.join_group(old_code)
    keeper.join_group(old_code)
    gid = group["id"]
    removed.post_message(gid, "message to remove from owner’s active feed")
    timestamp, nonce, envelope = _encrypted_request(
        removed, gid,
        {"digest": removed._get_group(gid)["feed"].digest(), "entries": _entries(removed, gid)},
        nonce="removed-computer-sync-test-1234",
    )
    owner.receive_exchange(gid, envelope, timestamp, nonce)
    assert any(message["text"] == "message to remove from owner’s active feed" for message in owner.messages(gid))

    old_key = owner._get_group(gid)["key"]
    result = owner.remove_member(gid, removed.peer_id)
    assert owner._get_group(gid)["key"] != old_key
    assert result["removedPeerId"] == removed.peer_id
    assert all(message["author"] != removed.peer_id for message in owner.messages(gid))

    # A computer that only has the old invite cannot sync after key rotation.
    old_timestamp, old_nonce, old_envelope = _encrypted_request(
        removed, gid, {"digest": {}, "entries": []}, nonce="old-key-sync-after-remove-1234"
    )
    with pytest.raises(ValueError, match="unlock the sync"):
        owner.receive_exchange(gid, old_envelope, old_timestamp, old_nonce)

    updated = keeper.join_group(result["inviteCode"])
    assert updated["updated"] is True
    assert keeper._get_group(gid)["key"] == owner._get_group(gid)["key"]
    assert keeper._get_group(gid)["generation"] == owner._get_group(gid)["generation"]
    assert removed.peer_id in keeper._get_group(gid)["revoked_peers"]
    keep_timestamp, keep_nonce, keep_envelope = _encrypted_request(
        keeper, gid, {"digest": keeper._get_group(gid)["feed"].digest(), "entries": []},
        nonce="retained-computer-new-key-1234",
    )
    reply = owner.receive_exchange(gid, keep_envelope, keep_timestamp, keep_nonce)
    unlocked = _decrypt_payload(gid, keeper._get_group(gid)["key"], reply["time"], keep_nonce,
                                "response", reply["envelope"])
    assert isinstance(unlocked["entries"], list)

    # Rejoining with the new invite imports the block list and disables the removed identity.
    removed.join_group(result["inviteCode"])
    with pytest.raises(ValueError, match="removed"):
        removed.post_message(gid, "should not be accepted")


def test_owner_rotation_key_survives_restart(tmp_path):
    path = str(tmp_path / "owner.json")
    owner = LanGroupStore(path)
    group = owner.create_group("Persisted owner")
    loaded = LanGroupStore(path)
    result = loaded.rotate_invite(group["id"])
    assert result["generation"] == 2
    assert loaded.join_group(result["inviteCode"])["id"] == group["id"]


def test_encryption_hides_message_text_and_detects_changes(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    group = owner.create_group("Encrypted")
    nonce = "encryption-test-nonce-1234"
    timestamp = str(int(time.time()))
    secret_text = "the secret message must not appear in the envelope"
    payload = {"message": secret_text}
    key = owner._get_group(group["id"])["key"]
    envelope = _encrypt_payload(group["id"], key, timestamp, nonce, "request", payload)

    ciphertext = base64.b64decode(envelope["ciphertext"])
    assert secret_text.encode() not in ciphertext
    assert _decrypt_payload(group["id"], key, timestamp, nonce, "request", envelope) == payload
    with pytest.raises(ValueError, match="unlock the sync"):
        _decrypt_payload(group["id"], key, timestamp, "different-nonce-123456", "request", envelope)


def test_two_way_exchange_merges_encrypted_signed_messages(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    guest = LanGroupStore(str(tmp_path / "guest.json"))
    group = owner.create_group("Kitchen")
    guest.join_group(group["inviteCode"])
    gid = group["id"]
    owner.post_message(gid, "from owner")
    guest.post_message(gid, "from guest")

    owner_feed = owner._get_group(gid)["feed"]
    request_payload = {"digest": owner_feed.digest(), "entries": _entries(owner, gid)}
    timestamp, nonce, encrypted = _encrypted_request(owner, gid, request_payload)
    envelope = guest.receive_exchange(gid, encrypted, timestamp, nonce)

    response_payload = _decrypt_payload(gid, owner._get_group(gid)["key"], envelope["time"], nonce,
                                        "response", envelope["envelope"])
    result = owner_feed.apply([_entry_from(value) for value in response_payload["entries"]])
    assert result["applied"] == 1
    assert {message["text"] for message in owner.messages(gid)} == {"from owner", "from guest"}
    assert {message["text"] for message in guest.messages(gid)} == {"from owner", "from guest"}


def test_exchange_rejects_bad_encryption_and_replayed_request(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    guest = LanGroupStore(str(tmp_path / "guest.json"))
    group = owner.create_group("Test")
    guest.join_group(group["inviteCode"])
    payload = {"digest": {}, "entries": []}
    timestamp, nonce, envelope = _encrypted_request(owner, group["id"], payload)
    broken = {"ciphertext": "AAAA" + envelope["ciphertext"][4:]}
    with pytest.raises(ValueError, match="unlock the sync"):
        guest.receive_exchange(group["id"], broken, timestamp, nonce)

    guest.receive_exchange(group["id"], envelope, timestamp, nonce)
    with pytest.raises(ValueError, match="already used"):
        guest.receive_exchange(group["id"], envelope, timestamp, nonce)


def test_bad_signed_feed_does_not_partially_add_messages(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    guest = LanGroupStore(str(tmp_path / "guest.json"))
    group = owner.create_group("Test")
    guest.join_group(group["inviteCode"])
    owner.post_message(group["id"], "valid first message")
    owner.post_message(group["id"], "message that will be changed")
    payload = {"digest": owner._get_group(group["id"])["feed"].digest(), "entries": _entries(owner, group["id"])}
    payload["entries"][1]["body"] = "changed after signing"
    timestamp, nonce, envelope = _encrypted_request(owner, group["id"], payload)

    with pytest.raises(ValueError, match="safety checks"):
        guest.receive_exchange(group["id"], envelope, timestamp, nonce)
    assert guest.messages(group["id"]) == []


def test_sync_rate_limit_is_per_group_and_sender(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    guest = LanGroupStore(str(tmp_path / "guest.json"))
    group = owner.create_group("Rate limited")
    guest.join_group(group["inviteCode"])
    payload = {"digest": {}, "entries": []}
    for index in range(30):
        nonce = f"unique-test-nonce-{index:04d}"
        timestamp, nonce, envelope = _encrypted_request(owner, group["id"], payload, nonce)
        guest.receive_exchange(group["id"], envelope, timestamp, nonce, source="192.168.1.42")
    nonce = "unique-test-nonce-over-limit"
    timestamp, nonce, envelope = _encrypted_request(owner, group["id"], payload, nonce)
    with pytest.raises(ValueError, match="Too many tries"):
        guest.receive_exchange(group["id"], envelope, timestamp, nonce, source="192.168.1.42")


def test_locally_written_messages_are_rate_limited(tmp_path):
    store = LanGroupStore(str(tmp_path / "node.json"))
    group = store.create_group("Rate limited messages")
    for _ in range(60):
        store.post_message(group["id"], "hello")
    with pytest.raises(ValueError, match="Too many tries"):
        store.post_message(group["id"], "one too many")
    assert len(store.messages(group["id"])) == 60


def test_group_management_routes_accept_only_local_cnn_buddy_origins():
    assert is_local_browser_request("127.0.0.1", "http://localhost:8000")
    assert is_local_browser_request("::1", "http://127.0.0.1:5174")
    assert is_local_browser_request("127.0.0.1", None)
    assert not is_local_browser_request("192.168.1.42", "http://localhost:8000")
    assert not is_local_browser_request("127.0.0.1", "https://attacker.example")
    assert not is_local_browser_request("127.0.0.1", "http://localhost:9000")
    assert not is_local_browser_request("127.0.0.1", "http://localhost:8000/path")
    assert not is_local_browser_request("127.0.0.1", "http://user@localhost:8000")
    assert not is_local_browser_request("127.0.0.1", "http://localhost:")


def test_backend_custom_port_remains_a_trusted_local_ui_origin(monkeypatch):
    monkeypatch.setenv("CNNbuddy_PORT", "8765")
    assert is_local_browser_request("127.0.0.1", "http://127.0.0.1:8765")
    assert not is_local_browser_request("127.0.0.1", "http://127.0.0.1:8766")


def test_invites_and_peer_addresses_are_restricted(tmp_path, monkeypatch):
    store = LanGroupStore(str(tmp_path / "node.json"))
    store.create_group("Test")
    with pytest.raises(ValueError, match="invite code"):
        store.join_group("not an invite")
    assert store._validate_peer_url("http://192.168.1.24:8000") == "http://192.168.1.24:8000"
    assert store._validate_peer_url("http://127.0.0.1") == "http://127.0.0.1:8000"
    assert store._validate_peer_url("https://8.8.8.8") == "https://8.8.8.8:443"
    monkeypatch.setattr("app.lan_groups.socket.getaddrinfo", lambda *_a, **_k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443)),
    ])
    assert store._validate_peer_url("https://peer.example.com") == "https://peer.example.com:443"
    monkeypatch.setattr("app.lan_groups.socket.getaddrinfo", lambda *_a, **_k: [
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.168.1.9", 443)),
    ])
    with pytest.raises(ValueError, match="valid TLS certificate"):
        store._validate_peer_url("https://private-peer.example.com")
    for url in ("http://example.com", "http://8.8.8.8", "http://192.168.1.24/path", "https://user:pass@8.8.8.8"):
        with pytest.raises(ValueError, match="valid TLS certificate"):
            store._validate_peer_url(url)


def test_sync_with_peer_works_over_a_local_http_connection(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    guest = LanGroupStore(str(tmp_path / "guest.json"))
    group = owner.create_group("Local test")
    guest.join_group(group["inviteCode"])
    gid = group["id"]
    owner.post_message(gid, "owner note")
    guest.post_message(gid, "guest note")

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(size))
            response = guest.receive_exchange(
                gid, body["envelope"],
                self.headers.get("X-CNNbuddy-Time", ""),
                self.headers.get("X-CNNbuddy-Nonce", ""),
                self.client_address[0],
            )
            encoded = json.dumps(response).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        result = owner.sync_with_peer(gid, url)
        assert result["received"] == 1
        assert {message["text"] for message in owner.messages(gid)} == {"owner note", "guest note"}
        assert {message["text"] for message in guest.messages(gid)} == {"owner note", "guest note"}
        assert owner.sync_with_peer(gid, url)["received"] == 0
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_opt_in_lan_discovery_finds_a_peer_on_local_network(tmp_path):
    probe = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    owner = LanGroupStore(str(tmp_path / "owner.json"), discovery_port=port)
    guest = LanGroupStore(str(tmp_path / "guest.json"), discovery_port=port)
    guest.start_discovery()
    try:
        peers = owner.discover_peers(timeout=0.5, target_host="127.0.0.1")
        assert len(peers) == 1
        assert peers[0]["peerId"] == guest.peer_id
        assert peers[0]["address"] == "127.0.0.1"
    finally:
        guest.stop_discovery()


def test_expired_encrypted_sync_is_rejected(tmp_path):
    owner = LanGroupStore(str(tmp_path / "owner.json"))
    guest = LanGroupStore(str(tmp_path / "guest.json"))
    group = owner.create_group("Test")
    guest.join_group(group["inviteCode"])
    payload = {"digest": {}, "entries": []}
    old_time = str(int(time.time()) - 1000)
    nonce = "old-safe-test-nonce-1234"
    envelope = _encrypt_payload(group["id"], owner._get_group(group["id"])["key"],
                                old_time, nonce, "request", payload)
    with pytest.raises(ValueError, match="expired"):
        guest.receive_exchange(group["id"], envelope, old_time, nonce)

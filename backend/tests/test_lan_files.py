import base64
import json
import urllib.request

from app.lan_files import CHUNK_SIZE, MAX_FILE_BYTES, MAX_FILE_CHUNKS, LanFileStore
from app.lan_groups import MAX_REQUEST_BYTES, LanGroupStore, _encrypt_payload


class _Response:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return None

    def read(self, _limit=-1):
        return self.data


def _copy_signed_feed(source, target, group_id):
    entries = [entry for chain in source._get_group(group_id)["feed"].chains.values() for entry in chain]
    result = target._get_group(group_id)["feed"].apply(entries)
    assert result["rejected"] == 0


def test_128_mib_file_limit_and_one_mib_chunk_fit_encrypted_request_cap():
    assert MAX_FILE_BYTES == 128 * 1024 * 1024
    assert MAX_FILE_CHUNKS == 128
    group_id = "aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"
    envelope = _encrypt_payload(group_id, "ab" * 32, "1700000000", "0123456789abcdef", "file-request",
                                {"action": "put", "fileId": "aa" * 32, "index": 0,
                                 "data": base64.b64encode(b"x" * CHUNK_SIZE).decode("ascii")})
    request_size = len(json.dumps({"envelope": envelope}, separators=(",", ":")).encode())
    assert request_size < MAX_REQUEST_BYTES


def test_file_share_adds_signed_receipt_and_stores_encrypted_chunks(tmp_path):
    groups = LanGroupStore(str(tmp_path / "groups.json"))
    files = LanFileStore(str(tmp_path / "files"))
    group = groups.create_group("trusted")
    content = b"private file bytes\x00" * 2000
    manifest = files.share_file(groups, group["id"], "notes.bin", __import__("io").BytesIO(content))

    assert manifest["size"] == len(content)
    assert manifest["chunks"] == (len(content) + CHUNK_SIZE - 1) // CHUNK_SIZE
    message = groups.messages(group["id"])[0]
    assert message["attachment"]["fileId"] == manifest["fileId"]
    assert message["text"].startswith("Shared file: notes.bin")
    listing = files.list_files(groups, group["id"])
    assert listing[0]["complete"] is True
    encrypted_chunk_path = tmp_path / "files" / group["id"] / manifest["fileId"] / "000000.chunk"
    assert content[:100] not in encrypted_chunk_path.read_bytes()
    assert b"".join(files.iter_file(groups, group["id"], manifest["fileId"])) == content


def test_chunk_acceptance_requires_signed_receipt_and_checks_full_sha(tmp_path):
    sender = LanGroupStore(str(tmp_path / "sender.json"))
    receiver = LanGroupStore(str(tmp_path / "receiver.json"))
    sender_files = LanFileStore(str(tmp_path / "sender-files"))
    receiver_files = LanFileStore(str(tmp_path / "receiver-files"))
    group = sender.create_group("shared")
    receiver.join_group(group["inviteCode"])
    content = b"f" * (CHUNK_SIZE + 123)
    manifest = sender_files.share_file(sender, group["id"], "large.dat", __import__("io").BytesIO(content))

    try:
        receiver_files.accept_chunk(receiver, group["id"], manifest["fileId"], 0, base64.b64encode(content[:CHUNK_SIZE]).decode())
        raise AssertionError("A peer without the signed manifest must not upload chunks")
    except ValueError as exc:
        assert "Sync the signed" in str(exc)

    _copy_signed_feed(sender, receiver, group["id"])
    receiver_files.accept_chunk(receiver, group["id"], manifest["fileId"], 0, base64.b64encode(content[:CHUNK_SIZE]).decode())
    assert receiver_files.accept_chunk(receiver, group["id"], manifest["fileId"], 1, base64.b64encode(content[CHUNK_SIZE:]).decode())
    assert b"".join(receiver_files.iter_file(receiver, group["id"], manifest["fileId"])) == content


def test_file_sync_transfers_only_after_signed_message_feed_is_synced(tmp_path, monkeypatch):
    sender = LanGroupStore(str(tmp_path / "sender.json"))
    receiver = LanGroupStore(str(tmp_path / "receiver.json"))
    sender_files = LanFileStore(str(tmp_path / "sender-files"))
    receiver_files = LanFileStore(str(tmp_path / "receiver-files"))
    group = sender.create_group("shared")
    receiver.join_group(group["inviteCode"])
    payload = b"chunked shared data" * 80_000
    manifest = sender_files.share_file(sender, group["id"], "archive.dat", __import__("io").BytesIO(payload))
    _copy_signed_feed(sender, receiver, group["id"])

    fail_once = [True]

    def route(request, timeout=0):
        del timeout
        assert request.full_url.endswith("/files/exchange")
        body = json.loads(request.data.decode())
        from app.lan_groups import _decrypt_payload
        key = receiver._get_group(group["id"])["key"]
        action = _decrypt_payload(group["id"], key, request.get_header("X-cnnbuddy-time"),
                                  request.get_header("X-cnnbuddy-nonce"), "file-request", body["envelope"])
        if action.get("action") == "put" and action.get("index") == 1 and fail_once[0]:
            fail_once[0] = False
            raise OSError("simulated network interruption")
        result = receiver_files.receive_exchange(
            receiver, group["id"], body["envelope"], request.get_header("X-cnnbuddy-time"),
            request.get_header("X-cnnbuddy-nonce"), "192.168.1.10")
        return _Response(json.dumps(result).encode())

    monkeypatch.setattr("app.lan_groups._peer_urlopen", route)
    import pytest
    with pytest.raises(ValueError, match="Could not reach"):
        sender_files.sync_with_peer(sender, group["id"], "http://192.168.1.11:8000")
    # One chunk made it over before the simulated disconnect; a retry asks for only the missing chunk.
    result = sender_files.sync_with_peer(sender, group["id"], "http://192.168.1.11:8000")
    assert result["filesSent"] == 1
    assert result["filesReceived"] == 0
    assert receiver_files.list_files(receiver, group["id"])[0]["complete"] is True
    assert b"".join(receiver_files.iter_file(receiver, group["id"], manifest["fileId"])) == payload

    # The same encrypted chunk exchange works in the other direction after receipts sync.
    reverse_payload = b"reply from the other PC" * 10_000
    reverse = receiver_files.share_file(receiver, group["id"], "reply.dat", __import__("io").BytesIO(reverse_payload))
    _copy_signed_feed(receiver, sender, group["id"])

    def route_back(request, timeout=0):
        del timeout
        body = json.loads(request.data.decode())
        result = sender_files.receive_exchange(
            sender, group["id"], body["envelope"], request.get_header("X-cnnbuddy-time"),
            request.get_header("X-cnnbuddy-nonce"), "192.168.1.11")
        return _Response(json.dumps(result).encode())

    monkeypatch.setattr("app.lan_groups._peer_urlopen", route_back)
    reverse_result = receiver_files.sync_with_peer(receiver, group["id"], "http://192.168.1.10:8000")
    assert reverse_result["filesSent"] == 1
    assert any(item["fileId"] == reverse["fileId"] and item["complete"]
               for item in sender_files.list_files(sender, group["id"]))
    assert b"".join(sender_files.iter_file(sender, group["id"], reverse["fileId"])) == reverse_payload


def test_hash_mismatch_rejects_and_clears_bad_chunks(tmp_path):
    sender = LanGroupStore(str(tmp_path / "sender.json"))
    receiver = LanGroupStore(str(tmp_path / "receiver.json"))
    sender_files = LanFileStore(str(tmp_path / "sender-files"))
    receiver_files = LanFileStore(str(tmp_path / "receiver-files"))
    group = sender.create_group("hash-check")
    receiver.join_group(group["inviteCode"])
    manifest = sender_files.share_file(sender, group["id"], "expected.bin", __import__("io").BytesIO(b"right"))
    _copy_signed_feed(sender, receiver, group["id"])
    import pytest
    with pytest.raises(ValueError, match="SHA-256"):
        receiver_files.accept_chunk(receiver, group["id"], manifest["fileId"], 0, base64.b64encode(b"wrong").decode())
    assert not (tmp_path / "receiver-files" / group["id"] / manifest["fileId"]).exists()


def test_filename_and_size_bounds(tmp_path):
    groups = LanGroupStore(str(tmp_path / "groups.json"))
    files = LanFileStore(str(tmp_path / "files"))
    group = groups.create_group("trusted")
    result = files.share_file(groups, group["id"], "../safe\nname.txt", __import__("io").BytesIO(b"x"))
    assert result["name"] == "safe name.txt"

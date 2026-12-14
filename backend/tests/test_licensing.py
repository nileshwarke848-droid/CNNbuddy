"""Offline licences: signed, machine-bound, watermarked, no server involved.

The seller's private key signs once at issue time; every buyer's copy
verifies with nothing but the embedded public key. These tests hold the whole
story: genuine licences pass, every way of doctoring one fails with a plain
sentence, and the free app stays free when no licence exists.
"""
import json
import os
import time

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat

from app import licensing
from app.licensing import (
    LicenseError,
    has_feature,
    install_license,
    issue_license,
    machine_fingerprint,
    mask_serial,
    require,
    status,
    verify_license,
)


def _publisher():
    private = Ed25519PrivateKey.generate()
    pub = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    return private, pub


def _write(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle)
    return str(path)


# ---------------------------------------------------------------- issuing & verifying

def test_issue_and_verify_roundtrip_bound_to_this_machine():
    private, pub = _publisher()
    fingerprint = machine_fingerprint()
    licence = issue_license(private, serial="SELL-2026-0001", machine=fingerprint,
                            licensee="A. Buyer")
    checked = verify_license(licence, publisher_hex=pub)
    assert checked["serial"] == "SELL-2026-0001"
    assert checked["licensee"] == "A. Buyer"


def test_portable_licence_verifies_on_any_fingerprint():
    private, pub = _publisher()
    licence = issue_license(private, serial="SITE-AAAA-1", machine="any")
    assert verify_license(licence, publisher_hex=pub,
                          fingerprint="ff" * 32)["machine"] == "any"


def test_wrong_machine_is_refused_with_a_plain_sentence():
    private, pub = _publisher()
    licence = issue_license(private, serial="SELL-2026-0002", machine="aa" * 32)
    with pytest.raises(LicenseError, match="different computer"):
        verify_license(licence, publisher_hex=pub, fingerprint="bb" * 32)


def test_expired_licence_is_refused():
    private, pub = _publisher()
    licence = issue_license(private, serial="SELL-2026-0003", machine="any",
                            expires=time.time() - 10)
    with pytest.raises(LicenseError, match="expired"):
        verify_license(licence, publisher_hex=pub)
    fresh = issue_license(private, serial="SELL-2026-0004", machine="any",
                          expires=time.time() + 3600)
    assert verify_license(fresh, publisher_hex=pub)


def test_every_doctoring_attempt_fails_signature_or_shape():
    private, pub = _publisher()
    licence = issue_license(private, serial="SELL-2026-0005", machine="any")

    edited_serial = {**licence, "serial": "SELL-2026-9999"}
    with pytest.raises(LicenseError, match="edited or it is not ours"):
        verify_license(edited_serial, publisher_hex=pub)

    edited_expiry = {**licence, "expires": time.time() + 99_999_999}
    with pytest.raises(LicenseError, match="edited or it is not ours"):
        verify_license(edited_expiry, publisher_hex=pub)

    other_key = Ed25519PrivateKey.generate().public_key().public_bytes(
        Encoding.Raw, PublicFormat.Raw).hex()
    with pytest.raises(LicenseError, match="publisher's key"):
        verify_license(licence, publisher_hex=other_key)

    with pytest.raises(LicenseError, match="not a CNNbuddy licence"):
        verify_license({"type": "coupon", "sig": "00" * 64}, publisher_hex=pub)
    with pytest.raises(LicenseError, match="signature"):
        verify_license({**licence, "sig": "00" * 127}, publisher_hex=pub)
    with pytest.raises(LicenseError, match="publisher key"):
        verify_license(licence, publisher_hex="")


def test_watermark_serial_is_in_the_file_and_masked_in_status():
    private, pub = _publisher()
    licence = issue_license(private, serial="BUYER-SECRET-42", machine="any")
    raw = json.dumps(licence)
    assert "BUYER-SECRET-42" in raw, "the serial must be traceable in the file"
    assert mask_serial("BUYER-SECRET-42") == "BUYE…T-42"
    assert "BUYER-SECRET-42" not in mask_serial("BUYER-SECRET-42")


# ---------------------------------------------------------------- installed licence

def test_install_verify_status_and_feature_gates(tmp_path):
    private, pub = _publisher()
    installed = str(tmp_path / "data" / "license.json")
    source = _write(tmp_path / "buyer.json",
                    issue_license(private, serial="SELL-2026-0010",
                                  machine=machine_fingerprint(),
                                  features=["relay", "exports"]))

    payload = install_license(source, path=installed, publisher_hex=pub)
    assert payload["serial"] == "SELL-2026-0010"

    current = status(installed, publisher_hex=pub)
    assert current["licensed"] is True
    assert current["machine"] == "this computer"
    assert current["features"] == ["relay", "exports"]
    assert current["serial"] == "SELL…0010"

    assert has_feature("relay", installed, publisher_hex=pub) is True
    assert has_feature("batch", installed, publisher_hex=pub) is False
    require("relay", installed, publisher_hex=pub)
    with pytest.raises(LicenseError, match="needs a valid licence"):
        require("batch", installed, publisher_hex=pub)

    # installing a licence for another machine refuses and changes nothing
    foreign = _write(tmp_path / "foreign.json",
                     issue_license(private, serial="SELL-2026-0011", machine="cc" * 32))
    before = open(installed, "rb").read()
    with pytest.raises(LicenseError, match="different computer"):
        install_license(foreign, path=installed, publisher_hex=pub)
    assert open(installed, "rb").read() == before


def test_free_mode_without_license_or_publisher_key(tmp_path):
    installed = str(tmp_path / "none.json")
    # no publisher key, no licence: the app stays in free mode, never crashes
    current = status(installed, publisher_hex="")
    assert current["licensed"] is False and current["publisherKey"] is False
    assert has_feature("anything", installed, publisher_hex="") is False
    with pytest.raises(LicenseError, match="needs a valid licence"):
        require("anything", installed, publisher_hex="")

    # a licence present but no embedded key: honest refusal, not silent pass
    private, _pub = _publisher()
    _write(installed, issue_license(private, serial="SELL-2026-0012", machine="any"))
    assert status(installed, publisher_hex="")["licensed"] is False


def test_bad_installed_file_reports_reason_instead_of_crashing(tmp_path):
    broken = _write(tmp_path / "broken.json", {"type": "cnnbuddy_license"})
    private, pub = _publisher()
    current = status(broken, publisher_hex=pub)
    assert current["licensed"] is False and "signature" in current["reason"]

    garbage = tmp_path / "garbage.json"
    garbage.write_text("{not json", encoding="utf-8")
    assert status(str(garbage), publisher_hex=pub)["licensed"] is False
    assert licensing.load_license(str(tmp_path / "missing.json")) is None


# ---------------------------------------------------------------- fingerprint & CLI

def test_fingerprint_is_stable_and_hex():
    first = machine_fingerprint()
    assert first == machine_fingerprint()
    assert len(first) == 64
    int(first, 16)  # valid hex


def test_cli_keygen_issue_verify_status(tmp_path, capsys, monkeypatch):
    key = str(tmp_path / "signing.key")
    licence_file = str(tmp_path / "buyer.json")
    installed = str(tmp_path / "installed.json")

    assert licensing.main(["keygen", "--out", key]) == 0
    if os.name != "nt":  # POSIX mode bits are not a Windows ACL check.
        assert oct(os.stat(key).st_mode & 0o777) == "0o600"
    pub = capsys.readouterr().out.split("Publisher public key for builds: ")[1].strip()
    monkeypatch.setattr(licensing, "PUBLISHER_PUB_HEX", pub)

    assert licensing.main(["issue", "--key", key, "--serial", "CLI-SELL-01",
                           "--machine", "this-machine", "--licensee", "Local Buyer",
                           "--out", licence_file]) == 0
    capsys.readouterr()

    assert licensing.main(["verify", "--file", licence_file, "--pub", pub]) == 0
    verified = capsys.readouterr().out
    assert "VALID" in verified and "CLI-SELL-01" in verified

    # install through the app path, then status succeeds
    payload = install_license(licence_file, path=installed, publisher_hex=pub)
    assert payload["serial"] == "CLI-SELL-01"
    assert licensing.main(["status", "--file", installed]) == 0
    shown = json.loads(capsys.readouterr().out)
    assert shown["licensed"] is True and shown["machine"] == "this computer"

    # tampered copy fails verify through the same CLI
    value = json.loads(open(licence_file, encoding="utf-8").read())
    value["serial"] = "CLI-SELL-99"
    tampered = _write(tmp_path / "tampered.json", value)
    with pytest.raises(LicenseError, match="edited or it is not ours"):
        licensing.main(["verify", "--file", tampered, "--pub", pub])


def test_cli_status_on_missing_licence_exits_nonzero(tmp_path, capsys):
    missing = str(tmp_path / "absent.json")
    assert licensing.main(["status", "--file", missing]) == 1
    assert "no licence installed" in capsys.readouterr().out

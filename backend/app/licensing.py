"""Offline signed licences — sell locally, verify without a server.

How it fits together (and where the trust actually comes from):

  * The **publisher keypair** belongs to the seller. The private half never
    leaves the seller's machine (it lives in an owner-only file the issuing
    CLI reads); the public half is embedded in shipped builds through
    `PUBLISHER_PUB_HEX`. A licence is an Ed25519 signature over a canonical
    JSON payload — copying, editing, or reusing someone else's licence file
    either fails the signature or fails the machine check.
  * **Machine binding**: a licence may name this computer's fingerprint
    (platform machine-id + MAC, hashed) or say `any` for portable/site use.
  * **Watermarking**: every licence carries a unique serial in plain text
    inside the signed payload, so a leaked file points back to its buyer.
  * **Free mode stays free**: with no publisher key configured and no licence
    installed, everything the app does today keeps working — this module only
    answers questions (`status`, `has_feature`, `require`) for features the
    product later decides to gate.

Honest limit, stated once: verification lives in the application code, so a
determined attacker who can patch the app can patch this check too. The real
escalation ladder is signed binaries (Authenticode) plus this check — the
licence makes casual copying worthless, the signature makes tampering
obvious, and the watermark makes sharing traceable.
"""
from __future__ import annotations

import hashlib
import json
import os
import secrets
import socket
import time
import uuid
from typing import Any, Optional

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)
from cryptography.hazmat.primitives.serialization import (
    Encoding,
    NoEncryption,
    PrivateFormat,
    PublicFormat,
)

from .paths import data_path

LICENSE_KIND = "cnnbuddy_license"
DEFAULT_LICENSE_PATH = data_path("license.json")
# Shipped builds embed the seller's public key here (or set
# CNNBUDDY_LICENSE_PUB). Empty string = licensing disabled = free mode.
PUBLISHER_PUB_HEX = os.environ.get("CNNBUDDY_LICENSE_PUB", "")


class LicenseError(ValueError):
    """A licence problem explained in one plain sentence."""


# ---------------------------------------------------------------- machine identity

def machine_fingerprint() -> str:
    """Stable-ish identity of this computer, hashed to64 hex characters.

    Platform machine-id where available (Windows MachineGuid, Linux
    machine-id), plus the MAC and hostname. Hostname changes are common, so
    only machine-id and MAC are hashed in — a renamed computer keeps its
    licence; a mainboard swap asks the seller for a re-issue.
    """
    parts: list[str] = []
    if os.name == "nt":  # pragma: no cover - Windows path, exercised on real PCs
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                r"SOFTWARE\Microsoft\Cryptography") as key:
                parts.append(str(winreg.QueryValueEx(key, "MachineGuid")[0]))
        except OSError:
            parts.append("windows-unknown")
    else:
        for candidate in ("/etc/machine-id", "/var/lib/dbus/machine-id"):
            try:
                with open(candidate, "r", encoding="utf-8") as handle:
                    value = handle.read().strip()
                if value:
                    parts.append(value)
                    break
            except OSError:
                continue
        else:
            parts.append("machine-id-unknown")
    parts.append(hex(uuid.getnode()))
    return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


# ---------------------------------------------------------------- licence records

def issue_license(private_key: Ed25519PrivateKey, *, serial: str,
                  machine: str = "any", expires: Optional[float] = None,
                  features: Optional[list] = None, licensee: str = "") -> dict:
    """Build and sign a licence. `machine` is a fingerprint or "any"."""
    clean_serial = str(serial or "").strip()
    if not (6 <= len(clean_serial) <= 64):
        raise LicenseError("A licence serial must be 6 to 64 characters.")
    if machine != "any" and len(machine) != 64:
        raise LicenseError("A machine-bound licence needs the machine's fingerprint.")
    issued = time.time()
    payload: dict[str, Any] = {
        "type": LICENSE_KIND,
        "serial": clean_serial,
        "machine": str(machine),
        "issued_at": issued,
        "expires": None if expires is None else float(expires),
        "features": [str(f) for f in (features if features is not None else ["*"])],
        "licensee": str(licensee or "")[:120],
    }
    signature = private_key.sign(_canonical(payload))
    return {**payload, "sig": signature.hex()}


def verify_license(license_value: Any, *, publisher_hex: Optional[str] = None,
                   fingerprint: Optional[str] = None,
                   now: Optional[float] = None) -> dict:
    """Check a licence against the publisher key and this machine.

    Returns the payload when it is valid for this computer at `now`;
    raises LicenseError with a plain sentence otherwise.
    """
    publisher_hex = publisher_hex if publisher_hex is not None else PUBLISHER_PUB_HEX
    if not publisher_hex:
        raise LicenseError("This build cannot check licences: no publisher key is embedded.")
    if not isinstance(license_value, dict) or license_value.get("type") != LICENSE_KIND:
        raise LicenseError("That file is not a CNNbuddy licence.")
    signature = license_value.get("sig")
    if not isinstance(signature, str) or len(signature) != 128:
        raise LicenseError("That licence is missing its signature.")
    payload = {key: license_value.get(key)
               for key in ("type", "serial", "machine", "issued_at",
                           "expires", "features", "licensee")}
    try:
        publisher = Ed25519PublicKey.from_public_bytes(bytes.fromhex(publisher_hex))
        publisher.verify(bytes.fromhex(signature), _canonical(payload))
    except (ValueError, InvalidSignature) as exc:
        raise LicenseError("That licence's signature does not match the publisher's key — "
                           "it was edited or it is not ours.") from exc
    if not isinstance(payload["serial"], str) or not (6 <= len(payload["serial"]) <= 64):
        raise LicenseError("That licence has an invalid serial.")
    if payload["machine"] != "any":
        if not isinstance(payload["machine"], str) or len(payload["machine"]) != 64:
            raise LicenseError("That licence has an invalid machine binding.")
        current = fingerprint if fingerprint is not None else machine_fingerprint()
        if not secrets.compare_digest(payload["machine"], current):
            raise LicenseError("That licence belongs to a different computer. "
                               "Ask the seller for one issued for this machine.")
    expires = payload["expires"]
    if expires is not None:
        if not isinstance(expires, (int, float)) or isinstance(expires, bool):
            raise LicenseError("That licence has an invalid expiry date.")
        moment = time.time() if now is None else now
        if moment > float(expires):
            raise LicenseError("That licence has expired. Ask the seller for a renewal.")
    if not isinstance(payload["features"], list) or \
            not all(isinstance(item, str) for item in payload["features"]):
        raise LicenseError("That licence has an invalid feature list.")
    return payload


def mask_serial(serial: str) -> str:
    """Show enough of a serial to recognise it, not enough to reuse."""
    serial = str(serial)
    if len(serial) <= 8:
        return serial
    return f"{serial[:4]}…{serial[-4:]}"


# ---------------------------------------------------------------- installed licence

def load_license(path: str = DEFAULT_LICENSE_PATH) -> Optional[dict]:
    """Read the installed licence file, or None when there is not one."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
    except (OSError, ValueError):
        return None
    return value if isinstance(value, dict) else None


def install_license(source_path: str, *, path: str = DEFAULT_LICENSE_PATH,
                    publisher_hex: Optional[str] = None) -> dict:
    """Validate a licence file for THIS machine, then put it in place."""
    value = load_license(source_path)
    if value is None:
        raise LicenseError("That file is not a readable CNNbuddy licence.")
    payload = verify_license(value, publisher_hex=publisher_hex)
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, separators=(",", ":"))
    if os.name != "nt":
        os.chmod(path, 0o600)
    return payload


def status(path: str = DEFAULT_LICENSE_PATH, *, publisher_hex: Optional[str] = None,
           fingerprint: Optional[str] = None) -> dict:
    """What the app would tell the user about their licence (never raises)."""
    publisher_hex = publisher_hex if publisher_hex is not None else PUBLISHER_PUB_HEX
    value = load_license(path)
    if value is None:
        return {"licensed": False, "reason": "no licence installed",
                "publisherKey": bool(publisher_hex)}
    try:
        payload = verify_license(value, publisher_hex=publisher_hex,
                                 fingerprint=fingerprint)
    except LicenseError as exc:
        return {"licensed": False, "reason": str(exc), "publisherKey": bool(publisher_hex)}
    return {
        "licensed": True,
        "serial": mask_serial(payload["serial"]),
        "machine": "this computer" if payload["machine"] != "any" else "any computer",
        "expires": payload["expires"],
        "features": payload["features"],
        "licensee": payload["licensee"],
        "publisherKey": True,
    }


def has_feature(feature: str, path: str = DEFAULT_LICENSE_PATH,
                *, publisher_hex: Optional[str] = None) -> bool:
    current = status(path, publisher_hex=publisher_hex)
    if not current["licensed"]:
        return False
    features = current["features"]
    return "*" in features or str(feature) in features


def require(feature: str, path: str = DEFAULT_LICENSE_PATH,
            *, publisher_hex: Optional[str] = None) -> None:
    """Gate for features the product marks as paid; plain-sentence refusal."""
    if has_feature(feature, path, publisher_hex=publisher_hex):
        return
    current = status(path, publisher_hex=publisher_hex)
    reason = current.get("reason", "no licence installed")
    raise LicenseError(f"The “{feature}” feature needs a valid licence ({reason}).")


# ---------------------------------------------------------------- seller's CLI

def _read_signing_key(path: str) -> Ed25519PrivateKey:
    try:
        with open(path, "r", encoding="utf-8") as handle:
            raw = handle.read().strip()
        key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(raw))
    except (OSError, ValueError) as exc:
        raise LicenseError("The signing key file is missing or damaged.") from exc
    return key


def main(argv: Optional[list[str]] = None) -> int:
    """Seller's offline tool: keygen → issue → verify → status.

    The private key never leaves the seller's machine; licences it produces
    verify on buyers' machines with nothing but the embedded public key.
    """
    import argparse
    parser = argparse.ArgumentParser(
        prog="python -m app.licensing",
        description="Issue and check offline CNNbuddy licences (no server involved).")
    sub = parser.add_subparsers(dest="command", required=True)

    p_keygen = sub.add_parser("keygen", help="create the seller's signing keypair")
    p_keygen.add_argument("--out", default="cnnbuddy_signing.key",
                          help="where to write the private key (owner-only file)")

    p_issue = sub.add_parser("issue", help="sign a licence for a buyer")
    p_issue.add_argument("--key", required=True, help="signing key file from keygen")
    p_issue.add_argument("--serial", required=True, help="unique serial for this buyer")
    p_issue.add_argument("--machine", default="any",
                         help="buyer fingerprint, 'any', or 'this-machine' to bind here")
    p_issue.add_argument("--licensee", default="", help="buyer's name (watermark aid)")
    p_issue.add_argument("--expires", default=None, help="YYYY-MM-DD, or omit for no expiry")
    p_issue.add_argument("--feature", action="append", dest="features",
                         help="feature this licence unlocks (repeatable; default: all)")
    p_issue.add_argument("--out", required=True, help="licence file to write")

    p_verify = sub.add_parser("verify", help="check a licence file against this machine")
    p_verify.add_argument("--file", required=True)
    p_verify.add_argument("--pub", default=None,
                          help="publisher public key hex (default: embedded/env)")

    p_status = sub.add_parser("status", help="show the installed licence")
    p_status.add_argument("--file", default=None,
                          help="licence file to inspect (default: the app's)")

    args = parser.parse_args(argv)

    if args.command == "keygen":
        private = Ed25519PrivateKey.generate()
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(private.private_bytes(Encoding.Raw, PrivateFormat.Raw,
                                               NoEncryption()).hex() + "\n")
        if os.name != "nt":
            os.chmod(args.out, 0o600)
        pub = private.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
        print(f"Signing key written to {args.out} (keep it off buyer machines!).")
        print(f"Publisher public key for builds: {pub}")
        return 0

    if args.command == "issue":
        private = _read_signing_key(args.key)
        expires: Optional[float] = None
        if args.expires:
            try:
                expires = time.mktime(time.strptime(args.expires, "%Y-%m-%d"))
            except ValueError:
                raise LicenseError("Use a date like 2027-06-30 for --expires.")
        machine = machine_fingerprint() if args.machine == "this-machine" else args.machine
        license_value = issue_license(private, serial=args.serial, machine=machine,
                                      expires=expires, features=args.features,
                                      licensee=args.licensee)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(license_value, handle, ensure_ascii=False, separators=(",", ":"))
        if os.name != "nt":
            os.chmod(args.out, 0o600)
        bound = "this machine" if machine != "any" else "any computer"
        print(f"Licence {license_value['serial']} written to {args.out} ({bound}).")
        return 0

    if args.command == "verify":
        value = load_license(args.file)
        if value is None:
            raise LicenseError("That file is not a readable CNNbuddy licence.")
        payload = verify_license(value, publisher_hex=args.pub)
        print(f"VALID: serial {payload['serial']} for "
              f"{'this machine' if payload['machine'] != 'any' else 'any computer'}"
              + (f", expires {time.strftime('%Y-%m-%d', time.localtime(payload['expires']))}"
                 if payload["expires"] else ", no expiry"))
        return 0

    if args.command == "status":
        current = status(args.file or DEFAULT_LICENSE_PATH,
                         publisher_hex=args.pub if hasattr(args, "pub") else None)
        print(json.dumps(current, indent=2, ensure_ascii=False))
        return 0 if current["licensed"] else 1

    return 2  # pragma: no cover - argparse enforces a command


if __name__ == "__main__":  # pragma: no cover - manual entrypoint
    raise SystemExit(main())

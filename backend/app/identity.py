"""Local-first identity: an Ed25519 keypair plus a signed username claim.

There is no phone number, no email and no central user database. Your name is a
statement your own key signs, and every client decides who owns a name by
first-seen wins: the first key seen with a name keeps it, and a later key that
wants the same name gets a deterministic rename (`name#xxxx`, four hex
characters of *its own* key) that every member derives identically without
asking anyone.

Identity files are authenticated-encrypted at rest through
`local_storage_crypto` — the same machinery the group store and knowledge pack
use — so the private key never sits readable on disk.
"""
from __future__ import annotations

import json
import os
import time
import unicodedata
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

from .local_storage_crypto import (
    load_json as load_encrypted_json,
    load_or_create_key,
    save_json as save_encrypted_json,
)
from .paths import data_path

DEFAULT_PATH = data_path("identity.json")
CLAIM_KIND = "username_claim"
USERNAME_MIN = 3
USERNAME_MAX = 24
_NAME_PUNCT = ("_", "-", ".")


def normalize_username(name: Any) -> str:
    """Validate and clean a username; raise ValueError with a plain sentence.

    Letters and digits of any script count, and so do combining marks —
    Devanagari matras are marks, not word characters, but a name like
    संस्कृत_शब्द must survive intact (same lesson as the Wave 0 name slugs).
    """
    text = str(name or "").strip()
    if not (USERNAME_MIN <= len(text) <= USERNAME_MAX):
        raise ValueError(f"Usernames must be {USERNAME_MIN} to {USERNAME_MAX} characters long.")
    if not all(ch.isalnum() or ch in _NAME_PUNCT or unicodedata.category(ch).startswith("M") for ch in text):
        raise ValueError("Usernames may use letters, numbers, dots, dashes and underscores only.")
    if not text[0].isalnum():
        raise ValueError("Usernames must start with a letter or number.")
    if not any(ch.isalnum() for ch in text):
        raise ValueError("Usernames need at least one letter or number.")
    return text


def claim_message(username: str, pub_hex: str, issued_at: float, subject_pub: str) -> bytes:
    """The exact bytes a username claim signs — canonical, stable, Unicode-safe.

    `pub` is the key that signs (the identity); `subject` is the key the name is
    bound to (the account key that writes group messages). They are equal for a
    normal self-claim.
    """
    return json.dumps(
        {"pub": pub_hex, "subject": subject_pub, "type": CLAIM_KIND,
         "issued_at": issued_at, "username": username},
        sort_keys=True, separators=(",", ":"), ensure_ascii=False,
    ).encode("utf-8")


def make_claim(username: str, private_key: Ed25519PrivateKey,
               issued_at: Optional[float] = None,
               subject_pub: Optional[str] = None) -> dict:
    """Build a signed claim: `username` is asserted by this key for the subject."""
    clean = normalize_username(username)
    pub_hex = private_key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw).hex()
    subject = subject_pub or pub_hex
    if len(subject) != 64:
        raise ValueError("That username claim is not valid.")
    issued = time.time() if issued_at is None else float(issued_at)
    signature = private_key.sign(claim_message(clean, pub_hex, issued, subject))
    return {
        "type": CLAIM_KIND,
        "username": clean,
        "pub": pub_hex,
        "subject": subject,
        "issued_at": issued,
        "sig": signature.hex(),
    }


def verify_claim(claim: Any) -> dict:
    """Return the claim if its signature is valid; raise ValueError with a plain
    sentence otherwise (bad shape, bad username, or a signature that does not
    match the key it claims)."""
    if not isinstance(claim, dict) or claim.get("type") != CLAIM_KIND:
        raise ValueError("That username claim is not valid.")
    username = claim.get("username")
    pub_hex = claim.get("pub")
    subject = claim.get("subject")
    signature = claim.get("sig")
    issued = claim.get("issued_at")
    if not isinstance(username, str) or not isinstance(pub_hex, str) or not isinstance(signature, str):
        raise ValueError("That username claim is not valid.")
    if not isinstance(subject, str) or not isinstance(issued, (int, float)) or isinstance(issued, bool):
        raise ValueError("That username claim is not valid.")
    normalize_username(username)  # raises its own plain sentence when malformed
    if len(pub_hex) != 64 or len(subject) != 64 or len(signature) != 128:
        raise ValueError("That username claim is not valid.")
    try:
        public = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        public.verify(bytes.fromhex(signature),
                      claim_message(username, pub_hex, float(issued), subject))
    except (ValueError, InvalidSignature) as exc:
        raise ValueError("That username claim's signature does not match its key.") from exc
    return claim


def claim_body(claim: dict) -> str:
    """Serialise a claim for a feed entry body."""
    return json.dumps(claim, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def parse_claim_body(body: Any) -> Optional[dict]:
    """Return the claim when a feed-entry body *is* a claim, else None.

    Plain chat text can never be mistaken for a claim: a claim body must be a
    JSON object carrying the claim type (its signature is checked separately,
    against the chain author, before any name is trusted).
    """
    if not isinstance(body, str):
        return None
    text = body.strip()
    if not text.startswith("{"):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    if isinstance(value, dict) and value.get("type") == CLAIM_KIND:
        return value
    return None


class ClaimRegistry:
    """First-seen-wins username bindings, decided locally and deterministically.

    Callers must apply claims in a stable global order (timestamp, author, seq)
    so every member of a group reaches the same names without talking to
    anyone. Invalid claims are rejected with a reason, never raised.
    """

    def __init__(self) -> None:
        self._by_pub: dict[str, str] = {}
        self._by_name: dict[str, str] = {}  # casefolded name -> owning pubkey

    def display(self, pub_hex: str) -> Optional[str]:
        return self._by_pub.get(pub_hex)

    def bindings(self) -> dict[str, str]:
        return dict(self._by_pub)

    def apply(self, claim: Any) -> dict:
        try:
            verified = verify_claim(claim)
        except ValueError as exc:
            return {"accepted": False, "username": None, "renamed": False, "reason": str(exc)}
        username = verified["username"]
        pub_hex = verified["subject"]
        bound = self._by_pub.get(pub_hex)
        if bound is not None:
            if bound.casefold() == username.casefold():
                return {"accepted": True, "username": bound, "renamed": False, "reason": ""}
            return {
                "accepted": False,
                "username": bound,
                "renamed": False,
                "reason": f"This key already uses the username {bound}.",
            }
        final = username
        if self._by_name.get(username.casefold()) is not None:
            final = self._rename(username, pub_hex)
        self._by_pub[pub_hex] = final
        self._by_name[final.casefold()] = pub_hex
        return {"accepted": True, "username": final, "renamed": final != username, "reason": ""}

    def _rename(self, base: str, pub_hex: str) -> str:
        """Deterministic rename from the claiming key itself — same answer on
        every member's computer: name#xxxx → name#xxxxxx → … → full key."""
        for width in (4, 6, 8, 64):
            candidate = f"{base}#{pub_hex[:width]}"
            owner = self._by_name.get(candidate.casefold())
            if owner is None or owner == pub_hex:
                return candidate
        return f"{base}#{pub_hex}"  # pragma: no cover - full-key suffix always fits


class Identity:
    """This computer's account: a keypair plus the username it claims."""

    def __init__(self, path: str, username: str, private_key: Ed25519PrivateKey):
        self.path = os.path.abspath(path)
        self.username = username
        self.private_key = private_key
        self.pub_hex = private_key.public_key().public_bytes(
            Encoding.Raw, PublicFormat.Raw,
        ).hex()

    def make_claim(self, issued_at: Optional[float] = None,
                   subject_pub: Optional[str] = None) -> dict:
        return make_claim(self.username, self.private_key, issued_at, subject_pub)

    def _save(self) -> None:
        payload = {
            "private_key": self.private_key.private_bytes(
                Encoding.Raw, PrivateFormat.Raw, NoEncryption(),
            ).hex(),
            "username": self.username,
            "created_at": time.time(),
        }
        key = load_or_create_key(self.path)
        save_encrypted_json(self.path, payload, key, purpose="identity")

    @classmethod
    def create(cls, path: str, username: str) -> "Identity":
        clean = normalize_username(username)
        path = os.path.abspath(path)
        if os.path.isfile(path):
            raise ValueError("This computer already has an identity. Use it, or delete its file to start over.")
        private_key = Ed25519PrivateKey.generate()
        identity = cls(path, clean, private_key)
        identity._save()
        return identity

    @classmethod
    def load(cls, path: str) -> "Identity":
        path = os.path.abspath(path)
        if not os.path.isfile(path):
            raise ValueError("There is no identity on this computer yet. Choose a username first.")
        key = load_or_create_key(path)
        payload = load_encrypted_json(path, key, purpose="identity")
        private_hex = payload.get("private_key")
        if not isinstance(private_hex, str) or len(private_hex) != 64:
            raise ValueError("This computer's identity file is damaged. Restore it from a backup.")
        try:
            username = normalize_username(payload.get("username"))
            private_key = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(private_hex))
        except (ValueError, TypeError) as exc:
            raise ValueError("This computer's identity file is damaged. Restore it from a backup.") from exc
        return cls(path, username, private_key)

    @classmethod
    def load_or_none(cls, path: str) -> Optional["Identity"]:
        try:
            return cls.load(path)
        except (ValueError, OSError):
            return None

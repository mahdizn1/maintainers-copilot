"""Unit tests for `app.core.security` — passwords and JWTs.

These cover the primitives only. End-to-end /auth flow is exercised
by hand against a running stack (see RUNBOOK.md).
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

import jwt
import pytest

from app.core.exceptions import AuthenticationError
from app.core.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)


# 64-byte test secret — long enough that PyJWT doesn't emit
# InsecureKeyLengthWarning when used with HS256.
SECRET = "test-secret-do-not-use-in-prod-" + "x" * 40


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def test_hash_password_is_not_plaintext() -> None:
    plain = "correct horse battery staple"
    hashed = hash_password(plain)
    assert hashed != plain
    assert hashed.startswith("$2")  # bcrypt prefix


def test_hash_password_is_salted() -> None:
    plain = "same password"
    a = hash_password(plain)
    b = hash_password(plain)
    assert a != b  # different salts


def test_verify_password_accepts_correct() -> None:
    plain = "hunter2hunter2"
    assert verify_password(plain, hash_password(plain)) is True


def test_verify_password_rejects_wrong() -> None:
    assert verify_password("wrong", hash_password("right")) is False


def test_verify_password_rejects_malformed_hash() -> None:
    # Must not raise — returns False on a hash bcrypt can't parse.
    assert verify_password("anything", "not-a-bcrypt-hash") is False


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------

def test_token_roundtrip() -> None:
    user_id = uuid4()
    token = create_access_token(user_id=user_id, secret=SECRET)
    decoded = decode_access_token(token, secret=SECRET)
    assert decoded == user_id


def test_expired_token_is_rejected() -> None:
    user_id = uuid4()
    # Forge a token with `exp` in the past so we don't depend on sleeps.
    expired_payload = {
        "sub": str(user_id),
        "iat": datetime.now(timezone.utc) - timedelta(minutes=60),
        "exp": datetime.now(timezone.utc) - timedelta(minutes=30),
        "type": "access",
    }
    token = jwt.encode(expired_payload, SECRET, algorithm="HS256")

    with pytest.raises(AuthenticationError):
        decode_access_token(token, secret=SECRET)


def test_tampered_signature_is_rejected() -> None:
    token = create_access_token(user_id=uuid4(), secret=SECRET)

    # Flip a char in the MIDDLE of the signature, not the trailing one.
    # base64url's last 4 chars are redundant (they share padding bits) so
    # flipping the last char can decode to the same bytes ~25% of the time
    # and the test would be flaky. Mid-string chars are full 6 bits each.
    parts = token.split(".")
    sig = parts[2]
    mid = len(sig) // 2
    bad_sig = sig[:mid] + ("a" if sig[mid] != "a" else "b") + sig[mid + 1 :]
    tampered = ".".join([parts[0], parts[1], bad_sig])

    with pytest.raises(AuthenticationError):
        decode_access_token(tampered, secret=SECRET)


def test_wrong_secret_is_rejected() -> None:
    token = create_access_token(user_id=uuid4(), secret=SECRET)
    with pytest.raises(AuthenticationError):
        decode_access_token(token, secret="different-secret-" + "y" * 48)


def test_missing_sub_is_rejected() -> None:
    # `require=["exp", "sub"]` in decode_access_token covers this.
    payload = {
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
    }
    token = jwt.encode(payload, SECRET, algorithm="HS256")

    with pytest.raises(AuthenticationError):
        decode_access_token(token, secret=SECRET)


def test_bad_sub_format_is_rejected() -> None:
    payload = {
        "sub": "not-a-uuid",
        "iat": datetime.now(timezone.utc),
        "exp": datetime.now(timezone.utc) + timedelta(minutes=5),
    }
    token = jwt.encode(payload, SECRET, algorithm="HS256")

    with pytest.raises(AuthenticationError):
        decode_access_token(token, secret=SECRET)


def test_token_carries_user_id_in_sub() -> None:
    """Regression test for the spec: 'JWTs include a user ID'."""
    user_id = UUID("12345678-1234-5678-1234-567812345678")
    token = create_access_token(user_id=user_id, secret=SECRET)
    payload = jwt.decode(token, SECRET, algorithms=["HS256"])
    assert payload["sub"] == str(user_id)
    assert payload["type"] == "access"
    assert "exp" in payload

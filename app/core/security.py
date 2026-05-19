"""Security primitives — password hashing and JWT tokens.

Pure functions live here, per CLAUDE.md §2: `app/core/` is global
plumbing only. No DB, no HTTP, no LLM. The auth service composes these
with the user repository.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from uuid import UUID

import bcrypt
import jwt

from app.core.exceptions import AuthenticationError


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def hash_password(plain: str) -> str:
    """Hash a plaintext password with a fresh bcrypt salt."""
    return bcrypt.hashpw(plain.encode("utf-8"), bcrypt.gensalt()).decode("utf-8")


def verify_password(plain: str, hashed: str) -> bool:
    """Constant-time password check. Returns False on any decode error."""
    try:
        return bcrypt.checkpw(plain.encode("utf-8"), hashed.encode("utf-8"))
    except ValueError:
        # Malformed hash — treat as a failed verification, not a crash.
        return False


# ---------------------------------------------------------------------------
# JWT
# ---------------------------------------------------------------------------

def create_access_token(
    *,
    user_id: UUID,
    secret: str,
    algorithm: str = "HS256",
    ttl_minutes: int = 30,
) -> str:
    """Issue a short-lived access token. `sub` carries the user UUID."""
    now = datetime.now(timezone.utc)
    payload: dict[str, object] = {
        "sub": str(user_id),
        "iat": now,
        "exp": now + timedelta(minutes=ttl_minutes),
        "type": "access",
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def decode_access_token(
    token: str,
    *,
    secret: str,
    algorithm: str = "HS256",
) -> UUID:
    """Validate an access token and return the user id.

    Translates every JWT failure mode (expired, tampered signature,
    wrong algorithm, malformed payload, bad `sub`) into a single
    `AuthenticationError`. Callers never see PyJWT's internal types.
    """
    try:
        payload = jwt.decode(
            token,
            secret,
            algorithms=[algorithm],
            options={"require": ["exp", "sub"]},
        )
    except jwt.ExpiredSignatureError as exc:
        raise AuthenticationError("Token expired.") from exc
    except jwt.InvalidTokenError as exc:
        raise AuthenticationError("Invalid token.") from exc

    sub = payload.get("sub")
    if not isinstance(sub, str):
        raise AuthenticationError("Invalid token.")
    try:
        return UUID(sub)
    except ValueError as exc:
        raise AuthenticationError("Invalid token.") from exc

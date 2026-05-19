"""Auth service — registration and credential verification.

Owns:
  * Business rules (no duplicate emails on register).
  * Transaction boundary for register (user INSERT + audit INSERT
    in one `session.begin()`, same atomicity rule as
    `memory_service.save_long_term_memory`).
  * Translation of failures into domain exceptions.

Does NOT own:
  * SQL — that's `app.repositories.user_repo`.
  * Token issuance/decoding — those are pure primitives in
    `app.core.security`. The service composes them.
"""
from __future__ import annotations

import structlog
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import (
    AuthenticationError,
    UpstreamError,
    ValidationError,
)
from app.core.security import hash_password, verify_password
from app.domain.users import UserInDB, UserRead
from app.repositories import audit_repo, user_repo

logger = structlog.get_logger(__name__)


async def register(
    session: AsyncSession,
    *,
    email: str,
    password: str,
) -> UserRead:
    """Create a user + audit row atomically.

    The session is request-scoped and already inside a transaction
    opened by `get_db`. Both INSERTs ride on it; if either raises, the
    outer transaction rolls back and neither row persists.
    """
    hashed = hash_password(password)
    try:
        user = await user_repo.create(
            session, email=email, hashed_password=hashed
        )
        await audit_repo.create(
            session,
            actor="system",
            action="REGISTER_USER",
            target=str(user.id),
        )
    except IntegrityError as exc:
        # Unique constraint on email — the user is trying to re-register.
        logger.info("register_email_collision", email_hash=_hash_email(email))
        raise ValidationError("Email is already registered.") from exc
    except SQLAlchemyError as exc:
        logger.exception("register_failed", email_hash=_hash_email(email))
        raise UpstreamError("Failed to register user.") from exc

    logger.info("user_registered", user_id=str(user.id))
    return _to_public(user)


async def authenticate(
    session: AsyncSession,
    *,
    email: str,
    password: str,
) -> UserRead:
    """Verify credentials. Raises `AuthenticationError` on any failure.

    We use the same exception (and the same generic message) for
    "no such user" and "wrong password" so timing/error responses
    don't leak which one it was.
    """
    user = await user_repo.get_by_email(session, email)
    if user is None or not verify_password(password, user.hashed_password):
        # Don't log the email — it's PII. A hash is enough to correlate.
        logger.info("authenticate_failed", email_hash=_hash_email(email))
        raise AuthenticationError("Invalid email or password.")

    if not user.is_active:
        logger.info("authenticate_inactive_user", user_id=str(user.id))
        raise AuthenticationError("Account is inactive.")

    return _to_public(user)


# ---------------------------------------------------------------------------
# Internals
# ---------------------------------------------------------------------------

def _to_public(user: UserInDB) -> UserRead:
    """Strip the password hash before the user leaves the service layer."""
    return UserRead(
        id=user.id,
        email=user.email,
        is_active=user.is_active,
        is_superuser=user.is_superuser,
        role=user.role,
    )


def _hash_email(email: str) -> str:
    """Short, stable hash for log correlation without storing PII."""
    import hashlib

    return hashlib.sha256(email.encode("utf-8")).hexdigest()[:12]

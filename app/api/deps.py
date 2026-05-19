"""Shared FastAPI dependencies — auth and friends.

`get_current_user` is the canonical "who is making this request" hook.
Every endpoint that needs an authenticated principal should depend on
it; do not parse `Authorization` headers ad-hoc anywhere else.
"""
from __future__ import annotations

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.exceptions import AuthenticationError
from app.core.security import decode_access_token
from app.db.session import get_db
from app.domain.users import UserRead
from app.repositories import user_repo

_bearer_scheme = HTTPBearer(auto_error=True)


async def get_current_user(
    request: Request,
    credentials: HTTPAuthorizationCredentials = Depends(_bearer_scheme),
    session: AsyncSession = Depends(get_db),
) -> UserRead:
    """Validate the bearer JWT and load the active user.

    The signing secret is read from `request.app.state.jwt_secret`,
    which the FastAPI lifespan populated from Vault (with an env-var
    fallback in dev).
    """
    settings = get_settings()
    secret = getattr(request.app.state, "jwt_secret", None)
    if not secret:
        # Misconfiguration — bail loudly. We refuse to authenticate
        # against a missing secret, ever.
        raise AuthenticationError("Auth not configured on this server.")

    user_id = decode_access_token(
        credentials.credentials,
        secret=secret,
        algorithm=settings.jwt_algorithm,
    )

    user = await user_repo.get_by_id(session, user_id)
    if user is None or not user.is_active:
        raise AuthenticationError("User not found or inactive.")

    return UserRead(
        id=user.id,
        email=user.email,
        is_active=user.is_active,
        is_superuser=user.is_superuser,
        role=user.role,
    )

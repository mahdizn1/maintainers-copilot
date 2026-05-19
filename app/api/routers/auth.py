"""Authentication HTTP endpoints.

Endpoints are thin: parse JSON → call `auth_service` → return the
domain shape. The JWT secret lives on `app.state.jwt_secret`; the
lifespan loaded it from Vault (with an env-var fallback in dev).
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.core.config import get_settings
from app.core.exceptions import AuthenticationError
from app.core.security import create_access_token
from app.db.session import get_db
from app.domain.auth import LoginRequest, RegisterRequest, Token
from app.domain.users import UserRead
from app.services import auth_service

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post(
    "/register",
    response_model=UserRead,
    status_code=status.HTTP_201_CREATED,
)
async def register(
    payload: RegisterRequest,
    session: AsyncSession = Depends(get_db),
) -> UserRead:
    return await auth_service.register(
        session, email=payload.email, password=payload.password
    )


@router.post("/login", response_model=Token)
async def login(
    payload: LoginRequest,
    request: Request,
    session: AsyncSession = Depends(get_db),
) -> Token:
    user = await auth_service.authenticate(
        session, email=payload.email, password=payload.password
    )

    settings = get_settings()
    secret = getattr(request.app.state, "jwt_secret", None)
    if not secret:
        raise AuthenticationError("Auth not configured on this server.")

    token = create_access_token(
        user_id=user.id,
        secret=secret,
        algorithm=settings.jwt_algorithm,
        ttl_minutes=settings.jwt_access_token_ttl_minutes,
    )
    return Token(
        access_token=token,
        expires_in=settings.jwt_access_token_ttl_minutes * 60,
    )


@router.get("/me", response_model=UserRead)
async def me(current_user: UserRead = Depends(get_current_user)) -> UserRead:
    """Cheap endpoint for the widget/chatbot to fetch their own profile."""
    return current_user

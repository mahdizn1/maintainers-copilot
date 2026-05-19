"""User domain schemas (FastAPI-Users compatible)."""
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, EmailStr, Field

from app.domain.enums import UserRole


class UserRead(BaseModel):
    """User payload returned to clients."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    email: EmailStr
    is_active: bool
    is_superuser: bool
    role: UserRole


class UserCreate(BaseModel):
    """Payload for user registration."""

    email: EmailStr
    password: str = Field(..., min_length=8)
    role: UserRole = UserRole.USER


class UserInDB(UserRead):
    """Internal shape used by the auth flow only.

    Carries `hashed_password` because the auth service needs it to
    verify credentials. NEVER return this directly from an HTTP
    endpoint — convert to `UserRead` first.
    """

    hashed_password: str

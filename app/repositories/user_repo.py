"""SQL for the `users` table.

Repository contract: returns domain models, never ORM rows. Auth flows
need the password hash to verify credentials, so this repo returns
`UserInDB` (which extends `UserRead` with `hashed_password`); the
service is responsible for converting to `UserRead` before anything
leaves the layer.
"""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import User
from app.domain.users import UserInDB


async def get_by_email(session: AsyncSession, email: str) -> UserInDB | None:
    stmt = select(User).where(User.email == email)
    result = await session.execute(stmt)
    row = result.scalar_one_or_none()
    return UserInDB.model_validate(row) if row is not None else None


async def get_by_id(session: AsyncSession, user_id: UUID) -> UserInDB | None:
    stmt = select(User).where(User.id == user_id)
    result = await session.execute(stmt)
    row = result.scalar_one_or_none()
    return UserInDB.model_validate(row) if row is not None else None


async def create(
    session: AsyncSession,
    *,
    email: str,
    hashed_password: str,
    role: str = "user",
    is_superuser: bool = False,
) -> UserInDB:
    """INSERT a user and flush so the generated UUID is available.

    Does NOT commit — the caller's `async with session.begin():`
    provides the transaction boundary (service-owned, per CLAUDE.md §2).
    """
    row = User(
        email=email,
        hashed_password=hashed_password,
        is_active=True,
        is_superuser=is_superuser,
        role=role,
    )
    session.add(row)
    await session.flush()
    return UserInDB.model_validate(row)

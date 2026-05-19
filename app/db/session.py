"""SQLAlchemy async engine, session factory, and FastAPI dependency.

The DB URL is pulled from `app.core.config.Settings`, which in production
is populated from Vault and in dev from `.env`. We never read the DSN
from `os.environ` directly here.
"""
from __future__ import annotations

from typing import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.core.config import get_settings

_settings = get_settings()

engine = create_async_engine(
    _settings.postgres_dsn,
    echo=False,
    pool_pre_ping=True,
    pool_size=10,
    max_overflow=20,
)

async_session_factory: async_sessionmaker[AsyncSession] = async_sessionmaker(
    bind=engine,
    class_=AsyncSession,
    expire_on_commit=False,
    autoflush=False,
)


async def get_db() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency. Yields a request-scoped session inside a transaction.

    One transaction per HTTP request. On clean return, it commits; on any
    raised exception, it rolls back. Services and repositories must NOT
    call `session.begin()` themselves — that would attempt to nest a
    second transaction on the same session and raise InvalidRequestError.

    For fine-grained atomicity within a request (e.g. "this audit row
    must roll back if its companion fails"), use `session.begin_nested()`
    inside the service.
    """
    async with async_session_factory() as session:
        async with session.begin():
            yield session

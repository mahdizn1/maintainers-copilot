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
    """FastAPI dependency. Yields a session; the caller owns the transaction.

    Repositories never commit — services wrap multi-step work in
    `async with session.begin():` and own the transaction boundary.
    """
    async with async_session_factory() as session:
        try:
            yield session
        finally:
            await session.close()

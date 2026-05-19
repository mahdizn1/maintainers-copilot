"""Redis async connector.

A single `RedisClient` instance is created at FastAPI startup and reused for
the lifetime of the process — `redis.asyncio.Redis` is safe to share across
coroutines and uses an internal connection pool.
"""
from __future__ import annotations

import structlog
from redis import asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import Settings, get_settings
from app.core.exceptions import UpstreamError

logger = structlog.get_logger(__name__)


class RedisClient:
    """Connection-pool-backed async Redis client."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._client: aioredis.Redis = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            health_check_interval=30,
        )

    @property
    def client(self) -> aioredis.Redis:
        return self._client

    async def ping(self) -> bool:
        try:
            return await self._client.ping()
        except RedisError:
            logger.exception("redis_ping_failed")
            return False

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except RedisError as exc:
            logger.exception("redis_close_failed")
            raise UpstreamError("Redis shutdown error") from exc


# ---------------------------------------------------------------------------
# Process-wide singleton — easier to inject as a FastAPI dependency than the
# wrapper class above when you only need the raw `redis.asyncio.Redis`.
# ---------------------------------------------------------------------------

_client_singleton: aioredis.Redis | None = None


def get_redis_client() -> aioredis.Redis:
    """Return the process-wide `redis.asyncio.Redis` instance.

    `redis.asyncio.Redis` maintains an internal connection pool and is safe
    to share across coroutines, so one instance per process is correct.
    The DSN comes from `Settings.redis_url`, which in prod is populated
    from Vault and in dev from `.env`.
    """
    global _client_singleton
    if _client_singleton is None:
        settings = get_settings()
        _client_singleton = aioredis.from_url(
            settings.redis_url,
            encoding="utf-8",
            decode_responses=True,
            health_check_interval=30,
        )
    return _client_singleton


async def close_redis_client() -> None:
    """Call from FastAPI lifespan shutdown."""
    global _client_singleton
    if _client_singleton is not None:
        try:
            await _client_singleton.aclose()
        except RedisError:
            logger.exception("redis_close_failed_during_shutdown")
        finally:
            _client_singleton = None

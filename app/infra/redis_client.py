"""Redis async connector.

A single `RedisClient` instance is created at FastAPI startup and reused for
the lifetime of the process — `redis.asyncio.Redis` is safe to share across
coroutines and uses an internal connection pool.
"""
from __future__ import annotations

import logging

from redis import asyncio as aioredis
from redis.exceptions import RedisError

from app.core.config import Settings
from app.core.exceptions import UpstreamError

logger = logging.getLogger(__name__)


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
            logger.exception("Redis ping failed")
            return False

    async def close(self) -> None:
        try:
            await self._client.aclose()
        except RedisError as exc:
            logger.exception("Redis close failed")
            raise UpstreamError("Redis shutdown error") from exc

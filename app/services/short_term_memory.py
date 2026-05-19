"""Short-term conversation memory — lives entirely in Redis.

Architectural rules being enforced here:
  * Short-term state never touches Postgres.
  * Every write sets an explicit TTL (no implicit forever-keys).
  * Keys are **namespaced by user_id** so one user's conversation_id
    collisions can never reveal another user's history. The contract:
    `chat:{user_id}:{conversation_id}`.
  * The LLM does NOT call a tool to write here. The chat_service writes
    the user/assistant turns automatically after each interaction.
  * Whatever goes in and out is validated against the `Message` domain
    model so a malformed history can't be loaded into the LLM's context.
"""
from __future__ import annotations

import json
from uuid import UUID

import structlog
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.core.exceptions import UpstreamError
from app.domain.chat import Message

logger = structlog.get_logger(__name__)

# 4 hours — a typical maintainer "triage session". After this window the
# context is stale anyway; better to start fresh than to feed a 6h-old
# half-remembered tangent back to the LLM.
CONVERSATION_TTL_SECONDS: int = 14_400


def _key(user_id: UUID, conversation_id: str) -> str:
    """Per-user Redis key. Two users with the same conversation_id never collide."""
    return f"chat:{user_id}:{conversation_id}"


class ShortTermMemoryManager:
    """Read/append conversation history in Redis with explicit TTLs."""

    def __init__(self, redis: Redis) -> None:
        self._redis = redis

    async def get_history(
        self, user_id: UUID, conversation_id: str
    ) -> list[dict]:
        """Return the conversation history as a list of dicts.

        Returns `[]` when the conversation does not exist yet.
        Every entry is validated against `Message` before being returned;
        anything that doesn't validate is dropped with a warning so a
        single bad row can't poison the whole context.
        """
        try:
            raw = await self._redis.get(_key(user_id, conversation_id))
        except RedisError as exc:
            logger.exception(
                "redis_get_failed",
                conversation_id=conversation_id,
                user_id=str(user_id),
            )
            raise UpstreamError("Redis read failed") from exc

        if raw is None:
            return []

        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            logger.exception(
                "conversation_json_corrupt",
                conversation_id=conversation_id,
                user_id=str(user_id),
            )
            return []

        return list(self._validate_iter(data))

    async def append_messages(
        self,
        user_id: UUID,
        conversation_id: str,
        messages: list[dict],
    ) -> list[dict]:
        """Append `messages` to the conversation; refresh the TTL on every write.

        Returns the full updated history so callers don't have to issue a
        second GET. The TTL is set on every write — there is no "set once
        and forget" mode, by design.
        """
        new_validated = [Message.model_validate(m).model_dump() for m in messages]

        history = await self.get_history(user_id, conversation_id)
        history.extend(new_validated)

        try:
            await self._redis.set(
                _key(user_id, conversation_id),
                json.dumps(history),
                ex=CONVERSATION_TTL_SECONDS,
            )
        except RedisError as exc:
            logger.exception(
                "redis_set_failed",
                conversation_id=conversation_id,
                user_id=str(user_id),
            )
            raise UpstreamError("Redis write failed") from exc

        return history

    async def clear(self, user_id: UUID, conversation_id: str) -> None:
        """Drop the conversation entirely. Used on logout / user request."""
        try:
            await self._redis.delete(_key(user_id, conversation_id))
        except RedisError as exc:
            logger.exception(
                "redis_del_failed",
                conversation_id=conversation_id,
                user_id=str(user_id),
            )
            raise UpstreamError("Redis delete failed") from exc

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _validate_iter(data: object):
        """Yield each entry as a validated, normalized dict.

        Anything that fails validation is logged and skipped — a single
        corrupt entry must not block the rest of the conversation from
        being recalled.
        """
        if not isinstance(data, list):
            logger.warning("conversation_shape_invalid", got=type(data).__name__)
            return
        for entry in data:
            try:
                yield Message.model_validate(entry).model_dump()
            except Exception:
                logger.warning("conversation_entry_dropped", entry=repr(entry))

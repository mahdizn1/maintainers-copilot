"""Long-term memory writes — the `write_memory` LLM tool.

Service layer. Owns:
  * Business logic (compute embedding before the write).
  * The transaction boundary (`async with session.begin()`).
  * Orchestration across repositories (memory_repo + audit_repo).

Does NOT own SQL — that lives in `app.repositories.memory_repo` and
`app.repositories.audit_repo`. The router never reaches into either repo
directly; it goes through this service.

Rules enforced here:
  * Every memory write produces an `audit_logs` row.
  * Both writes happen in the SAME transaction. If either INSERT fails,
    the whole thing rolls back — there must never be a memory row
    without an audit row, or vice versa.
"""
from __future__ import annotations

import random
from uuid import UUID

import structlog
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import UpstreamError
from app.domain.enums import MemoryType
from app.domain.memory import MemoryRead
from app.repositories import audit_repo, memory_repo

logger = structlog.get_logger(__name__)

# Matches `Memory.embedding` Vector(768) in app/db/models.py. If we change
# embedding models we bump this AND ship an Alembic migration.
EMBEDDING_DIM: int = 768


def _compute_embedding(content: str) -> list[float]:
    """Mock embedding. Replace with a real model call when RAG lands.

    Seeded by the content so identical text yields the same vector in
    tests — but pseudo-distributed enough to be a useful stub.
    """
    rng = random.Random(hash(content) & 0xFFFFFFFF)
    return [rng.random() for _ in range(EMBEDDING_DIM)]


async def save_long_term_memory(
    session: AsyncSession,
    user_id: UUID,
    content: str,
    memory_type: MemoryType,
) -> MemoryRead:
    """Persist a memory + audit row atomically.

    Caller passes a session that is NOT already inside a transaction.
    We open one here so the INSERT pair is all-or-nothing.
    """
    embedding = _compute_embedding(content)

    try:
        async with session.begin():
            memory = await memory_repo.create(
                session,
                user_id=user_id,
                memory_type=memory_type,
                content=content,
                embedding=embedding,
            )
            await audit_repo.create(
                session,
                actor="system",
                action="WRITE_MEMORY",
                target=str(memory.id),
            )
            # Commit happens automatically when the `async with` block
            # exits without raising.
    except SQLAlchemyError as exc:
        logger.exception(
            "memory_write_failed",
            user_id=str(user_id),
            memory_type=memory_type.value,
        )
        raise UpstreamError("Failed to write memory") from exc

    logger.info(
        "memory_written",
        memory_id=str(memory.id),
        user_id=str(user_id),
        memory_type=memory_type.value,
    )
    return memory

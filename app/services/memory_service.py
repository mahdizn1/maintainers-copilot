"""Long-term memory writes — the `write_memory` LLM tool.

Rules enforced here:
  * Every memory write produces an `audit_logs` row.
  * Both writes happen in the **same** transaction. If either INSERT
    fails, the whole thing rolls back — there must never be a memory
    row without an audit row, or vice versa.
  * Embeddings are mocked for now (768-dim list of floats). The real
    embedding call lands when the RAG service is wired up; this module
    only changes the `_compute_embedding` helper at that point.
"""
from __future__ import annotations

import logging
import random
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import UpstreamError
from app.db.models import AuditLog, Memory
from app.domain.enums import MemoryType

logger = logging.getLogger(__name__)

# Matches `Memory.embedding` Vector(768) in app/db/models.py. If we change
# embedding models we bump this AND ship an Alembic migration.
EMBEDDING_DIM: int = 768


def _compute_embedding(content: str) -> list[float]:
    """Mock embedding. Replace with a real model call when RAG lands.

    Returning random floats (rather than zeros) makes downstream KNN tests
    look at least vaguely plausible.
    """
    # Seeded by the content so the same text always yields the same vector
    # in tests — but still pseudo-distributed enough to be a useful stub.
    rng = random.Random(hash(content) & 0xFFFFFFFF)
    return [rng.random() for _ in range(EMBEDDING_DIM)]


async def save_long_term_memory(
    session: AsyncSession,
    user_id: UUID,
    content: str,
    memory_type: MemoryType,
) -> Memory:
    """Persist a memory + audit row atomically.

    The caller is expected to pass a fresh session (or one that is not
    already inside a transaction). We open the transaction here so the
    INSERT pair is all-or-nothing.
    """
    embedding = _compute_embedding(content)

    try:
        async with session.begin():
            memory = Memory(
                user_id=user_id,
                memory_type=memory_type.value,
                content=content,
                embedding=embedding,
            )
            session.add(memory)
            # Flush so `memory.id` is populated before we reference it in
            # the audit row. The transaction still spans both writes.
            await session.flush()

            audit = AuditLog(
                actor="system",
                action="WRITE_MEMORY",
                target=str(memory.id),
            )
            session.add(audit)
            # Commit happens at the end of `async with session.begin()`.
    except SQLAlchemyError as exc:
        logger.exception(
            "Failed to persist memory for user=%s memory_type=%s",
            user_id,
            memory_type,
        )
        raise UpstreamError("Failed to write memory") from exc

    logger.info(
        "Wrote memory id=%s user=%s type=%s (with audit row)",
        memory.id,
        user_id,
        memory_type.value,
    )
    return memory

"""SQL for the `memories` table.

Repositories own SQL only:
  * No HTTP errors.
  * No cache invalidation.
  * No commits — the service controls the transaction boundary.
  * Returns domain models, never ORM rows.
"""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Memory
from app.domain.enums import MemoryType
from app.domain.memory import MemoryRead


async def create(
    session: AsyncSession,
    *,
    user_id: UUID,
    memory_type: MemoryType,
    content: str,
    embedding: list[float],
) -> MemoryRead:
    """INSERT a memory row and flush so the generated UUID is available.

    The caller's `async with session.begin()` provides the transaction.
    `flush()` populates `row.id` without committing — exactly what we
    need so the audit row can reference it inside the same transaction.
    """
    row = Memory(
        user_id=user_id,
        memory_type=memory_type.value,
        content=content,
        embedding=embedding,
    )
    session.add(row)
    await session.flush()
    return MemoryRead.model_validate(row)


async def search_by_embedding(
    session: AsyncSession,
    *,
    user_id: UUID,
    query_vec: list[float],
    limit: int = 2,
) -> list[MemoryRead]:
    """Top-`limit` memories for `user_id`, ordered by cosine distance.

    Cosine distance comes from pgvector — `Vector.cosine_distance(...)`
    compiles to the `<=>` operator on the `embedding` column. Lower
    distance = more similar.
    """
    stmt = (
        select(Memory)
        .where(Memory.user_id == user_id)
        .order_by(Memory.embedding.cosine_distance(query_vec))
        .limit(limit)
    )
    result = await session.execute(stmt)
    return [MemoryRead.model_validate(row) for row in result.scalars()]

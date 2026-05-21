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
from app.domain.enums import IssueLabel, MemoryType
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


async def list_by_user(
    session: AsyncSession,
    *,
    user_id: UUID,
    limit: int = 100,
) -> list[MemoryRead]:
    """Every memory belonging to `user_id`, newest first.

    Powers the admin Memory Inspector. Strictly filtered by user_id —
    cross-user listing would be an IDOR; the calling router resolves
    the user via the JWT-validated principal.
    """
    stmt = (
        select(Memory)
        .where(Memory.user_id == user_id)
        .order_by(Memory.created_at.desc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    return [MemoryRead.model_validate(row) for row in result.scalars()]


async def search_by_embedding(
    session: AsyncSession,
    *,
    user_id: UUID,
    query_vec: list[float],
    limit: int = 2,
    issue_label: IssueLabel | None = None,
) -> list[MemoryRead]:
    """Top-`limit` memories for `user_id`, ordered by cosine distance.

    Cosine distance comes from pgvector — `Vector.cosine_distance(...)`
    compiles to the `<=>` operator on the `embedding` column. Lower
    distance = more similar.

    When `issue_label` is provided, the result set is additionally
    filtered to memories whose `label` matches the predicted intent
    (bug / docs / feature / question). The classifier pre-classifies
    the user's message and the chat service passes the label here so a
    "bug" question doesn't surface "docs" memories. Memories with NULL
    label are excluded when a filter is active — that's by design,
    those are pre-label legacy rows.
    """
    stmt = (
        select(Memory)
        .where(Memory.user_id == user_id)
        .order_by(Memory.embedding.cosine_distance(query_vec))
        .limit(limit)
    )
    if issue_label is not None:
        stmt = stmt.where(Memory.label == issue_label.value)
    result = await session.execute(stmt)
    return [MemoryRead.model_validate(row) for row in result.scalars()]

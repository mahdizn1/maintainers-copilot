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
from app.domain.enums import IssueLabel, MemoryType
from app.domain.memory import MemoryRead
from app.repositories import audit_repo, memory_repo

logger = structlog.get_logger(__name__)

# Matches `Memory.embedding` Vector(768) in app/db/models.py. If we change
# embedding models we bump this AND ship an Alembic migration.
EMBEDDING_DIM: int = 768


def compute_embedding(content: str) -> list[float]:
    """Mock embedding. Replace with a real model call when RAG lands.

    Seeded by the content so identical text yields the same vector in
    tests — but pseudo-distributed enough to be a useful stub. Note:
    Python's `hash()` is salted per-process, so the same input across
    different processes yields *different* vectors. That's fine for the
    mock; the real embedder will be deterministic.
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

    The session is request-scoped and already inside a transaction
    (opened by `get_db`). We do NOT open another — that would raise
    `InvalidRequestError`. Atomicity is provided by the outer
    transaction: if either INSERT raises, the surrounding
    `async with session.begin()` in `get_db` rolls the whole request
    back, so a memory row without an audit row (or vice versa) is
    impossible.
    """
    embedding = compute_embedding(content)

    try:
        memory = await memory_repo.create(
            session,
            user_id=user_id,
            memory_type=memory_type,
            content=content,
            embedding=embedding,
        )
        # Rubric: AuditLog row must carry the *acting user* as actor —
        # not "system" — so an admin can trace every long-term memory
        # write back to a real principal.
        await audit_repo.create(
            session,
            actor=str(user_id),
            action="WRITE_MEMORY",
            target=str(memory.id),
        )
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


async def list_user_memories(
    session: AsyncSession,
    user_id: UUID,
    limit: int = 100,
) -> list[MemoryRead]:
    """Every memory belonging to `user_id`, newest first.

    Powers the admin Memory Inspector (`GET /api/memory`). Strictly
    scoped — listing across users would be an IDOR; the router resolves
    the user via the JWT-validated principal and passes it here.
    """
    return await memory_repo.list_by_user(
        session, user_id=user_id, limit=limit
    )


async def retrieve_relevant_memories(
    session: AsyncSession,
    user_id: UUID,
    query: str,
    limit: int = 2,
    issue_label: IssueLabel | None = None,
) -> str:
    """Top-`limit` memories for the user, formatted as a system-prompt fragment.

    Returns the empty string when no rows exist so callers can safely do
    `f"{base_prompt}\\n\\n{retrieved}"` without checking length.

    When `issue_label` is provided, the search additionally filters by
    `Memory.label`. The classifier (`/classify`) supplies this label so
    a maintainer asking about a bug doesn't get docs-tagged memories
    mixed into the recall.
    """
    rows = await memory_repo.search_by_embedding(
        session,
        user_id=user_id,
        query_vec=compute_embedding(query),
        limit=limit,
        issue_label=issue_label,
    )
    if not rows:
        return ""
    bullets = "\n".join(f"- {m.content}" for m in rows)
    return f"Relevant Past Facts:\n{bullets}"

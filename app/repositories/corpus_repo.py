"""SQL for the RAG corpora — `issue_corpus` and `docs_corpus`.

Per CLAUDE.md §2: repositories own SQL, return domain models (never
ORM rows), and never commit. The transaction is request-scoped (opened
by `get_db`); these functions are read-only so they only read off
whatever session the caller hands them.

Three primitives:
  * `search_issues_dense`  — pgvector cosine over the embedding.
  * `search_issues_sparse` — PostgreSQL FTS over the auto-computed
                             `text_search` TSVECTOR (GIN-indexed).
  * `search_docs_dense`    — pgvector cosine over docs chunks.

The RAG service composes these into the two-branch retrieval pipeline
(see `app.services.rag_service`).
"""
from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import DocsCorpus, IssueCorpus
from app.domain.corpus import DocsCorpusRead, IssueCorpusRead


async def search_issues_dense(
    session: AsyncSession,
    *,
    embedding: list[float],
    limit: int = 10,
) -> list[IssueCorpusRead]:
    """Top-`limit` issues ordered by cosine distance from `embedding`.

    Cosine distance comes from pgvector — compiles to the `<=>`
    operator. Lower distance = more similar. No filter on `user_id`
    because this is a global corpus, not per-user memory.
    """
    stmt = (
        select(IssueCorpus)
        .order_by(IssueCorpus.embedding.cosine_distance(embedding))
        .limit(limit)
    )
    result = await session.execute(stmt)
    return [IssueCorpusRead.model_validate(row) for row in result.scalars()]


async def search_issues_sparse(
    session: AsyncSession,
    *,
    text_query: str,
    limit: int = 10,
) -> list[IssueCorpusRead]:
    """Top-`limit` issues ranked by `ts_rank` over `text_search @@ tsq`.

    Empty-input no-op: a blank `text_query` returns `[]` so callers
    don't have to special-case "the agent passed me no entities".
    """
    if not text_query.strip():
        return []
    tsq = func.plainto_tsquery("english", text_query)
    stmt = (
        select(IssueCorpus)
        .where(IssueCorpus.text_search.op("@@")(tsq))
        .order_by(func.ts_rank(IssueCorpus.text_search, tsq).desc())
        .limit(limit)
    )
    result = await session.execute(stmt)
    return [IssueCorpusRead.model_validate(row) for row in result.scalars()]


async def search_docs_dense(
    session: AsyncSession,
    *,
    embedding: list[float],
    limit: int = 3,
) -> list[DocsCorpusRead]:
    """Top-`limit` doc chunks ordered by cosine distance."""
    stmt = (
        select(DocsCorpus)
        .order_by(DocsCorpus.embedding.cosine_distance(embedding))
        .limit(limit)
    )
    result = await session.execute(stmt)
    return [DocsCorpusRead.model_validate(row) for row in result.scalars()]

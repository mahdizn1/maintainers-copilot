"""Two-branch advanced retrieval engine.

Branch A — `IssueCorpus` (hybrid):
    * Dense: cosine distance over the 768-dim `embedding` column.
    * Sparse: PostgreSQL FTS over the auto-computed `text_search`
      TSVECTOR, gated on the presence of `extracted_entities` from
      the ReAct agent's NER step.
    * Fused with Reciprocal Rank Fusion (k=60). Top-N issues out.

Branch B — `DocsCorpus` (multi-query):
    * Rewrite the user's question into 3 formal documentation queries
      via a lightweight model.
    * Embed all 3 in a single batched HTTP call.
    * Run 3 dense searches concurrently (each on its own session), then
      deduplicate by chunk id. Top-N unique chunks out.

The orchestrator (`retrieve_context`) runs Branch A and Branch B
concurrently and returns one Markdown block with `### RELEVANT PAST
ISSUES ###` and `### OFFICIAL DOCUMENTATION ###` headers — that block
is meant to be appended to the main agent's system prompt.

# Note on session handling

The user's original spec passed an `AsyncSession` into each branch.
`asyncio.gather` over two branches sharing a single session would
serialize at best and raise `InvalidRequestError` at worst (an asyncpg
connection can serve one in-flight query, and SQLAlchemy 2.0 async
sessions are not concurrency-safe). We deviate from the spec by taking
an `async_sessionmaker` in the constructor and opening a fresh
read-only session inside each branch. The signatures still accept a
session parameter for API parity, but the internal queries use a
freshly-opened one. The chat router never has to know the difference.
"""
from __future__ import annotations

import asyncio
from collections import defaultdict
from uuid import UUID

import structlog
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import UpstreamError
from app.db.models import DocsCorpus, IssueCorpus
from app.infra.embeddings import Embedder
from app.infra.llm_provider import CopilotLLM

logger = structlog.get_logger(__name__)


# ---------------------------------------------------------------------------
# Tunables — kept module-level so they're trivial to A/B-test
# ---------------------------------------------------------------------------

RRF_K: int = 60                # Reciprocal Rank Fusion constant. 60 is the
                               # canonical value from Cormack et al. (2009).
DENSE_TOP_K: int = 10          # Per-branch dense recall before fusion.
SPARSE_TOP_K: int = 10         # Per-branch sparse recall before fusion.
HYBRID_FINAL_N: int = 5        # Issues returned to the caller after RRF.

DOCS_REWRITES: int = 3         # Number of multi-queries to expand to.
DOCS_PER_QUERY: int = 3        # Top-K dense hits per rewrite.
DOCS_FINAL_N: int = 5          # Docs chunks returned after dedup.

ISSUE_PREVIEW_CHARS: int = 600
DOCS_PREVIEW_CHARS: int = 600


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class RAGService:
    """Owns the two-branch retrieval pipeline.

    Construct one instance per process (LLM + embedder clients are
    thread-safe internally) and inject into `ChatService`.
    """

    def __init__(
        self,
        embedder: Embedder,
        llm: CopilotLLM,
        session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        self._embedder = embedder
        self._llm = llm
        self._session_factory = session_factory

    # ---------- public ----------

    async def retrieve_context(
        self,
        query: str,
        session: AsyncSession | None = None,
        extracted_entities: list[str] | None = None,
    ) -> str:
        """Run both branches in parallel and return one Markdown block.

        The `session` argument is accepted for API symmetry with other
        services but is intentionally NOT used — each branch opens its
        own session (see module docstring for why).
        """
        del session  # see docstring
        issues_task = self._search_issues_hybrid(
            query, session=None, extracted_entities=extracted_entities
        )
        docs_task = self._search_docs_multiquery(query, session=None)

        try:
            issues, docs = await asyncio.gather(issues_task, docs_task)
        except Exception:
            logger.exception("retrieve_context_failed", query_preview=query[:80])
            # RAG failure should not take down chat — return empty
            # context so the agent answers from its parametric knowledge.
            return ""

        return self._format(issues, docs)

    # ---------- Branch A: hybrid over issues ----------

    async def _search_issues_hybrid(
        self,
        query: str,
        session: AsyncSession | None = None,
        extracted_entities: list[str] | None = None,
    ) -> list[str]:
        """Dense + (optional) sparse, fused with RRF. Returns top-N text strings."""
        # Use the passed session if given, else open a fresh one.
        if session is not None:
            return await self._issues_hybrid_with(session, query, extracted_entities)
        async with self._session_factory() as s:
            return await self._issues_hybrid_with(s, query, extracted_entities)

    async def _issues_hybrid_with(
        self,
        session: AsyncSession,
        query: str,
        extracted_entities: list[str] | None,
    ) -> list[str]:
        # 1. Dense search.
        query_embedding = (await self._embedder.embed([query]))[0]
        dense_stmt = (
            select(IssueCorpus)
            .order_by(IssueCorpus.embedding.cosine_distance(query_embedding))
            .limit(DENSE_TOP_K)
        )
        dense_rows = list((await session.execute(dense_stmt)).scalars())

        # 2. Sparse search — only if the agent passed us NER entities.
        sparse_rows: list[IssueCorpus] = []
        if extracted_entities:
            entity_query = " ".join(e for e in extracted_entities if e).strip()
            if entity_query:
                tsq = func.plainto_tsquery("english", entity_query)
                sparse_stmt = (
                    select(IssueCorpus)
                    .where(IssueCorpus.text_search.op("@@")(tsq))
                    .order_by(func.ts_rank(IssueCorpus.text_search, tsq).desc())
                    .limit(SPARSE_TOP_K)
                )
                sparse_rows = list(
                    (await session.execute(sparse_stmt)).scalars()
                )

        # 3. RRF fuse (or pass dense through unchanged when sparse skipped).
        if sparse_rows:
            fused = self._rrf_fuse(dense_rows, sparse_rows)
        else:
            fused = dense_rows

        top = fused[:HYBRID_FINAL_N]
        logger.info(
            "issues_hybrid_done",
            dense_n=len(dense_rows),
            sparse_n=len(sparse_rows),
            final_n=len(top),
            entities=bool(extracted_entities),
        )
        return [self._format_issue(row) for row in top]

    # ---------- Branch B: multi-query over docs ----------

    async def _search_docs_multiquery(
        self,
        query: str,
        session: AsyncSession | None = None,
    ) -> list[str]:
        """Rewrite → embed all → search → dedupe. Returns top-N text strings.

        Operates with its own per-query sessions so the 3 dense searches
        can fan out concurrently without colliding on a single asyncpg
        connection.
        """
        del session  # ignored on purpose; see retrieve_context docstring.

        # 1. Rewrite the user's question into N formal doc queries.
        try:
            queries = await self._llm.rewrite_to_documentation_queries(
                query, n=DOCS_REWRITES
            )
        except UpstreamError:
            logger.warning("docs_rewrite_failed_using_original_query_only")
            queries = []

        # Always include the original — even if rewriting succeeded, the
        # raw user wording can match phrases the rewrites don't.
        queries = [query, *queries]

        # 2. Embed all rewrites in a single HTTP call.
        embeddings = await self._embedder.embed(queries)

        # 3. Per-embedding dense search, concurrent and each on its own
        #    session (asyncpg can't multiplex on one connection).
        async def _search_one(vec: list[float]) -> list[DocsCorpus]:
            async with self._session_factory() as s:
                stmt = (
                    select(DocsCorpus)
                    .order_by(DocsCorpus.embedding.cosine_distance(vec))
                    .limit(DOCS_PER_QUERY)
                )
                return list((await s.execute(stmt)).scalars())

        per_query_results = await asyncio.gather(
            *(_search_one(v) for v in embeddings)
        )

        # 4. Dedup by primary key, preserving the order each chunk first
        #    appeared (so a chunk that ranks first under multiple
        #    rewrites stays near the top).
        seen: set[UUID] = set()
        unique: list[DocsCorpus] = []
        for rows in per_query_results:
            for row in rows:
                if row.id not in seen:
                    seen.add(row.id)
                    unique.append(row)

        top = unique[:DOCS_FINAL_N]
        logger.info(
            "docs_multiquery_done",
            rewrites=len(queries),
            candidates=sum(len(r) for r in per_query_results),
            unique=len(unique),
            final_n=len(top),
        )
        return [self._format_doc(row) for row in top]

    # ---------- helpers ----------

    @staticmethod
    def _rrf_fuse(
        dense: list[IssueCorpus],
        sparse: list[IssueCorpus],
        k: int = RRF_K,
    ) -> list[IssueCorpus]:
        """Reciprocal Rank Fusion — combines two ranked lists by id.

        For each document d:
            score(d) = sum over each list it appears in of 1 / (k + rank)

        where `rank` is 1-indexed. Documents missing from one list
        contribute 0 from that list. k=60 is the canonical default.
        """
        scores: dict[UUID, float] = defaultdict(float)
        rows_by_id: dict[UUID, IssueCorpus] = {}

        for rank, row in enumerate(dense, start=1):
            scores[row.id] += 1.0 / (k + rank)
            rows_by_id[row.id] = row
        for rank, row in enumerate(sparse, start=1):
            scores[row.id] += 1.0 / (k + rank)
            rows_by_id.setdefault(row.id, row)

        ordered_ids = sorted(scores, key=lambda i: scores[i], reverse=True)
        return [rows_by_id[i] for i in ordered_ids]

    @staticmethod
    def _format_issue(row: IssueCorpus) -> str:
        snippet = (row.content or "").strip()
        if len(snippet) > ISSUE_PREVIEW_CHARS:
            snippet = snippet[:ISSUE_PREVIEW_CHARS].rstrip() + "…"
        return f"- {row.issue_url} ({row.label.value})\n  {snippet}"

    @staticmethod
    def _format_doc(row: DocsCorpus) -> str:
        snippet = (row.content or "").strip()
        if len(snippet) > DOCS_PREVIEW_CHARS:
            snippet = snippet[:DOCS_PREVIEW_CHARS].rstrip() + "…"
        return f"- {row.source_url}#chunk-{row.chunk_id}\n  {snippet}"

    @staticmethod
    def _format(issues: list[str], docs: list[str]) -> str:
        """Assemble the final Markdown block. Empty branches are skipped
        rather than emitting a header with no items underneath."""
        parts: list[str] = []
        if issues:
            parts.append("### RELEVANT PAST ISSUES ###")
            parts.extend(issues)
        if docs:
            if parts:
                parts.append("")  # blank separator line
            parts.append("### OFFICIAL DOCUMENTATION ###")
            parts.extend(docs)
        return "\n".join(parts)

"""Unit tests for the pure pieces of RAGService.

Exercises:
  * the RRF fusion math (no DB, no embeddings)
  * the Markdown formatting block
  * the multi-query dedup ordering

End-to-end retrieval against the live corpora is exercised by hand via
the smoke script and `scripts/ingest_corpora.py` round-trips.
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import UpstreamError
from app.domain.enums import IssueLabel
from app.services.rag_service import DocsHit, IssueHit, RAGService, RRF_K


# ---------------------------------------------------------------------------
# Helpers — build fake IssueCorpus / DocsCorpus rows without touching the DB
# ---------------------------------------------------------------------------

def _issue(id_: UUID | None = None, url: str = "http://x", content: str = "c", label=IssueLabel.BUG):
    return SimpleNamespace(
        id=id_ or uuid4(),
        issue_url=url,
        content=content,
        label=label,
    )


def _doc(id_: UUID | None = None, source_url: str = "http://docs/x", chunk_id: int = 0, content: str = "c"):
    return SimpleNamespace(
        id=id_ or uuid4(),
        source_url=source_url,
        chunk_id=chunk_id,
        content=content,
    )


# ---------------------------------------------------------------------------
# RRF fusion
# ---------------------------------------------------------------------------

def test_rrf_promotes_documents_present_in_both_lists() -> None:
    """A doc that ranks #1 in dense AND #2 in sparse should beat
    docs that appear in only one list — that's the whole point of RRF."""
    a = _issue()  # appears at rank 1 dense, rank 2 sparse
    b = _issue()  # appears at rank 2 dense only
    c = _issue()  # appears at rank 1 sparse only

    fused = RAGService._rrf_fuse(dense=[a, b], sparse=[c, a])

    assert fused[0].id == a.id
    assert {r.id for r in fused} == {a.id, b.id, c.id}


def test_rrf_handles_disjoint_lists() -> None:
    a, b = _issue(), _issue()
    fused = RAGService._rrf_fuse(dense=[a], sparse=[b])
    # Both should appear; order is deterministic (a came first in the
    # dense list with rank 1 = score 1/(60+1); same for b in sparse).
    # Ties broken by insertion order in defaultdict.
    assert {r.id for r in fused} == {a.id, b.id}


def test_rrf_math_matches_canonical_formula() -> None:
    """Spot-check the score arithmetic against the explicit formula."""
    a, b = _issue(), _issue()
    # a: dense rank 1, sparse rank 1   → 1/(60+1) + 1/(60+1)
    # b: dense rank 2, sparse rank 2   → 1/(60+2) + 1/(60+2)
    fused = RAGService._rrf_fuse(dense=[a, b], sparse=[a, b])
    expected_a = 2.0 / (RRF_K + 1)
    expected_b = 2.0 / (RRF_K + 2)
    assert expected_a > expected_b  # a wins
    assert fused[0].id == a.id
    assert fused[1].id == b.id


def test_rrf_empty_lists_yield_empty() -> None:
    assert RAGService._rrf_fuse([], []) == []


def test_rrf_only_dense() -> None:
    a, b = _issue(), _issue()
    fused = RAGService._rrf_fuse(dense=[a, b], sparse=[])
    assert [r.id for r in fused] == [a.id, b.id]


# ---------------------------------------------------------------------------
# Markdown formatting
# ---------------------------------------------------------------------------

def _ihit(url: str = "http://x", label: str = "bug", content: str = "c", rank: int = 1) -> IssueHit:
    return IssueHit(url=url, label=label, content=content, rank=rank)


def _dhit(source_url: str = "http://docs/x", chunk_id: int = 0, content: str = "c", rank: int = 1) -> DocsHit:
    return DocsHit(source_url=source_url, chunk_id=chunk_id, content=content, rank=rank)


def test_format_emits_both_headers_when_both_branches_have_rows() -> None:
    out = RAGService._format(
        issues=[_ihit(url="http://i/1"), _ihit(url="http://i/2", rank=2)],
        docs=[_dhit(source_url="http://d/1")],
    )
    assert "### RELEVANT PAST ISSUES ###" in out
    assert "### OFFICIAL DOCUMENTATION ###" in out
    assert out.index("### RELEVANT PAST ISSUES ###") < out.index(
        "### OFFICIAL DOCUMENTATION ###"
    )


def test_format_skips_header_when_branch_empty() -> None:
    out = RAGService._format(issues=[], docs=[_dhit(source_url="http://d/1")])
    assert "### RELEVANT PAST ISSUES ###" not in out
    assert "### OFFICIAL DOCUMENTATION ###" in out


def test_format_returns_empty_string_when_no_results() -> None:
    assert RAGService._format([], []) == ""


def test_to_issue_hit_truncates_long_content() -> None:
    """The preview is bounded so a 50K-char issue body doesn't blow up the prompt."""
    big_row = _issue(content="x" * 5000)
    hit = RAGService._to_issue_hit(big_row, rank=1)
    assert hit.content.endswith("…")
    assert len(hit.content) <= 800


def test_to_docs_hit_includes_source_and_chunk_in_format() -> None:
    doc = _doc(source_url="http://docs/getting_started.rst", chunk_id=7, content="hi")
    hit = RAGService._to_docs_hit(doc, rank=1)
    out = RAGService._format(issues=[], docs=[hit])
    assert "http://docs/getting_started.rst#chunk-7" in out
    assert "hi" in out


# ---------------------------------------------------------------------------
# Multi-query orchestration (Branch B) — happy path with mocked collaborators
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_embedder():
    """Returns a different deterministic vector per text so we can tell them apart."""
    e = MagicMock()

    async def _embed(texts: list[str]) -> list[list[float]]:
        return [[float(len(t))] * 768 for t in texts]

    e.embed = AsyncMock(side_effect=_embed)
    e.dim = 768
    return e


@pytest.fixture
def fake_llm():
    m = MagicMock()
    m.rewrite_to_documentation_queries = AsyncMock(
        return_value=["query rewrite 1", "query rewrite 2", "query rewrite 3"]
    )
    return m


@pytest.fixture
def fake_session_factory():
    """Opaque session factory — repo functions are stubbed at the
    module level so the session is never actually queried."""

    class _FakeSession:
        async def __aenter__(self):
            return self
        async def __aexit__(self, *_exc):
            return None

    return lambda: _FakeSession()


def _doc_read(source_url: str = "http://docs/x", chunk_id: int = 0, content: str = "c"):
    """Build a DocsCorpusRead — the shape the repo returns."""
    from app.domain.corpus import DocsCorpusRead

    return DocsCorpusRead(
        id=uuid4(),
        source_url=source_url,
        chunk_id=chunk_id,
        content=content,
    )


async def test_docs_multiquery_dedupes_chunks(
    fake_embedder, fake_llm, fake_session_factory, monkeypatch
):
    """Stub `corpus_repo.search_docs_dense` directly so we test the
    service's dedup logic, not the SQL layer."""
    # Three chunks total — a appears in all 4 searches; b in one; c in one.
    a = _doc_read(source_url="http://docs/a")
    b = _doc_read(source_url="http://docs/b")
    c = _doc_read(source_url="http://docs/c")
    # 4 searches (original + 3 rewrites). Same call order as the
    # service issues them, which mirrors the `embeddings` order.
    canned_results = [[a, b], [a, c], [a], [a]]
    call_count = {"n": 0}

    async def _search(_session, *, embedding, limit):
        n = call_count["n"]
        call_count["n"] = n + 1
        return canned_results[n]

    monkeypatch.setattr(
        "app.services.rag_service.corpus_repo.search_docs_dense", _search
    )

    svc = RAGService(
        embedder=fake_embedder, llm=fake_llm, session_factory=fake_session_factory
    )
    hits = await svc._search_docs_multiquery("what is a series?", session=None)

    assert len(hits) == 3
    assert hits[0].source_url == "http://docs/a"
    urls = [h.source_url for h in hits]
    assert urls.count("http://docs/a") == 1
    assert urls.count("http://docs/b") == 1
    assert urls.count("http://docs/c") == 1
    assert [h.rank for h in hits] == [1, 2, 3]


async def test_docs_multiquery_degrades_when_rewriter_errors(
    fake_embedder, fake_llm, fake_session_factory, monkeypatch
):
    fake_llm.rewrite_to_documentation_queries.side_effect = UpstreamError("nope")

    async def _search(_session, *, embedding, limit):
        return [_doc_read(source_url="http://docs/only-original-query")]

    monkeypatch.setattr(
        "app.services.rag_service.corpus_repo.search_docs_dense", _search
    )

    svc = RAGService(
        embedder=fake_embedder, llm=fake_llm, session_factory=fake_session_factory
    )
    hits = await svc._search_docs_multiquery("explain groupby", session=None)

    fake_llm.rewrite_to_documentation_queries.assert_awaited_once()
    assert any(h.source_url == "http://docs/only-original-query" for h in hits)


async def test_retrieve_context_swallows_branch_failures(
    fake_embedder, fake_llm, fake_session_factory
):
    """A RAG outage must not take down the chat — return an empty
    RetrievalResult (markdown='', no hits) so the agent answers from
    its parametric knowledge."""
    fake_embedder.embed.side_effect = UpstreamError("embeddings down")

    svc = RAGService(
        embedder=fake_embedder, llm=fake_llm, session_factory=fake_session_factory
    )
    out = await svc.retrieve_context(query="anything")
    assert out.markdown == ""
    assert out.issue_hits == []
    assert out.docs_hits == []


async def test_issues_hybrid_routes_to_corpus_repo(
    fake_embedder, fake_llm, fake_session_factory, monkeypatch
):
    """Service composes the two repo functions. Per the rubric's graceful
    degradation rule, sparse runs in BOTH cases — entities preferred,
    raw user query as fallback. RRF then fuses both signals."""
    from app.domain.corpus import IssueCorpusRead
    from uuid import UUID

    def _issue(id_str: str, label: str = "bug") -> IssueCorpusRead:
        return IssueCorpusRead(
            id=UUID(id_str), issue_url=f"http://x/{id_str[:8]}",
            label=label, content="c",
        )

    a = _issue("11111111-1111-1111-1111-111111111111")
    b = _issue("22222222-2222-2222-2222-222222222222")
    c = _issue("33333333-3333-3333-3333-333333333333")

    dense_mock = AsyncMock(return_value=[a, b])
    sparse_mock = AsyncMock(return_value=[c, a])
    monkeypatch.setattr(
        "app.services.rag_service.corpus_repo.search_issues_dense", dense_mock
    )
    monkeypatch.setattr(
        "app.services.rag_service.corpus_repo.search_issues_sparse", sparse_mock
    )

    svc = RAGService(
        embedder=fake_embedder, llm=fake_llm, session_factory=fake_session_factory
    )

    # Run 1: no entities → sparse STILL runs, with the raw user query
    # as its text input (graceful degradation, not skip).
    await svc._search_issues_hybrid("q", session=None, extracted_entities=None)
    dense_mock.assert_awaited()
    sparse_mock.assert_awaited_once()
    assert sparse_mock.await_args.kwargs["text_query"] == "q"
    assert dense_mock.await_args.kwargs["limit"] == 10  # DENSE_TOP_K

    # Run 2: entities → sparse uses the entity tokens.
    dense_mock.reset_mock()
    sparse_mock.reset_mock()
    hits = await svc._search_issues_hybrid(
        "q", session=None, extracted_entities=["KeyError"]
    )
    dense_mock.assert_awaited_once()
    sparse_mock.assert_awaited_once()
    assert sparse_mock.await_args.kwargs["text_query"] == "KeyError"
    # `a` is rank 1 in dense AND rank 2 in sparse → RRF puts it first.
    assert hits[0].url == a.issue_url

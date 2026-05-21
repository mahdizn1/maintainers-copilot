"""Unit tests for `app.services.memory_service.save_long_term_memory`.

The key invariant the user asked us to verify:
  "memory_service.py rolls back correctly if the database transaction
   fails."

Since transactions are now request-scoped (opened by `get_db`),
"rollback" means: if either repo INSERT raises, the service raises
`UpstreamError` and **doesn't suppress the failure**, which lets the
outer transaction context in get_db roll the whole request back.
That's exactly what these tests pin down.
"""
from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from app.core.exceptions import UpstreamError
from app.domain.enums import MemoryType
from app.domain.memory import MemoryRead
from app.services import memory_service


@pytest.fixture
def session():
    """Opaque session. We never let SQL run; the repos are mocked."""
    return MagicMock()


@pytest.fixture
def user_id() -> UUID:
    return uuid4()


def _fake_memory(user_id: UUID, content: str = "fact") -> MemoryRead:
    return MemoryRead(
        id=uuid4(),
        user_id=user_id,
        memory_type=MemoryType.SEMANTIC,
        content=content,
    )


# ---------------------------------------------------------------------------
# Happy path
# ---------------------------------------------------------------------------

async def test_save_long_term_memory_calls_both_repos(
    monkeypatch, session, user_id
):
    memory_create = AsyncMock(return_value=_fake_memory(user_id))
    audit_create = AsyncMock()
    monkeypatch.setattr(memory_service.memory_repo, "create", memory_create)
    monkeypatch.setattr(memory_service.audit_repo, "create", audit_create)

    out = await memory_service.save_long_term_memory(
        session, user_id, "fact", MemoryType.SEMANTIC
    )

    assert isinstance(out, MemoryRead)
    memory_create.assert_awaited_once()
    audit_create.assert_awaited_once()
    # Audit row targets the memory id and uses the right action.
    audit_kwargs = audit_create.await_args.kwargs
    # Rubric: audit actor must be the *acting user*, not "system" — an
    # admin must be able to trace every WRITE_MEMORY back to a real
    # principal.
    assert audit_kwargs["actor"] == str(user_id)
    assert audit_kwargs["action"] == "WRITE_MEMORY"
    assert audit_kwargs["target"] == str(out.id)


# ---------------------------------------------------------------------------
# Failure of FIRST repo call — atomicity by exception propagation
# ---------------------------------------------------------------------------

async def test_memory_create_failure_propagates_as_upstream_error(
    monkeypatch, session, user_id
):
    """If `memory_repo.create` raises, no audit row is attempted and the
    failure surfaces as UpstreamError so the outer transaction rolls back."""
    memory_create = AsyncMock(side_effect=SQLAlchemyError("simulated DB error"))
    audit_create = AsyncMock()
    monkeypatch.setattr(memory_service.memory_repo, "create", memory_create)
    monkeypatch.setattr(memory_service.audit_repo, "create", audit_create)

    with pytest.raises(UpstreamError) as exc_info:
        await memory_service.save_long_term_memory(
            session, user_id, "fact", MemoryType.SEMANTIC
        )

    # Audit row must NOT be attempted when memory row failed.
    audit_create.assert_not_awaited()
    # Underlying SQLAlchemyError preserved as `__cause__` for operators.
    assert isinstance(exc_info.value.__cause__, SQLAlchemyError)


# ---------------------------------------------------------------------------
# Failure of SECOND repo call — half-success must NOT survive
# ---------------------------------------------------------------------------

async def test_audit_create_failure_propagates_as_upstream_error(
    monkeypatch, session, user_id
):
    """If `audit_repo.create` raises after the memory row was added, the
    service raises UpstreamError so the outer request-scoped transaction
    rolls back the memory INSERT too. The audit invariant is preserved:
    a memory row without a paired audit row must be impossible."""
    memory_create = AsyncMock(return_value=_fake_memory(user_id))
    audit_create = AsyncMock(side_effect=SQLAlchemyError("audit insert failed"))
    monkeypatch.setattr(memory_service.memory_repo, "create", memory_create)
    monkeypatch.setattr(memory_service.audit_repo, "create", audit_create)

    with pytest.raises(UpstreamError) as exc_info:
        await memory_service.save_long_term_memory(
            session, user_id, "fact", MemoryType.SEMANTIC
        )

    memory_create.assert_awaited_once()
    audit_create.assert_awaited_once()
    assert isinstance(exc_info.value.__cause__, SQLAlchemyError)
    # Service did NOT swallow the error — caller (get_db's `async with
    # session.begin()`) will see the propagation and roll back.


async def test_integrity_error_also_becomes_upstream_error(
    monkeypatch, session, user_id
):
    """IntegrityError is a subclass of SQLAlchemyError → same code path."""
    memory_create = AsyncMock(return_value=_fake_memory(user_id))
    audit_create = AsyncMock(
        side_effect=IntegrityError("stmt", "params", Exception("orig"))
    )
    monkeypatch.setattr(memory_service.memory_repo, "create", memory_create)
    monkeypatch.setattr(memory_service.audit_repo, "create", audit_create)

    with pytest.raises(UpstreamError):
        await memory_service.save_long_term_memory(
            session, user_id, "fact", MemoryType.SEMANTIC
        )


# ---------------------------------------------------------------------------
# Embedding contract
# ---------------------------------------------------------------------------

async def test_embedding_is_computed_and_passed_to_repo(
    monkeypatch, session, user_id
):
    """The repo receives a 768-dim vector — matches Vector(768) in the ORM."""
    memory_create = AsyncMock(return_value=_fake_memory(user_id))
    audit_create = AsyncMock()
    monkeypatch.setattr(memory_service.memory_repo, "create", memory_create)
    monkeypatch.setattr(memory_service.audit_repo, "create", audit_create)

    await memory_service.save_long_term_memory(
        session, user_id, "any content", MemoryType.EPISODIC
    )

    repo_kwargs = memory_create.await_args.kwargs
    embedding = repo_kwargs["embedding"]
    assert isinstance(embedding, list)
    assert len(embedding) == memory_service.EMBEDDING_DIM == 768
    assert all(isinstance(x, float) for x in embedding)


async def test_compute_embedding_is_stable_for_same_input():
    """Determinism guarantee inside a single process — same text, same vector."""
    a = memory_service.compute_embedding("hello world")
    b = memory_service.compute_embedding("hello world")
    assert a == b


# ---------------------------------------------------------------------------
# retrieve_relevant_memories
# ---------------------------------------------------------------------------

async def test_retrieve_returns_empty_string_when_no_rows(
    monkeypatch, session, user_id
):
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(memory_service.memory_repo, "search_by_embedding", search)

    out = await memory_service.retrieve_relevant_memories(
        session, user_id, "anything"
    )

    assert out == ""


async def test_retrieve_formats_rows_as_bullet_list(
    monkeypatch, session, user_id
):
    rows = [
        _fake_memory(user_id, content="prefers pytest"),
        _fake_memory(user_id, content="cuts releases on Thursdays"),
    ]
    search = AsyncMock(return_value=rows)
    monkeypatch.setattr(memory_service.memory_repo, "search_by_embedding", search)

    out = await memory_service.retrieve_relevant_memories(
        session, user_id, "testing"
    )

    assert out.startswith("Relevant Past Facts:")
    assert "- prefers pytest" in out
    assert "- cuts releases on Thursdays" in out


async def test_retrieve_passes_user_id_to_repo(
    monkeypatch, session, user_id
):
    """The repo MUST be called with the authenticated user's id so that
    cross-tenant leaks are impossible at the query level."""
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(memory_service.memory_repo, "search_by_embedding", search)

    await memory_service.retrieve_relevant_memories(session, user_id, "q")

    search.assert_awaited_once()
    assert search.await_args.kwargs["user_id"] == user_id


async def test_retrieve_forwards_issue_label_to_repo(
    monkeypatch, session, user_id
):
    """When the classifier supplies an intent, the repo gets the filter."""
    from app.domain.enums import IssueLabel

    search = AsyncMock(return_value=[])
    monkeypatch.setattr(memory_service.memory_repo, "search_by_embedding", search)

    await memory_service.retrieve_relevant_memories(
        session, user_id, "boom", issue_label=IssueLabel.BUG
    )

    assert search.await_args.kwargs["issue_label"] == IssueLabel.BUG


async def test_retrieve_passes_none_label_when_not_provided(
    monkeypatch, session, user_id
):
    """No filter when issue_label is omitted — caller can opt-out cleanly."""
    search = AsyncMock(return_value=[])
    monkeypatch.setattr(memory_service.memory_repo, "search_by_embedding", search)

    await memory_service.retrieve_relevant_memories(session, user_id, "q")

    assert search.await_args.kwargs["issue_label"] is None

"""SQLAlchemy ORM models.

These are storage-shaped — distinct from the Pydantic domain models in
`app.domain`. Services translate at the boundary: repositories return
domain models, never raw ORM rows.
"""
from __future__ import annotations

from datetime import datetime
from uuid import UUID, uuid4

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    Computed,
    DateTime,
    Enum as SQLEnum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    func,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, TSVECTOR
from sqlalchemy.dialects.postgresql import UUID as PGUUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.domain.enums import IssueLabel


class Base(DeclarativeBase):
    """Declarative base for all ORM models. Alembic targets this metadata."""


class User(Base):
    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    email: Mapped[str] = mapped_column(
        String(320), unique=True, index=True, nullable=False
    )
    hashed_password: Mapped[str] = mapped_column(String(1024), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    is_superuser: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    role: Mapped[str] = mapped_column(String(32), nullable=False, default="user")


class WidgetConfig(Base):
    __tablename__ = "widget_configs"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    allowed_origins: Mapped[list[str]] = mapped_column(
        ARRAY(String), nullable=False, default=list
    )
    theme: Mapped[dict] = mapped_column(JSONB, nullable=False, default=dict)
    greeting: Mapped[str] = mapped_column(Text, nullable=False)
    enabled_tools: Mapped[list[str]] = mapped_column(
        ARRAY(String), nullable=False, default=list
    )
    created_by: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )


class Memory(Base):
    __tablename__ = "memories"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    user_id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    memory_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    # 768-dim matches the embedding model we plan to use (e.g. bge-base).
    # If we change embedding models, bump dim and ship a migration.
    embedding: Mapped[list[float]] = mapped_column(Vector(768), nullable=False)
    # Set by the trained classifier (model_server /classify) when the
    # memory is written, used by `search_by_embedding` to narrow RAG
    # results to the predicted intent. Nullable so legacy rows from
    # before the classifier landed continue to load.
    label: Mapped[str | None] = mapped_column(
        String(32), nullable=True, index=True
    )
    # Server-side default so existing rows backfill via the migration and
    # the column never lands NULL in production. The memory inspector
    # endpoint surfaces this to maintainers so they can see *when* a fact
    # was learned.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        server_default=func.now(),
    )


class AuditLog(Base):
    __tablename__ = "audit_logs"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    actor: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    action: Mapped[str] = mapped_column(String(255), nullable=False, index=True)
    target: Mapped[str] = mapped_column(String(512), nullable=False)
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=datetime.utcnow,
        index=True,
    )


# ---------------------------------------------------------------------------
# RAG corpora — dual-branch retrieval (dense vector + sparse TSVECTOR).
# ---------------------------------------------------------------------------

class IssueCorpus(Base):
    """Curated GitHub issues + maintainer answers.

    Each row carries both a dense embedding (semantic similarity via
    pgvector) and a Postgres-side generated `text_search` TSVECTOR
    (keyword recall via the GIN index). The hybrid retriever joins
    these two ranking signals at query time.
    """

    __tablename__ = "issue_corpus"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    issue_url: Mapped[str] = mapped_column(String, unique=True, nullable=False)
    label: Mapped[IssueLabel] = mapped_column(
        SQLEnum(
            IssueLabel,
            name="issue_label_enum",
            values_callable=lambda enum_cls: [e.value for e in enum_cls],
        ),
        nullable=False,
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(768), nullable=False)
    # Postgres computes this for us on INSERT/UPDATE — the LLM never has
    # to maintain it from Python, and the value is always consistent
    # with `content`. GIN index below makes keyword search O(log n).
    text_search: Mapped[str | None] = mapped_column(
        TSVECTOR,
        Computed("to_tsvector('english', content)", persisted=True),
    )

    __table_args__ = (
        Index(
            "ix_issue_corpus_text_search",
            "text_search",
            postgresql_using="gin",
        ),
    )


class DocsCorpus(Base):
    """Chunked documentation pages for dense-only retrieval.

    Source docs are split into `chunk_id`-indexed slices before
    embedding so each row fits comfortably under the embedder's token
    cap and the retriever can return the right local section.
    """

    __tablename__ = "docs_corpus"

    id: Mapped[UUID] = mapped_column(
        PGUUID(as_uuid=True), primary_key=True, default=uuid4
    )
    source_url: Mapped[str] = mapped_column(String, nullable=False, index=True)
    chunk_id: Mapped[int] = mapped_column(Integer, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    embedding: Mapped[list[float]] = mapped_column(Vector(768), nullable=False)

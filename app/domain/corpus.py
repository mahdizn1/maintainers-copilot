"""Domain shapes for the RAG corpora.

Pydantic, decoupled from the SQLAlchemy ORM. `embedding` is deliberately
omitted from the read models — it's storage-shaped (768 floats), not
something callers ever inspect through this layer.
"""
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.domain.enums import IssueLabel


class IssueCorpusRead(BaseModel):
    """One row from `issue_corpus`, the shape repositories return."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    issue_url: str
    label: IssueLabel
    content: str


class DocsCorpusRead(BaseModel):
    """One chunk from `docs_corpus`."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    source_url: str
    chunk_id: int
    content: str

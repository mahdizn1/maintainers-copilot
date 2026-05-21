"""Schemas for talking to the model_server (classifier / NER / summarizer)."""
from __future__ import annotations

from pydantic import BaseModel, Field

from app.domain.enums import IssueLabel


class ClassificationRequest(BaseModel):
    title: str
    body: str


class ClassificationResponse(BaseModel):
    label: IssueLabel
    confidence: float = Field(..., ge=0.0, le=1.0)


class ExtractedEntity(BaseModel):
    entity_type: str
    value: str


class NERRequest(BaseModel):
    text: str
    # Optional caller-supplied entity types. When None, the model
    # falls back to its default mixed-bag extraction (package_name,
    # version, file_path, error_code, username). When set, the prompt
    # narrows to ONLY these types — the brain LLM steers what to look
    # for based on the question it's reasoning about.
    entity_types: list[str] | None = None


class NERResponse(BaseModel):
    entities: list[ExtractedEntity]


class SummarizationRequest(BaseModel):
    issue_thread_text: str


class SummarizationResponse(BaseModel):
    summary: str

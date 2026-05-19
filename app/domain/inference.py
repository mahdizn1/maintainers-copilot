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


class NERResponse(BaseModel):
    entities: list[ExtractedEntity]


class SummarizationRequest(BaseModel):
    issue_thread_text: str


class SummarizationResponse(BaseModel):
    summary: str

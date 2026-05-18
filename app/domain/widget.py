"""Embeddable widget configuration schemas."""
from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class WidgetTheme(BaseModel):
    primary_color: str = "#000000"
    position: str = "bottom-right"


class WidgetConfigBase(BaseModel):
    allowed_origins: list[str]
    theme: WidgetTheme
    greeting: str
    enabled_tools: list[str] = Field(
        default_factory=lambda: ["classifier", "ner", "summarizer", "rag"]
    )


class WidgetConfigCreate(WidgetConfigBase):
    pass


class WidgetConfigRead(WidgetConfigBase):
    model_config = ConfigDict(from_attributes=True)

    widget_id: UUID
    created_by: UUID

"""Chat and LLM interaction schemas."""
from __future__ import annotations

from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field


class Message(BaseModel):
    """One turn in the LLM conversation. Mirrors the tool-calling shape."""

    role: str = Field(..., pattern=r"^(user|assistant|system|tool)$")
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    conversation_id: str | None = None
    message: str
    widget_id: UUID | None = None


class ChatResponse(BaseModel):
    conversation_id: str
    reply: str
    tools_used: list[str] = Field(default_factory=list)

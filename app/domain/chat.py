"""Chat and LLM interaction schemas."""
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


class Message(BaseModel):
    """One turn in the LLM conversation. Mirrors the tool-calling shape.

    Persisted to Redis by `ShortTermMemoryManager.append_messages`.
    """

    role: str = Field(..., pattern=r"^(user|assistant|system|tool)$")
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    tool_call_id: str | None = None


class ChatRequest(BaseModel):
    conversation_id: str
    message: str


class ChatResponse(BaseModel):
    response: str

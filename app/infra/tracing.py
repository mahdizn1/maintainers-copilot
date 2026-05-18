"""OpenTelemetry / Phoenix tracing setup.

`configure_tracing` is invoked once at FastAPI startup. After that, every
LLM call, RAG retrieval, and tool invocation MUST be wrapped in a span so
the trace tree in Phoenix matches the user's question end-to-end.
"""
from __future__ import annotations

from app.core.config import Settings


def configure_tracing(settings: Settings) -> None:
    """Wire OTel exporter -> Phoenix collector. Implementation lands on Day 2."""
    # Intentionally empty — keeps imports cheap while scaffolding.
    return None

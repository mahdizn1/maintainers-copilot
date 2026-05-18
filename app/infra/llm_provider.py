"""LLM adapter.

All chat completion and tool-calling traffic goes through this module so we
can swap providers, add caching, and wrap every call in an OpenTelemetry
span in one place. Business logic should never `import anthropic` directly.
"""
from __future__ import annotations

from app.core.config import Settings


class LLMProvider:
    """Provider-agnostic LLM client. Implementation lands on Day 2+."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

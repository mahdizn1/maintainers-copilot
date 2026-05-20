"""Embedding adapter — wraps the Gemini embedding API.

Kept separate from `CopilotLLM` (the chat-completion adapter) because
embeddings target a different model, return a different shape, and have
their own latency / quota profile. Services depend on `Embedder` when
they need vectors; on `CopilotLLM` when they need text.

The output dim is fixed at 768 (Matryoshka-truncated from the model's
native 3072) to match `Vector(768)` in the ORM. Bump both AND ship a
migration if we ever switch.
"""
from __future__ import annotations

import structlog
from google import genai
from google.genai import types

from app.core.config import Settings, get_settings
from app.core.exceptions import UpstreamError

logger = structlog.get_logger(__name__)

DEFAULT_EMBEDDING_MODEL: str = "gemini-embedding-001"
DEFAULT_DIM: int = 768


class Embedder:
    """Process-singleton wrapper around `genai.Client.aio.models.embed_content`."""

    def __init__(
        self,
        settings: Settings | None = None,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dim: int = DEFAULT_DIM,
    ) -> None:
        self._settings = settings or get_settings()
        self._model = model
        self._dim = dim

        api_key = self._settings.gemini_api_key or self._settings.llm_api_key
        if not api_key:
            raise UpstreamError("Gemini API key missing for Embedder.")
        self._client = genai.Client(api_key=api_key)

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def model(self) -> str:
        return self._model

    async def embed(self, texts: list[str]) -> list[list[float]]:
        """One HTTP call, len(texts) embeddings out, same order.

        Empty input is a no-op (returns `[]`) so callers don't have to
        special-case "no rewrites came back".
        """
        if not texts:
            return []
        try:
            result = await self._client.aio.models.embed_content(
                model=self._model,
                contents=texts,
                config=types.EmbedContentConfig(
                    output_dimensionality=self._dim
                ),
            )
        except Exception as exc:
            logger.exception("embed_failed", model=self._model, count=len(texts))
            raise UpstreamError("Embedding provider failed") from exc

        embeddings = [list(e.values) for e in result.embeddings]
        if len(embeddings) != len(texts):
            raise UpstreamError(
                f"embedding count mismatch: in={len(texts)} out={len(embeddings)}"
            )
        return embeddings

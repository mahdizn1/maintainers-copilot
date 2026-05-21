"""LLM adapter — Gemini 2.5 Flash Lite via google-genai.

All chat completion and tool-calling traffic in the main app goes through
`CopilotLLM`. Business logic must never `import google.genai` directly,
so we can:

  * swap the underlying model in one place,
  * wrap every call in an OpenTelemetry span,
  * route to the right key (Vault in prod, .env in dev),
  * and apply redaction before anything is emitted to traces.

The actual ReAct loop lives in `app/services/chat_service.py` and calls
into this class.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import structlog
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.core.exceptions import UpstreamError
from app.domain.chat import Message


class _QueryRewriteResult(BaseModel):
    """Structured-output schema for `rewrite_to_documentation_queries`."""

    queries: list[str] = Field(..., min_length=1, max_length=10)

logger = structlog.get_logger(__name__)

# Hard-coded per architecture decision: gemini-2.5-flash is the brain
# LLM for the main ReAct loop. The helper tools in `model_server`
# (NER + summarizer) use gemini-2.5-flash-lite to keep their per-call
# cost low; the brain pays for the bigger model because it has to make
# the tool-orchestration decisions. Any change here needs an ADR entry
# in docs/DECISIONS.md.
DEFAULT_MODEL: str = "gemini-2.5-flash"

# Prompts live in a version-controlled directory so changes show up in
# diffs and code review.
_PROMPTS_DIR: Path = Path(__file__).resolve().parents[2] / "prompts"


def load_system_prompt(name: str = "system_prompt.txt") -> str:
    """Read a prompt file from the `prompts/` directory."""
    path = _PROMPTS_DIR / name
    return path.read_text(encoding="utf-8")


class CopilotLLM:
    """Async wrapper around the google-genai SDK.

    Construct one instance per process at FastAPI startup and inject it
    into services. The underlying `genai.Client` is thread-safe and
    maintains its own connection pool.
    """

    def __init__(
        self,
        settings: Settings | None = None,
        model: str = DEFAULT_MODEL,
    ) -> None:
        self._settings = settings or get_settings()
        self._model = model

        api_key = self._settings.gemini_api_key or self._settings.llm_api_key
        if not api_key:
            raise UpstreamError(
                "Gemini API key missing. Set GEMINI_API_KEY (dev) "
                "or populate secret/maintainers-copilot/gemini (prod)."
            )

        self._client = genai.Client(api_key=api_key)

    @property
    def model(self) -> str:
        return self._model

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def generate_chat_response(
        self,
        system_prompt: str,
        history: list[Message],
        tools: list[Any] | None = None,
        temperature: float = 0.2,
    ) -> types.GenerateContentResponse:
        """Foundational tool-aware generate call.

        Returns the raw `GenerateContentResponse` so the agent loop can
        inspect `response.function_calls` and decide whether to dispatch
        a tool or end the turn. Higher-level logic (the ReAct while loop,
        memory writes, span emission) belongs in `chat_service`, not here.
        """
        contents = self._to_genai_contents(history)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            tools=tools,
        )
        try:
            return await self._client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            # Translate provider failures at the adapter boundary.
            logger.exception("gemini_generate_failed", model=self._model)
            raise UpstreamError("LLM provider failed") from exc

    async def generate_with_contents(
        self,
        system_prompt: str,
        contents: list[types.Content],
        tools: list[types.Tool] | None = None,
        temperature: float = 0.2,
    ) -> types.GenerateContentResponse:
        """ReAct-style call. Caller manages the `contents` list across turns.

        Unlike `generate_chat_response`, this method does not convert
        domain `Message` objects — the caller has already built the
        full `Content` sequence including any `function_call` and
        `function_response` parts. Use this from `chat_service`'s loop.
        """
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            temperature=temperature,
            tools=tools,
        )
        try:
            return await self._client.aio.models.generate_content(
                model=self._model,
                contents=contents,
                config=config,
            )
        except Exception as exc:
            logger.exception("gemini_generate_failed", model=self._model)
            raise UpstreamError("LLM provider failed") from exc

    async def rewrite_to_documentation_queries(
        self,
        user_query: str,
        *,
        n: int = 3,
        # gemini-1.5-flash was retired in early 2026; the cheapest
        # current GA Flash for generateContent is 2.5-flash-lite.
        model: str = "gemini-2.5-flash-lite",
    ) -> list[str]:
        """Expand a user question into `n` formal documentation search queries.

        Used by the RAG service's multi-query branch (Branch B) to widen
        recall over the docs corpus. The cost-versus-quality tradeoff
        favours a small model — we use `gemini-1.5-flash` regardless of
        what `self._model` is set to, since the rewrite doesn't need
        the main model's reasoning budget.

        Returns a list of up to `n` strings. Falls back to the empty
        list on upstream failure; the caller should default to the
        original query in that case.
        """
        prompt = (
            f"You are a technical writer for the pandas project. Rewrite "
            f"the user's question below into exactly {n} distinct, formal "
            f"search queries that would help retrieve relevant sections "
            f"from the pandas documentation. Each query should target a "
            f"different angle (concept, API, error message, workflow). "
            f"Return ONLY a JSON object matching this schema: "
            f'{{"queries": ["q1", "q2", "q3"]}}\n\n'
            f"User question:\n{user_query}"
        )
        try:
            response = await self._client.aio.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=_QueryRewriteResult,
                    temperature=0.4,
                ),
            )
        except Exception as exc:
            logger.exception("query_rewrite_failed", model=model)
            raise UpstreamError("Query rewrite failed") from exc

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, _QueryRewriteResult):
            return parsed.queries[:n]
        # SDK didn't auto-parse — manual fallback.
        try:
            return _QueryRewriteResult.model_validate_json(
                response.text or ""
            ).queries[:n]
        except Exception as exc:
            logger.exception("query_rewrite_parse_failed", text=response.text)
            raise UpstreamError("Query rewrite returned malformed JSON") from exc

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _to_genai_contents(history: list[Message]) -> list[types.Content]:
        """Map domain `Message` objects to google-genai `Content`.

        Gemini uses two roles only: `user` and `model`. System messages
        belong in `system_instruction`, not in `contents`; we drop them
        here defensively in case a caller passes one through.
        """
        contents: list[types.Content] = []
        for msg in history:
            if msg.role == "system":
                continue
            role = "user" if msg.role == "user" else "model"
            contents.append(
                types.Content(role=role, parts=[types.Part.from_text(text=msg.content)])
            )
        return contents

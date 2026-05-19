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

from app.core.config import Settings, get_settings
from app.core.exceptions import UpstreamError
from app.domain.chat import Message

logger = structlog.get_logger(__name__)

# Hard-coded per architecture decision: gemini-2.5-flash-lite is the
# default model for the main ReAct loop. Any change here needs an ADR
# entry in docs/DECISIONS.md.
DEFAULT_MODEL: str = "gemini-2.5-flash-lite"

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

"""HTTP client for the model_server.

The boundary is the HTTP call. Everything that can go wrong at that
boundary — connection refused, timeout, 5xx, validation drift — is
translated into one of two domain exceptions so the agent loop can
recover gracefully:

  * `ModelServerUnavailableError`  the server can't be reached at all
  * `ToolExecutionError`           it was reached but the tool failed

The agent's `while` loop catches these and feeds a short, redacted error
string back to the LLM, which apologizes to the user. The API never
500's because a tool blipped.
"""
from __future__ import annotations

import asyncio
from typing import Self

import httpx
import structlog

from app.core.config import Settings, get_settings
from app.core.exceptions import ModelServerUnavailableError, ToolExecutionError
from app.domain.inference import (
    ClassificationRequest,
    ClassificationResponse,
    NERRequest,
    NERResponse,
    SummarizationRequest,
    SummarizationResponse,
)

logger = structlog.get_logger(__name__)


class ModelServerClient:
    """Async client wrapping the three model_server endpoints."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._settings = settings or get_settings()
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=self._settings.model_server_url,
            timeout=self._settings.model_server_timeout_seconds,
        )

    # -- context-manager sugar so callers can `async with ModelServerClient()` --

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def classify(self, req: ClassificationRequest) -> ClassificationResponse:
        data = await self._post("/classify", req.model_dump())
        return ClassificationResponse.model_validate(data)

    async def ner(self, req: NERRequest) -> NERResponse:
        data = await self._post("/ner", req.model_dump())
        return NERResponse.model_validate(data)

    async def summarize(
        self, req: SummarizationRequest
    ) -> SummarizationResponse:
        data = await self._post("/summarize", req.model_dump())
        return SummarizationResponse.model_validate(data)

    async def extract_and_summarize_parallel(
        self, text: str
    ) -> tuple[NERResponse, SummarizationResponse]:
        """Run /ner and /summarize concurrently.

        For a full-issue analysis we need both: structured entities and a
        digest. Running them serially doubles user-perceived latency; we
        spend the same wall-clock time on the slower of the two.
        """
        ner_task = self.ner(NERRequest(text=text))
        sum_task = self.summarize(SummarizationRequest(issue_thread_text=text))
        ner_resp, sum_resp = await asyncio.gather(ner_task, sum_task)
        return ner_resp, sum_resp

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    async def _post(self, path: str, payload: dict) -> dict:
        """POST JSON and translate httpx errors into domain errors."""
        try:
            resp = await self._client.post(path, json=payload)
        except httpx.RequestError as exc:
            # Connect refused, DNS, timeout — server unreachable.
            logger.warning(
                "model_server_unreachable",
                path=path,
                error_class=exc.__class__.__name__,
            )
            raise ModelServerUnavailableError(
                f"Model server unreachable at {path}"
            ) from exc

        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as exc:
            # Reached the server but the tool / route errored.
            logger.warning(
                "model_server_http_error",
                path=path,
                status=resp.status_code,
            )
            raise ToolExecutionError(
                f"Tool {path} failed with status {resp.status_code}"
            ) from exc

        return resp.json()

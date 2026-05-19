"""Model server — standalone FastAPI app.

Hosts the classifier (mocked for now), NER, and summarizer behind HTTP.
The main `app` service calls these over `app/infra/model_client.py`. The
HTTP boundary is intentional: it lets us scale model serving separately
from the chatbot, swap implementations without redeploying the API, and
isolate Gemini latency from request-path code.

Domain schemas are imported from `app.domain` so the wire contract lives
in one place — model_server and the API can never drift apart.
"""
from __future__ import annotations

import asyncio
import random

import structlog
from fastapi import FastAPI, HTTPException
from google import genai
from google.genai import types

from app.core.config import get_settings
from app.domain.enums import IssueLabel
from app.domain.inference import (
    ClassificationRequest,
    ClassificationResponse,
    NERRequest,
    NERResponse,
    SummarizationRequest,
    SummarizationResponse,
)
from app.infra.logging import configure_logging

_settings = get_settings()
configure_logging(_settings)

logger = structlog.get_logger(__name__)
_genai_client: genai.Client | None = None


def _get_genai_client() -> genai.Client:
    """Lazy singleton so the module imports cleanly even without an API key."""
    global _genai_client
    if _genai_client is None:
        api_key = _settings.gemini_api_key or _settings.llm_api_key
        if not api_key:
            raise HTTPException(
                status_code=503,
                detail="GEMINI_API_KEY is not configured on the model server.",
            )
        _genai_client = genai.Client(api_key=api_key)
    return _genai_client


app = FastAPI(
    title="Maintainer's Copilot — Model Server",
    version="0.1.0",
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# /classify — mocked. Real classifier lands when the fine-tune is trained.
# ---------------------------------------------------------------------------

@app.post("/classify", response_model=ClassificationResponse)
async def classify(req: ClassificationRequest) -> ClassificationResponse:
    # Simulate model latency so the client-side timeout / parallel-call code
    # gets exercised in dev.
    await asyncio.sleep(random.uniform(0.05, 0.25))
    label = random.choice(list(IssueLabel))
    confidence = round(random.uniform(0.70, 0.99), 2)
    logger.info("classify_done", label=label.value, confidence=confidence)
    return ClassificationResponse(label=label, confidence=confidence)


# ---------------------------------------------------------------------------
# /ner — Gemini 1.5 Flash with structured output.
# ---------------------------------------------------------------------------

@app.post("/ner", response_model=NERResponse)
async def ner(req: NERRequest) -> NERResponse:
    """Extract structured entities. Gemini is forced into NERResponse shape."""
    client = _get_genai_client()
    prompt = (
        "Extract structured entities from the following text. "
        "Entity types should be concrete (e.g. 'package_name', 'version', "
        "'file_path', 'error_code', 'username'). Skip generic prose.\n\n"
        f"TEXT:\n{req.text}"
    )
    try:
        response = await client.aio.models.generate_content(
            model="gemini-1.5-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=NERResponse,
            ),
        )
    except Exception as exc:
        logger.exception("gemini_ner_failed")
        raise HTTPException(status_code=502, detail="NER provider failed") from exc

    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, NERResponse):
        return parsed
    # Fall back to manual validation if the SDK didn't auto-parse.
    return NERResponse.model_validate_json(response.text)


# ---------------------------------------------------------------------------
# /summarize — Gemini 2.0 Flash.
# ---------------------------------------------------------------------------

@app.post("/summarize", response_model=SummarizationResponse)
async def summarize(req: SummarizationRequest) -> SummarizationResponse:
    """Compress an issue/PR thread into a digest."""
    client = _get_genai_client()
    prompt = (
        "Summarize the following GitHub issue/PR thread for a busy "
        "maintainer. Lead with the current state in one sentence, then "
        "list (a) what the reporter is asking for, (b) what has been tried, "
        "(c) the next decision the maintainer needs to make. Keep it under "
        "120 words.\n\n"
        f"THREAD:\n{req.issue_thread_text}"
    )
    try:
        response = await client.aio.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
        )
    except Exception as exc:
        logger.exception("gemini_summarize_failed")
        raise HTTPException(
            status_code=502, detail="Summarization provider failed"
        ) from exc

    return SummarizationResponse(summary=(response.text or "").strip())

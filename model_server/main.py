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

import json
from pathlib import Path

import joblib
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

# ---------------------------------------------------------------------------
# Trained classifier — loaded once at import time.
# ---------------------------------------------------------------------------
# The Random Forest predicts integer class indices, not strings. The
# index → label mapping is read from the model card's `per_class` dict
# (whose key order mirrors the LabelEncoder used at training time):
# 0=bug, 1=docs, 2=feature, 3=question.
_MODELS_DIR = Path(__file__).resolve().parent / "models"
_VECTORIZER = joblib.load(_MODELS_DIR / "tfidf_vectorizer_v2.joblib")
_CLASSIFIER = joblib.load(_MODELS_DIR / "best_classical_model_v2.joblib")

with (_MODELS_DIR / "model_card_classical_v2.json").open() as _f:
    _MODEL_CARD = json.load(_f)
_INDEX_TO_LABEL: list[str] = list(_MODEL_CARD["metrics"]["per_class"].keys())

assert len(_INDEX_TO_LABEL) == len(_CLASSIFIER.classes_), (
    f"label/class count mismatch: card={_INDEX_TO_LABEL} "
    f"classes_={list(_CLASSIFIER.classes_)}"
)

logger.info(
    "classifier_loaded",
    model_type=_MODEL_CARD.get("model_type"),
    labels=_INDEX_TO_LABEL,
    macro_f1=_MODEL_CARD.get("metrics", {}).get("macro_f1"),
)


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
# /classify — TF-IDF + tuned Random Forest. See model_card_classical_v2.json.
# ---------------------------------------------------------------------------

@app.post("/classify", response_model=ClassificationResponse)
async def classify(req: ClassificationRequest) -> ClassificationResponse:
    """Run the trained classifier. Sync inference is fine — the model
    card reports ~0.13ms per prediction, well below any HTTP overhead.
    """
    text = f"{req.title}\n{req.body}".strip()
    if not text:
        raise HTTPException(status_code=422, detail="Empty title and body.")

    X = _VECTORIZER.transform([text])
    pred_idx = int(_CLASSIFIER.predict(X)[0])
    confidence = float(_CLASSIFIER.predict_proba(X).max())

    try:
        label_str = _INDEX_TO_LABEL[pred_idx]
        label = IssueLabel(label_str)
    except (IndexError, ValueError) as exc:
        # Model produced a class we don't have an IssueLabel for — should be
        # impossible if model_card matches the enum, but guard anyway.
        logger.exception(
            "classify_label_mapping_failed",
            pred_idx=pred_idx,
            known_labels=_INDEX_TO_LABEL,
        )
        raise HTTPException(
            status_code=500, detail="Classifier returned an unknown label."
        ) from exc

    logger.info(
        "classify_done",
        label=label.value,
        confidence=round(confidence, 3),
        chars=len(text),
    )
    return ClassificationResponse(label=label, confidence=confidence)


# ---------------------------------------------------------------------------
# /ner — Gemini 1.5 Flash with structured output.
# ---------------------------------------------------------------------------

@app.post("/ner", response_model=NERResponse)
async def ner(req: NERRequest) -> NERResponse:
    """Extract structured entities. Gemini is forced into NERResponse shape.

    The caller (brain LLM via the chat tool) can pass `entity_types` to
    narrow what to look for — e.g. ["error_code", "function_name"]
    when the question already implies a specific class of identifier
    is relevant. When omitted, the prompt falls back to a default
    mixed-bag list so a generic call still does something useful.
    """
    client = _get_genai_client()
    if req.entity_types:
        types_clause = (
            "Extract ONLY entities of the following types: "
            + ", ".join(f"'{t}'" for t in req.entity_types)
            + ". Use exactly those entity_type values in the output. "
            "Skip anything not matching one of these types."
        )
    else:
        types_clause = (
            "Entity types should be concrete (e.g. 'package_name', "
            "'version', 'file_path', 'error_code', 'username'). Skip "
            "generic prose."
        )
    prompt = (
        "Extract structured entities from the following text. "
        f"{types_clause}\n\n"
        f"TEXT:\n{req.text}"
    )
    try:
        # gemini-1.5-flash retired early 2026 → use the smallest current
        # Flash for structured-output NER.
        response = await client.aio.models.generate_content(
            model="gemini-2.5-flash-lite",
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
# /summarize — Gemini 2.5 Flash Lite.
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
        # Standardized on 2.5-flash-lite for both helper tools (NER +
        # summarizer); the brain LLM uses the full 2.5-flash. Lite is
        # ~$0.10/MTok in vs $0.30 for full Flash, and the prompt's
        # tight word budget compensates for the smaller model's
        # tendency to ramble.
        response = await client.aio.models.generate_content(
            model="gemini-2.5-flash-lite",
            contents=prompt,
        )
    except Exception as exc:
        logger.exception("gemini_summarize_failed")
        raise HTTPException(
            status_code=502, detail="Summarization provider failed"
        ) from exc

    return SummarizationResponse(summary=(response.text or "").strip())

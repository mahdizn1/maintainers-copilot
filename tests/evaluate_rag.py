#!/usr/bin/env python
"""End-to-end RAG evaluation suite.

Walks the golden set, runs each question through the real
`RAGService` for retrieval and through the project's Gemini wrapper
for answer generation, then scores:

  * Hit@5 + MRR@10        — custom retrieval metrics over the
                            dense-only top-K issue URLs (clean ranks,
                            comparable across runs).
  * faithfulness          — RAGAS, "is the answer grounded in the
                            retrieved context?".
  * answer_relevancy      — RAGAS, "does the answer actually
                            address the question?".

Run from the repo root with the eval extras installed:

    pip install -e ".[eval]"
    python tests/evaluate_rag.py

Reads thresholds from `eval_thresholds.yaml`. Writes the full report
to `eval_report.json` and uploads a copy to MinIO under
`evals/rag_report_{timestamp}.json`. Exits 0 only if every gate is
met — otherwise logs which ones failed and exits 1.

Not a pytest file (no `test_*` prefix) so the unit test suite leaves
it alone — this is invoked by `.github/workflows/eval_ci.yml`.
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Project root on sys.path so this is runnable from anywhere.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import structlog  # noqa: E402
import yaml  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.session import async_session_factory  # noqa: E402
from app.infra.embeddings import Embedder  # noqa: E402
from app.infra.llm_provider import CopilotLLM  # noqa: E402
from app.infra.logging import configure_logging  # noqa: E402
from app.infra.minio_client import MinioClient  # noqa: E402
from app.services.corpus_text import clean_whitespace  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402

logger = structlog.get_logger(__name__)

GOLDEN_PATH = Path("data_ml/data/golden_sets/rag_golden_set.json")
THRESHOLDS_PATH = Path("eval_thresholds.yaml")
REPORT_PATH = Path("eval_report.json")
EVAL_BUCKET = "evals"


# ---------------------------------------------------------------------------
# Custom retrieval metrics
# ---------------------------------------------------------------------------

def hit_at_k(expected: str, retrieved: list[str], k: int = 5) -> float:
    """1.0 if `expected` shows up in the top-k retrieved URLs, else 0.0."""
    return 1.0 if expected in retrieved[:k] else 0.0


def reciprocal_rank(expected: str, retrieved: list[str], k: int = 10) -> float:
    """1/rank if expected is in the top-k, else 0."""
    for rank, url in enumerate(retrieved[:k], start=1):
        if url == expected:
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------------------
# Answer generation — uses the same model the chat service uses
# ---------------------------------------------------------------------------

async def answer_with_context(
    llm: CopilotLLM, question: str, context_md: str
) -> str:
    """Single-shot 'answer this question grounded in this context' call.

    Bypasses the full ReAct loop so the metric measures retrieval +
    answer quality without interference from tool dispatches or
    multi-turn memory.
    """
    from app.domain.chat import Message  # local import to keep header light

    history = [
        Message(
            role="user",
            content=(
                f"Use the context below to answer the question. If the "
                f"context doesn't contain enough information, say so.\n\n"
                f"CONTEXT:\n{context_md}\n\n"
                f"QUESTION:\n{question}"
            ),
        )
    ]
    response = await llm.generate_chat_response(
        system_prompt="You are a pandas maintainer's assistant.",
        history=history,
        temperature=0.1,
    )
    return (response.text or "").strip()


# ---------------------------------------------------------------------------
# RAGAS integration
# ---------------------------------------------------------------------------

def _build_ragas_evaluators(api_key: str):
    """Wire RAGAS to Gemini via langchain-google-genai.

    Both `faithfulness` and `answer_relevancy` need an LLM + embeddings.
    We wrap our own model picks (the cheapest Flash for judging, and
    the same embedding model the corpus was indexed with) so RAGAS uses
    the same provider as the rest of the system rather than spinning up
    a parallel OpenAI client.
    """
    # Imports are inside the function so the script's top half still
    # imports cleanly without the [eval] extras installed.
    from langchain_google_genai import (  # type: ignore[import-not-found]
        ChatGoogleGenerativeAI,
        GoogleGenerativeAIEmbeddings,
    )
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    llm = LangchainLLMWrapper(
        ChatGoogleGenerativeAI(
            model="gemini-2.5-flash-lite",
            google_api_key=api_key,
            temperature=0.0,
        )
    )
    embeddings = LangchainEmbeddingsWrapper(
        GoogleGenerativeAIEmbeddings(
            model="models/gemini-embedding-001",
            google_api_key=api_key,
        )
    )
    return llm, embeddings


def run_ragas(
    rows: list[dict[str, Any]], api_key: str
) -> tuple[float, float]:
    from datasets import Dataset  # type: ignore[import-not-found]
    from ragas import evaluate  # type: ignore[import-not-found]
    from ragas.metrics import (  # type: ignore[import-not-found]
        answer_relevancy,
        faithfulness,
    )

    dataset = Dataset.from_list(rows)
    judge_llm, judge_emb = _build_ragas_evaluators(api_key)

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_emb,
    )

    # ragas >= 0.2 returns an EvaluationResult; the float-per-metric
    # accessor differs between minor versions. Try the most common
    # shapes.
    scores = result.scores if hasattr(result, "scores") else dict(result)
    if hasattr(scores, "to_pandas"):
        df = scores.to_pandas()
        return float(df["faithfulness"].mean()), float(df["answer_relevancy"].mean())
    if isinstance(scores, dict):
        return (
            float(scores.get("faithfulness", 0.0)),
            float(scores.get("answer_relevancy", 0.0)),
        )
    return (
        float(result["faithfulness"]),
        float(result["answer_relevancy"]),
    )


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def evaluate_pipeline() -> dict[str, float]:
    settings = get_settings()
    api_key = settings.gemini_api_key or settings.llm_api_key
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is required for eval (Gemini provides both "
            "embeddings AND the RAGAS judge LLM)."
        )

    rag = RAGService(
        embedder=Embedder(settings),
        llm=CopilotLLM(settings),
        session_factory=async_session_factory,
    )
    answerer = CopilotLLM(settings)

    with GOLDEN_PATH.open() as f:
        golden = json.load(f)
    logger.info("golden_set_loaded", count=len(golden), path=str(GOLDEN_PATH))

    hits: list[float] = []
    rrs: list[float] = []
    ragas_rows: list[dict[str, Any]] = []

    for i, entry in enumerate(golden, start=1):
        # Defense-in-depth: even if the golden set was generated by
        # `generate_temp_golden.py` (which already cleans), apply the
        # same normalization at query time so a hand-curated or
        # externally-sourced golden can't reintroduce \r\n drift.
        question = clean_whitespace(entry["question"])
        expected = entry["expected_url"]
        ground_truth = entry["ground_truth"]

        logger.info("eval_item_start", i=i, expected=expected)

        # Retrieval metrics — dense-only top-10 issue URLs (clean ranks).
        retrieved_urls = await rag.retrieve_dense_issue_urls(question, limit=10)
        hits.append(hit_at_k(expected, retrieved_urls, k=5))
        rrs.append(reciprocal_rank(expected, retrieved_urls, k=10))

        # Generation metrics — feed the full hybrid context to the LLM.
        result = await rag.retrieve_context(question)
        context_chunks = (
            [h.content for h in result.issue_hits]
            + [h.content for h in result.docs_hits]
        )
        if not context_chunks:
            context_chunks = ["(no retrieved context)"]

        answer = await answer_with_context(answerer, question, result.markdown)

        ragas_rows.append(
            {
                "question": question,
                "answer": answer,
                "contexts": context_chunks,
                "ground_truth": ground_truth,
            }
        )

    logger.info("running_ragas", rows=len(ragas_rows))
    faith, relevancy = run_ragas(ragas_rows, api_key)

    return {
        "hit_at_5": mean(hits),
        "mrr_at_10": mean(rrs),
        "faithfulness": faith,
        "answer_relevancy": relevancy,
    }


# ---------------------------------------------------------------------------
# Gating + report upload
# ---------------------------------------------------------------------------

def load_thresholds() -> dict[str, float]:
    with THRESHOLDS_PATH.open() as f:
        cfg = yaml.safe_load(f)
    return cfg["rag"]


def check_gates(
    scores: dict[str, float], thresholds: dict[str, float]
) -> list[str]:
    failures: list[str] = []
    for metric, threshold in thresholds.items():
        observed = scores.get(metric)
        if observed is None:
            failures.append(f"{metric}: missing from scores")
            continue
        if observed < threshold:
            failures.append(
                f"{metric}: {observed:.3f} < threshold {threshold:.3f}"
            )
    return failures


def upload_report(payload: dict[str, Any]) -> None:
    settings = get_settings()
    try:
        client = MinioClient(settings)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        key = f"rag_report_{timestamp}.json"
        client.upload_json(bucket=EVAL_BUCKET, key=key, payload=payload)
        logger.info("eval_report_uploaded", bucket=EVAL_BUCKET, key=key)
    except Exception:
        # Soft-fail the upload — don't mask a metric pass with an
        # object-storage hiccup. CI gate is the metrics, not the upload.
        logger.exception("eval_report_upload_failed")


async def main() -> int:
    configure_logging(get_settings())

    scores = await evaluate_pipeline()
    thresholds = load_thresholds()

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "metrics": scores,
        "thresholds": thresholds,
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2))
    logger.info("eval_report_written", path=str(REPORT_PATH), scores=scores)

    upload_report(report)

    failures = check_gates(scores, thresholds)
    if failures:
        for f in failures:
            logger.error("eval_gate_failed", detail=f)
        logger.error("eval_failed", count=len(failures))
        return 1

    logger.info("eval_passed", scores=scores)
    return 0


if __name__ == "__main__":
    # Some Gemini / RAGAS clients spin up additional event loops; avoid
    # the asyncio "already running loop" error by using uvloop only
    # when available.
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(130)

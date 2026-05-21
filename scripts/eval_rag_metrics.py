#!/usr/bin/env python
"""Final RAG metrics against the hand-curated golden set.

Runs each golden question through the live RAG pipeline + ChatService,
then scores:

  * **Hit@5** — does `expected_url` appear in the dense-only top-5
    issue URLs? Per-row 0/1; the printed value is the mean.
  * **MRR@10** — reciprocal rank of `expected_url` in the dense-only
    top-10 (0 if not present).
  * **Faithfulness** (RAGAS) — is the generated answer grounded in the
    retrieved context?
  * **Answer relevancy** (RAGAS) — does the answer actually address
    the question?

## Substitutions vs. the original spec

* **Data path**: `data/rag_golden_set.json` doesn't exist in this repo.
  The real golden lives at
  `data_ml/data/golden_sets/rag_golden_set.json` (25 hand-curated
  entries produced by `scripts/select_goldens.py`).
* **Answer generation via ChatService**: ChatService is request-scoped
  (Redis short-term, JWT principal, model_server dispatch). We
  stand up the same service with an in-process fake Redis and a
  no-op model_server so the eval doesn't need the full stack
  running — only Postgres + pgvector + the corpus must be ingested,
  plus a real Gemini key. Conversation IDs are per-question so the
  short-term store doesn't conflate turns across rows.
* **RAGAS provider**: configured to use our google-genai client (via
  langchain-google-genai) so both retrieval and the RAGAS judge talk
  to the same LLM vendor.

## Prerequisites

  pip install -e ".[dev,eval]"     # ragas + datasets + langchain-google-genai
  export GEMINI_API_KEY=...
  # Postgres + pgvector must be up and the issues corpus ingested.

## Usage

  .venv/bin/python scripts/eval_rag_metrics.py
"""
from __future__ import annotations

import asyncio
import json
import sys
import uuid
from pathlib import Path
from typing import Any
from uuid import uuid4

# Project root on sys.path so app.* resolves when run directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.core.config import get_settings  # noqa: E402
from app.db.session import async_session_factory  # noqa: E402
from app.infra.embeddings import Embedder  # noqa: E402
from app.infra.llm_provider import CopilotLLM, load_system_prompt  # noqa: E402
from app.services.chat_service import ChatService  # noqa: E402
from app.services.corpus_text import clean_whitespace  # noqa: E402
from app.services.rag_service import RAGService  # noqa: E402

GOLDEN_PATH = _REPO_ROOT / "data_ml" / "data" / "golden_sets" / "rag_golden_set.json"


# ---------------------------------------------------------------------------
# Custom retrieval metrics — same definitions as tests/evaluate_rag.py
# so the two pipelines remain comparable.
# ---------------------------------------------------------------------------

def hit_at_k(expected: str, retrieved: list[str], k: int = 5) -> float:
    return 1.0 if expected in retrieved[:k] else 0.0


def reciprocal_rank(expected: str, retrieved: list[str], k: int = 10) -> float:
    for rank, url in enumerate(retrieved[:k], start=1):
        if url == expected:
            return 1.0 / rank
    return 0.0


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


# ---------------------------------------------------------------------------
# Stand-ins for the request-scoped infra ChatService normally gets from
# `app.main`. None of these talk to the real backends — they exist so
# we can instantiate the service standalone.
# ---------------------------------------------------------------------------

class _InMemoryShortTerm:
    """ShortTermMemoryManager duck — stores history in a dict, no Redis."""

    def __init__(self) -> None:
        self._store: dict[str, list[dict[str, Any]]] = {}

    @staticmethod
    def _key(user_id: uuid.UUID, conversation_id: str) -> str:
        return f"{user_id}:{conversation_id}"

    async def get_history(
        self, user_id: uuid.UUID, conversation_id: str
    ) -> list[dict[str, Any]]:
        return list(self._store.get(self._key(user_id, conversation_id), []))

    async def append_messages(
        self,
        user_id: uuid.UUID,
        conversation_id: str,
        messages: list[dict[str, Any]],
    ) -> None:
        self._store.setdefault(self._key(user_id, conversation_id), []).extend(messages)


class _NoopModelClient:
    """ModelServerClient duck — every tool returns a graceful 'unavailable'.

    ChatService catches `ModelServerUnavailableError` and surfaces it
    to the LLM as a structured `{"error": ...}` — the LLM then skips
    those tools and produces an answer from RAG context alone, which
    is exactly what we want to measure.
    """

    async def classify(self, *_args, **_kwargs):
        from app.core.exceptions import ModelServerUnavailableError
        raise ModelServerUnavailableError()

    async def ner(self, *_args, **_kwargs):
        from app.core.exceptions import ModelServerUnavailableError
        raise ModelServerUnavailableError()

    async def summarize(self, *_args, **_kwargs):
        from app.core.exceptions import ModelServerUnavailableError
        raise ModelServerUnavailableError()


# ---------------------------------------------------------------------------
# RAGAS integration — same wrapper as tests/evaluate_rag.py so the two
# pipelines stay aligned.
# ---------------------------------------------------------------------------

def _build_ragas_evaluators(api_key: str):
    from langchain_google_genai import (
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


def run_ragas(rows: list[dict[str, Any]], api_key: str) -> tuple[float, float]:
    from datasets import Dataset
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    dataset = Dataset.from_list(rows)
    judge_llm, judge_emb = _build_ragas_evaluators(api_key)

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy],
        llm=judge_llm,
        embeddings=judge_emb,
    )

    # RAGAS 0.2.x EvaluationResult shape can vary by minor version; try
    # the common accessors in order.
    scores = result.scores if hasattr(result, "scores") else dict(result)
    if hasattr(scores, "to_pandas"):
        df = scores.to_pandas()
        return float(df["faithfulness"].mean()), float(df["answer_relevancy"].mean())
    if isinstance(scores, dict):
        return (
            float(scores.get("faithfulness", 0.0)),
            float(scores.get("answer_relevancy", 0.0)),
        )
    return float(result["faithfulness"]), float(result["answer_relevancy"])


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def evaluate_pipeline() -> dict[str, float]:
    settings = get_settings()
    api_key = settings.gemini_api_key or settings.llm_api_key
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is required — Gemini provides both embeddings "
            "AND the RAGAS judge."
        )

    rag = RAGService(
        embedder=Embedder(settings),
        llm=CopilotLLM(settings),
        session_factory=async_session_factory,
    )

    # ChatService gets in-process stand-ins for Redis + model_server so
    # the eval doesn't need the full docker-compose stack. The LLM
    # itself talks to real Gemini.
    chat = ChatService(
        llm=CopilotLLM(settings),
        model_client=_NoopModelClient(),
        short_term=_InMemoryShortTerm(),
        system_prompt=load_system_prompt(),
        rag=rag,
        minio=None,
    )

    with GOLDEN_PATH.open() as f:
        golden = json.load(f)
    print(f"loaded {len(golden)} golden entries", file=sys.stderr, flush=True)

    hits: list[float] = []
    rrs: list[float] = []
    ragas_rows: list[dict[str, Any]] = []

    # Synthetic user id — the chat service's write_memory closure binds
    # it via the request, and the in-memory short-term keys off it too.
    # Stable across rows so the in-memory dict stays trivial.
    eval_user_id = uuid4()

    async with async_session_factory() as session:
        # Each row is its own request — wrap each in its own transaction
        # so a single failure doesn't poison the rest. ChatService writes
        # nothing here (write_memory is gated behind the LLM choosing to
        # call it, and the LLM is grounded on RAG context alone).
        for i, entry in enumerate(golden, start=1):
            question = clean_whitespace(entry["question"])
            expected = entry["expected_url"]
            ground_truth = entry["ground_truth"]

            print(
                f"  [{i:>2}/{len(golden)}] expected={expected[-40:]}",
                file=sys.stderr,
                flush=True,
            )

            # Retrieval metrics — dense-only top-10 for clean ranks.
            retrieved_urls = await rag.retrieve_dense_issue_urls(question, limit=10)
            hits.append(hit_at_k(expected, retrieved_urls, k=5))
            rrs.append(reciprocal_rank(expected, retrieved_urls, k=10))

            # Generation — full RAG context (hybrid issues + multi-query
            # docs) for the contexts column RAGAS judges against.
            result = await rag.retrieve_context(question)
            context_chunks = (
                [h.content for h in result.issue_hits]
                + [h.content for h in result.docs_hits]
            )
            if not context_chunks:
                context_chunks = ["(no retrieved context)"]

            # Per-question conversation_id so short-term state doesn't
            # bleed between rows.
            conversation_id = f"eval-{uuid4()}"
            try:
                answer = await chat.process_message(
                    user_id=eval_user_id,
                    conversation_id=conversation_id,
                    user_message=question,
                    session=session,
                )
            except Exception as exc:
                # Don't crash the whole eval on one bad row — surface
                # and treat as an empty answer (RAGAS will score low).
                print(
                    f"     WARN chat failed: {str(exc)[:120]}",
                    file=sys.stderr,
                    flush=True,
                )
                answer = ""

            ragas_rows.append(
                {
                    "question": question,
                    "answer": answer,
                    "contexts": context_chunks,
                    "ground_truth": ground_truth,
                }
            )

    print(f"running RAGAS over {len(ragas_rows)} rows…", file=sys.stderr, flush=True)
    faith, relevancy = run_ragas(ragas_rows, api_key)

    return {
        "hit_at_5": mean(hits),
        "mrr_at_10": mean(rrs),
        "faithfulness": faith,
        "answer_relevancy": relevancy,
    }


def main() -> int:
    if not GOLDEN_PATH.exists():
        print(f"golden set not found: {GOLDEN_PATH}", file=sys.stderr)
        return 1

    metrics = asyncio.run(evaluate_pipeline())

    # The required output format. stdout (not stderr) so it's easy to
    # capture from a pipeline / submission script.
    print(
        f"RAG - hit@5={metrics['hit_at_5']:.4f} | "
        f"MRR@10={metrics['mrr_at_10']:.4f} | "
        f"Faithfulness={metrics['faithfulness']:.4f} | "
        f"Answer relevancy={metrics['answer_relevancy']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

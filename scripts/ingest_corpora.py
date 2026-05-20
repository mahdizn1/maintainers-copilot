#!/usr/bin/env python
"""Ingest the issue + docs corpora into Postgres with text-embedding-004.

What it does:
  1. Reads `data_ml/data/raw/rag_corpus.json` (1000 issues) and
     `data_ml/data/raw/pandas_docs_corpus.json` (29 doc pages).
  2. Formats issues semantically (Issue / Problem / Maintainer Solution
     blocks) and strips Sphinx artifacts from the docs.
  3. Calls Gemini's `text-embedding-004` in batches of 50 — one HTTP
     round-trip per batch — and writes rows to Postgres, committing
     after every batch so partial progress survives a crash.
  4. Idempotent on re-run: issues use `ON CONFLICT (issue_url) DO
     UPDATE`, docs are wiped per `source_url` before re-insert.

How to run (from the repo root, stack already up):
  ```
  docker compose exec api python scripts/ingest_corpora.py
  ```

Flags:
  --reset      drop everything in both tables before ingesting.
  --issues-only / --docs-only   ingest just one corpus.
  --limit N    cap each corpus at N records (smoke / quick reruns).
"""
from __future__ import annotations

import argparse
import ast
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Iterable

# Make the live `app/` source (bind-mounted at /srv inside the API
# container) take precedence over the build-time site-packages copy.
# This script is standalone, so it can't rely on `pip install -e .`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import structlog
from google import genai
from google.genai import types as genai_types
from sqlalchemy import delete, select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert

from app.core.config import get_settings
from app.db.models import DocsCorpus, IssueCorpus
from app.db.session import async_session_factory
from app.domain.enums import IssueLabel
from app.infra.logging import configure_logging

logger = structlog.get_logger(__name__)

# `text-embedding-004` has been retired; gemini-embedding-001 is the
# current GA model. Its native output is 3072-dim but the model is
# Matryoshka, so we truncate to 768 via EmbedContentConfig to match
# `Vector(768)` in the ORM. Bump that AND a migration if we ever
# switch to a different embedding size.
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM = 768
BATCH_SIZE = 50  # one HTTP round-trip per batch.

ISSUES_PATH = Path("data_ml/data/raw/rag_corpus.json")
DOCS_PATH = Path("data_ml/data/raw/pandas_docs_corpus.json")


# ---------------------------------------------------------------------------
# Cleaning + formatting helpers
# ---------------------------------------------------------------------------

_TRIPLE_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")


def _clean_whitespace(text: str) -> str:
    """Normalize line endings and collapse runs of blank lines.

    Keeps paragraph structure (single blank line = paragraph break) but
    kills the long `\r\n\r\n\r\n` runs that GitHub's API hands us.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _TRIPLE_NEWLINE_RE.sub("\n\n", text)
    text = _TRAILING_WS_RE.sub("\n", text)
    return text.strip()


# Sphinx artifacts that show up in the pandas .rst pages.
_DOCS_HEADER_RE = re.compile(r"\{\{\s*header\s*\}\}", re.IGNORECASE)
_RULE_LINE_RE = re.compile(r"^[*=\-~^#]{4,}\s*$", re.MULTILINE)  # ===, ***, ---, ~~~
_SUPPRESS_RE = re.compile(r":suppress:.*$", re.MULTILINE)
_DIRECTIVE_RE = re.compile(r"^\.\.\s+[\w:-]+::.*$", re.MULTILINE)  # `.. ipython::`


def _clean_docs(content: str) -> str:
    """Strip Sphinx artifacts that would otherwise add noise to the vector."""
    content = _DOCS_HEADER_RE.sub("", content)
    content = _RULE_LINE_RE.sub("", content)
    content = _SUPPRESS_RE.sub("", content)
    content = _DIRECTIVE_RE.sub("", content)
    return _clean_whitespace(content)


def _parse_comments(raw: object) -> list[dict]:
    """The corpus stores `maintainer_comments` as a Python-repr string of
    a list of dicts. Parse it safely; degrade to [] on anything weird."""
    if isinstance(raw, list):
        return [c for c in raw if isinstance(c, dict)]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list):
        return []
    return [c for c in parsed if isinstance(c, dict)]


def format_issue(record: dict) -> str:
    """Build a semantic blob from one issue record.

    Headers force the LLM to read the Q&A structure: who asked what,
    what the maintainers said. Without them, embedding quality drops
    because the model can't tell where the problem ends and the
    answer begins.
    """
    title = (record.get("title") or "").strip()
    body = _clean_whitespace(record.get("body") or "")
    comments = _parse_comments(record.get("maintainer_comments"))
    comment_bodies = "\n\n---\n\n".join(
        _clean_whitespace(c.get("body") or "")
        for c in comments
        if c.get("body")
    ).strip() or "(no maintainer responses)"

    return (
        f"Issue: {title}\n\n"
        f"Problem Description:\n{body}\n\n"
        f"Maintainer Solution:\n{comment_bodies}"
    ).strip()


def chunk_doc(content: str, target_chars: int = 1500) -> list[str]:
    """Greedy paragraph chunking up to ~target_chars per chunk.

    text-embedding-004 caps at ~2048 tokens (~8KB); 1500 chars leaves
    plenty of headroom and gives the retriever finer-grained matches.
    """
    if len(content) <= target_chars:
        return [content]

    chunks: list[str] = []
    current = ""
    for paragraph in content.split("\n\n"):
        if not current:
            current = paragraph
        elif len(current) + len(paragraph) + 2 <= target_chars:
            current = f"{current}\n\n{paragraph}"
        else:
            chunks.append(current.strip())
            current = paragraph
    if current.strip():
        chunks.append(current.strip())
    return chunks


def _batched(items: list, size: int) -> Iterable[list]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


# ---------------------------------------------------------------------------
# Embedding (one batch per HTTP call — text-embedding-004 takes a list)
# ---------------------------------------------------------------------------

async def embed_batch(client: genai.Client, texts: list[str]) -> list[list[float]]:
    """One API call, len(texts) embeddings out, same order."""
    if not texts:
        return []
    result = await client.aio.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=genai_types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM),
    )
    embeddings = [list(e.values) for e in result.embeddings]
    # Defensive: the API guarantees order, but verify cardinality.
    if len(embeddings) != len(texts):
        raise RuntimeError(
            f"embedding count mismatch: requested {len(texts)} got {len(embeddings)}"
        )
    return embeddings


# ---------------------------------------------------------------------------
# Issues ingestion
# ---------------------------------------------------------------------------

async def ingest_issues(
    client: genai.Client,
    *,
    limit: int | None = None,
    skip_existing: bool = True,
    sleep_seconds: float = 0.0,
) -> int:
    with ISSUES_PATH.open() as f:
        records: list[dict] = json.load(f)
    if limit is not None:
        records = records[:limit]
    logger.info("issues_loaded", count=len(records), path=str(ISSUES_PATH))

    if skip_existing:
        async with async_session_factory() as session:
            result = await session.execute(select(IssueCorpus.issue_url))
            existing = {row[0] for row in result.all()}
        before = len(records)
        records = [r for r in records if r.get("issue_url") not in existing]
        if before != len(records):
            logger.info(
                "issues_already_ingested_skipped",
                already=before - len(records),
                remaining=len(records),
            )

    formatted = [(record, format_issue(record)) for record in records]
    written = 0

    for batch_idx, batch in enumerate(_batched(formatted, BATCH_SIZE)):
        if batch_idx > 0 and sleep_seconds > 0:
            await asyncio.sleep(sleep_seconds)
        texts = [content for _, content in batch]
        embeddings = await embed_batch(client, texts)

        async with async_session_factory() as session:
            async with session.begin():
                for (record, content), embedding in zip(batch, embeddings):
                    label_str = (record.get("target_label") or "question").strip()
                    try:
                        label = IssueLabel(label_str)
                    except ValueError:
                        logger.warning(
                            "unknown_target_label_falling_back",
                            value=label_str,
                            issue_url=record.get("issue_url"),
                        )
                        label = IssueLabel.QUESTION

                    stmt = (
                        pg_insert(IssueCorpus)
                        .values(
                            issue_url=record["issue_url"],
                            label=label.value,
                            content=content,
                            embedding=embedding,
                        )
                        .on_conflict_do_update(
                            index_elements=["issue_url"],
                            set_={
                                "label": label.value,
                                "content": content,
                                "embedding": embedding,
                            },
                        )
                    )
                    await session.execute(stmt)
        written += len(batch)
        logger.info("issues_batch_committed", batch_size=len(batch), total=written)

    return written


# ---------------------------------------------------------------------------
# Docs ingestion
# ---------------------------------------------------------------------------

async def ingest_docs(
    client: genai.Client,
    *,
    limit: int | None = None,
    sleep_seconds: float = 0.0,
) -> int:
    with DOCS_PATH.open() as f:
        records: list[dict] = json.load(f)
    if limit is not None:
        records = records[:limit]
    logger.info("docs_loaded", count=len(records), path=str(DOCS_PATH))

    # Pre-chunk so batches are uniform regardless of source-doc length.
    chunks: list[tuple[str, int, str]] = []
    for record in records:
        cleaned = _clean_docs(record.get("content") or "")
        if not cleaned:
            continue
        for idx, chunk in enumerate(chunk_doc(cleaned)):
            chunks.append((record["source_url"], idx, chunk))
    logger.info("docs_chunks_produced", chunk_count=len(chunks))

    # Replace-on-re-run semantics: drop all chunks for source URLs we're
    # about to re-ingest. Cheaper than per-row upsert and there's no
    # natural unique key (source_url, chunk_id) collisions can come from
    # changed chunk boundaries.
    source_urls = sorted({s for s, _, _ in chunks})
    if source_urls:
        async with async_session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(DocsCorpus).where(
                        DocsCorpus.source_url.in_(source_urls)
                    )
                )
        logger.info("docs_old_chunks_cleared", source_count=len(source_urls))

    written = 0
    for batch_idx, batch in enumerate(_batched(chunks, BATCH_SIZE)):
        if batch_idx > 0 and sleep_seconds > 0:
            await asyncio.sleep(sleep_seconds)
        texts = [c[2] for c in batch]
        embeddings = await embed_batch(client, texts)
        async with async_session_factory() as session:
            async with session.begin():
                session.add_all(
                    DocsCorpus(
                        source_url=src,
                        chunk_id=chunk_id,
                        content=content,
                        embedding=embedding,
                    )
                    for (src, chunk_id, content), embedding in zip(batch, embeddings)
                )
        written += len(batch)
        logger.info("docs_batch_committed", batch_size=len(batch), total=written)

    return written


# ---------------------------------------------------------------------------
# Reset helper
# ---------------------------------------------------------------------------

async def reset_tables() -> None:
    """Hard reset both corpora. Used with --reset."""
    async with async_session_factory() as session:
        async with session.begin():
            # TRUNCATE is faster than DELETE for table-wipes and resets
            # any sequence state too.
            await session.execute(text("TRUNCATE issue_corpus, docs_corpus"))
    logger.info("corpora_truncated")


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reset", action="store_true", help="TRUNCATE both tables first.")
    p.add_argument(
        "--issues-only", action="store_true", help="Skip the docs corpus."
    )
    p.add_argument("--docs-only", action="store_true", help="Skip the issues corpus.")
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Cap each corpus at N records (debug / smoke).",
    )
    p.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.0,
        help=(
            "Sleep this many seconds between batches. Use ~60 on the "
            "Gemini free tier (30K TPM cap) so a 50-content batch doesn't "
            "blow through the quota."
        ),
    )
    p.add_argument(
        "--reembed",
        action="store_true",
        help=(
            "Re-embed issues that are already in the DB (default skips "
            "them to save quota on resume runs)."
        ),
    )
    return p.parse_args()


async def main() -> int:
    args = parse_args()
    settings = get_settings()
    configure_logging(settings)

    api_key = settings.gemini_api_key or settings.llm_api_key
    if not api_key:
        logger.error("ingest_missing_gemini_api_key")
        return 1

    client = genai.Client(api_key=api_key)

    if args.reset:
        await reset_tables()

    issue_count = 0
    docs_count = 0

    if not args.docs_only:
        issue_count = await ingest_issues(
            client,
            limit=args.limit,
            skip_existing=not args.reembed,
            sleep_seconds=args.sleep_seconds,
        )
    if not args.issues_only:
        docs_count = await ingest_docs(
            client, limit=args.limit, sleep_seconds=args.sleep_seconds
        )

    logger.info("ingest_complete", issues=issue_count, docs=docs_count)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

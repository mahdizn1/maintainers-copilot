#!/usr/bin/env python
"""Phase 1 of automated golden-set curation: judge every corpus row.

Walks the chosen corpus, asks a Gemini Flash judge to rate each row
against the rubric in `prompts/golden_judge_rubric.md`, and appends
each verdict as one JSON line to the per-target `_judgments.jsonl`
file. Phase 2 (`scripts/select_goldens.py`) consumes those judgments
and writes the final golden sets.

## Why Gemini instead of Claude

We previously drove this with `claude-agent-sdk` on Haiku 4.5. At
~45s per call and ~$6 of subscription credits per 1000-row pass, a
single curation cycle was ~12h of wall-clock. Gemini 2.0 Flash Lite
is roughly 10x cheaper per token and ~20x faster per call; combined
with the asyncio.Semaphore concurrency below, a full 1000-row pass
finishes in single-digit minutes for well under a dollar.

## Resumability

Verdicts append to the per-target `_judgments.jsonl` as soon as they
land — a crash mid-run only loses the in-flight calls. Re-running
the script skips any `issue_url` already present in the file, so
you can interrupt freely.

## Auth

`GEMINI_API_KEY` must be set in the environment (read directly by
`google.genai.Client`). The same key the FastAPI app uses works.

## Usage

    .venv/bin/python scripts/judge_golden_candidates.py --target rag
    .venv/bin/python scripts/judge_golden_candidates.py --target classifier \\
        --concurrency 8 --limit 200
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

try:
    from google import genai
    from google.genai import types
    # The actual error class moved across genai SDK versions; catch
    # any provider exception that carries a status code.
    from google.genai import errors as genai_errors  # type: ignore[attr-defined]
except ImportError as exc:
    print(
        "google-genai not installed. Run: "
        "uv pip install --python .venv/bin/python -e '.[dev]'",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc

_REPO_ROOT = Path(__file__).resolve().parent.parent
RUBRIC_PATH = _REPO_ROOT / "prompts" / "golden_judge_rubric.md"

# Two targets, two sources, two judgments files. Per the curation
# spec: the classifier golden MUST come from the held-out test split
# (no leakage from training data), while the RAG golden comes from
# the same corpus the chatbot recalls against.
TARGETS = {
    "rag": {
        "source": _REPO_ROOT / "data_ml" / "data" / "raw" / "rag_corpus.json",
        "output": _REPO_ROOT
        / "data_ml" / "data" / "golden_sets" / "_rag_judgments.jsonl",
    },
    "classifier": {
        "source": _REPO_ROOT / "data_ml" / "data" / "raw" / "test_fixed.json",
        "output": _REPO_ROOT
        / "data_ml" / "data" / "golden_sets" / "_classifier_judgments.jsonl",
    },
}

DEFAULT_MODEL: str = "gemini-2.5-flash-lite"
DEFAULT_CONCURRENCY: int = 10

# Retry budget for transient 429s / 5xx. Most Flash-Lite hiccups
# clear on the first retry; the cap exists so a sustained outage
# doesn't burn forever.
MAX_RETRIES: int = 5
INITIAL_BACKOFF_SECONDS: float = 2.0


# ---------------------------------------------------------------------------
# JSONL persistence
# ---------------------------------------------------------------------------

def load_judgments_index(output_path: Path) -> set[str]:
    """Set of issue_urls we've already judged (for resume)."""
    if not output_path.exists():
        return set()
    seen: set[str] = set()
    with output_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(json.loads(line)["issue_url"])
            except (json.JSONDecodeError, KeyError):
                continue
    return seen


def append_judgment(verdict: dict[str, Any], output_path: Path) -> None:
    """Atomic-enough append. Holds the write lock at the caller via a
    module-level asyncio.Lock so concurrent coroutines don't interleave
    half-written lines."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a") as f:
        f.write(json.dumps(verdict, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# Prompt + parsing
# ---------------------------------------------------------------------------

def build_row_prompt(record: dict) -> str:
    """One-row payload — the rubric is the system instruction; this is
    the user message the judge sees per call."""
    return json.dumps(
        {
            "issue_url": record.get("issue_url"),
            "title": record.get("title"),
            "body": record.get("body"),
            "target_label": record.get("target_label"),
            "maintainer_comments": record.get("maintainer_comments"),
        },
        ensure_ascii=False,
    )


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_judgment(raw: str) -> dict[str, Any]:
    """Pull the JSON object out of the judge's reply.

    The rubric says "JSON only" but models sometimes add a code fence
    or a stray sentence. Strip the fence; regex-grab the first balanced
    object.
    """
    stripped = raw.strip()
    if stripped.startswith("```"):
        # ```json\n{...}\n```
        inner = stripped.split("\n", 1)[1].rsplit("```", 1)[0]
        stripped = inner.strip()
    m = _JSON_OBJECT_RE.search(stripped)
    if not m:
        raise ValueError(f"no JSON object in reply: {raw!r}")
    return json.loads(m.group(0))


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------

async def judge_one(
    client: "genai.Client",
    record: dict,
    model: str,
    rubric: str,
) -> dict[str, Any]:
    """Judge one record. Returns the verdict dict (issue_url + scores).

    Retries on transient API errors (rate limits, 5xx). On a final
    failure or a non-JSON reply, returns a structured "parse_failed"
    verdict rather than raising — the orchestrator should keep going.
    """
    config = types.GenerateContentConfig(
        system_instruction=rubric,
        temperature=0.0,
        # Tight JSON output budget — the rubric verdicts are tiny.
        max_output_tokens=512,
        response_mime_type="application/json",
    )
    prompt = build_row_prompt(record)

    backoff = INITIAL_BACKOFF_SECONDS
    last_exc: Exception | None = None
    for attempt in range(MAX_RETRIES):
        try:
            response = await client.aio.models.generate_content(
                model=model,
                contents=prompt,
                config=config,
            )
            raw_reply = response.text or ""
            verdict = parse_judgment(raw_reply)
            verdict["issue_url"] = record["issue_url"]
            verdict["target_label"] = record.get("target_label")
            return verdict
        except (ValueError, json.JSONDecodeError) as exc:
            # Non-JSON reply — surface and continue (no point retrying;
            # same prompt will likely produce same junk).
            return {
                "issue_url": record["issue_url"],
                "qualifies": False,
                "classifier": {"score": 0, "reason": f"parse_failed: {exc}"},
                "rag": {"score": 0, "reason": f"parse_failed: {exc}"},
                "_raw_reply_truncated": (response.text or "")[:500]
                if "response" in locals() else "",
            }
        except Exception as exc:
            last_exc = exc
            # genai_errors.APIError carries .code; transient codes get retried.
            code = getattr(exc, "code", None)
            is_transient = isinstance(exc, getattr(genai_errors, "APIError", ())) and (
                code is None or code == 429 or (isinstance(code, int) and 500 <= code < 600)
            )
            if not is_transient or attempt == MAX_RETRIES - 1:
                break
            await asyncio.sleep(backoff)
            backoff *= 2

    return {
        "issue_url": record["issue_url"],
        "qualifies": False,
        "classifier": {"score": 0, "reason": f"api_failed: {last_exc}"},
        "rag": {"score": 0, "reason": f"api_failed: {last_exc}"},
    }


async def judge_all(
    client: "genai.Client",
    pending: list[dict],
    *,
    output_path: Path,
    model: str,
    rubric: str,
    concurrency: int,
    limit: int | None,
) -> int:
    """Fan out `pending` over a bounded semaphore. Append verdicts as
    they land; print one line per completion for live progress.
    """
    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    counter = {"done": 0}
    started_at = time.monotonic()

    async def _bounded(record: dict) -> None:
        async with sem:
            verdict = await judge_one(client, record, model, rubric)
        async with write_lock:
            append_judgment(verdict, output_path)
            counter["done"] += 1
            n = counter["done"]
            url_tail = verdict["issue_url"][-40:]
            rate = n / max(time.monotonic() - started_at, 1e-6)
            print(
                f"  [{n:>4}/{len(pending)}] {url_tail:<40}  "
                f"q={verdict.get('qualifies')}  "
                f"cls={verdict.get('classifier', {}).get('score')}  "
                f"rag={verdict.get('rag', {}).get('score')}  "
                f"({rate:.1f}/s)",
                file=sys.stderr,
                flush=True,
            )

    # `limit` caps NEW judgments — chop the input rather than tracking
    # mid-flight so concurrency stays clean.
    if limit is not None:
        pending = pending[:limit]

    await asyncio.gather(*(_bounded(r) for r in pending))
    return counter["done"]


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--target",
        required=True,
        choices=list(TARGETS.keys()),
        help=(
            "Which golden to judge for. `rag` reads from rag_corpus.json "
            "and writes to _rag_judgments.jsonl. `classifier` reads from "
            "test_fixed.json (the held-out test split — never the training "
            "data) and writes to _classifier_judgments.jsonl."
        ),
    )
    p.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=(
            f"Gemini model name. Default {DEFAULT_MODEL!r}. Flash-Lite is "
            f"the cheap fast judge; bump to gemini-2.5-flash if you need "
            f"stricter rubric adherence."
        ),
    )
    p.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=(
            f"Max in-flight judge calls. Default {DEFAULT_CONCURRENCY}. "
            f"Bump for paid-tier quotas; lower if you hit 429s."
        ),
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after judging N NEW rows (skipping resumed). For dry-runs.",
    )
    p.add_argument(
        "--restart",
        action="store_true",
        help="Delete the existing judgments file before starting. Burns tokens.",
    )
    return p.parse_args()


async def main() -> int:
    args = parse_args()

    target = TARGETS[args.target]
    source_path = target["source"]
    output_path = target["output"]

    if not source_path.exists():
        print(f"source not found: {source_path}", file=sys.stderr)
        return 1
    if not RUBRIC_PATH.exists():
        print(f"rubric not found: {RUBRIC_PATH}", file=sys.stderr)
        return 1
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "GEMINI_API_KEY not set — the google-genai client needs it. "
            "`export GEMINI_API_KEY=...` (same key the FastAPI app uses).",
            file=sys.stderr,
        )
        return 1

    rubric = RUBRIC_PATH.read_text()
    with source_path.open() as f:
        corpus = json.load(f)

    if args.restart and output_path.exists():
        output_path.unlink()
    already_judged = load_judgments_index(output_path)

    pending = [r for r in corpus if r.get("issue_url") not in already_judged]
    print(
        f"target={args.target}  source={source_path.name}  "
        f"size={len(corpus)}  already_judged={len(already_judged)}  "
        f"pending={len(pending)}  model={args.model}  "
        f"concurrency={args.concurrency}",
        file=sys.stderr,
        flush=True,
    )

    if not pending:
        print("nothing to judge", file=sys.stderr)
        return 0

    client = genai.Client()  # reads GEMINI_API_KEY from env
    started_at = time.monotonic()
    judged = await judge_all(
        client,
        pending,
        output_path=output_path,
        model=args.model,
        rubric=rubric,
        concurrency=args.concurrency,
        limit=args.limit,
    )
    elapsed = time.monotonic() - started_at

    print(
        f"done. judged {judged} new rows in {elapsed:.1f}s "
        f"({judged / max(elapsed, 1e-6):.1f}/s). total on disk: "
        f"{len(load_judgments_index(output_path))}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

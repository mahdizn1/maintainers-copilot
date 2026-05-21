#!/usr/bin/env python
"""Bootstrap a tiny golden set for the RAG eval suite.

Samples N (default 5) issues from data_ml/data/raw/rag_corpus.json and
writes them to data_ml/data/golden_sets/rag_golden_set.json in the
shape expected by tests/evaluate_rag.py:

    [
      {
        "question": "<title> <body>",
        "ground_truth": "<concatenated maintainer comments>",
        "expected_url": "<issue_url>",
      },
      ...
    ]

Deterministic across runs via a fixed `--seed` (default 0) so eval
diffs are comparable between commits.

Run from the repo root:
    .venv/bin/python scripts/generate_temp_golden.py
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import sys
from pathlib import Path

CORPUS_PATH = Path("data_ml/data/raw/rag_corpus.json")
GOLDEN_PATH = Path("data_ml/data/golden_sets/rag_golden_set.json")


def _parse_comments(raw: object) -> list[dict]:
    """`maintainer_comments` is a Python-repr string in the corpus."""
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


def _comment_text(comments: list[dict]) -> str:
    bodies = [c.get("body", "").strip() for c in comments]
    return "\n\n---\n\n".join(b for b in bodies if b)


def build_entry(record: dict) -> dict:
    title = (record.get("title") or "").strip()
    body = (record.get("body") or "").strip()
    question = f"{title}\n\n{body}" if title else body

    comments = _parse_comments(record.get("maintainer_comments"))
    ground_truth = _comment_text(comments) or "(no maintainer response on file)"

    return {
        "question": question,
        "ground_truth": ground_truth,
        "expected_url": record["issue_url"],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-n", "--num", type=int, default=5, help="How many to sample.")
    p.add_argument("--seed", type=int, default=0, help="RNG seed for reproducibility.")
    p.add_argument(
        "--require-comments",
        action="store_true",
        help=(
            "Only sample issues that actually have maintainer comments. "
            "Useful when you want non-trivial ground_truth strings."
        ),
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    with CORPUS_PATH.open() as f:
        corpus = json.load(f)

    pool = corpus
    if args.require_comments:
        pool = [
            r for r in corpus if _parse_comments(r.get("maintainer_comments"))
        ]

    if len(pool) < args.num:
        print(
            f"only {len(pool)} eligible records — need {args.num}", file=sys.stderr
        )
        return 1

    rng = random.Random(args.seed)
    sample = rng.sample(pool, args.num)
    entries = [build_entry(r) for r in sample]

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GOLDEN_PATH.open("w") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)

    print(f"wrote {len(entries)} entries → {GOLDEN_PATH}")
    for e in entries:
        print(f"  - {e['expected_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Bootstrap a tiny golden set for the RAG eval suite.

Samples N (default 5) issues from data_ml/data/raw/rag_corpus.json and
writes them to data_ml/data/golden_sets/rag_golden_set.json in the
shape expected by tests/evaluate_rag.py:

    [
      {
        "question": "<title>\\n\\n<cleaned body>",
        "ground_truth": "<concatenated, cleaned maintainer comments>",
        "expected_url": "<issue_url>",
      },
      ...
    ]

**Preprocessing parity.** The text written here is normalized with
`app.services.corpus_text.clean_whitespace` so it matches what the
ingestion pipeline indexed. Without this, the eval embeds `\\r\\n`-
littered query text against a corpus whose `\\r\\n` was stripped — same
content, drifting vectors.

Deterministic across runs via a fixed `--seed` (default 0) so eval
diffs are comparable between commits.

Run from the repo root:
    .venv/bin/python scripts/generate_temp_golden.py
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

# Project root on sys.path so `app.services.*` resolves when run as a script.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from app.services.corpus_text import (  # noqa: E402
    clean_whitespace,
    join_comment_bodies,
    parse_comments,
)

CORPUS_PATH = Path("data_ml/data/raw/rag_corpus.json")
GOLDEN_PATH = Path("data_ml/data/golden_sets/rag_golden_set.json")


def build_entry(record: dict) -> dict:
    """Build one golden-set row with the SAME whitespace contract the
    corpus content was indexed under (CRLF normalized, blank-line runs
    collapsed, trailing whitespace trimmed)."""
    title = (record.get("title") or "").strip()
    body = clean_whitespace(record.get("body") or "")
    question = f"{title}\n\n{body}" if title else body

    comments = parse_comments(record.get("maintainer_comments"))
    ground_truth = join_comment_bodies(comments) or "(no maintainer response on file)"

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
        pool = [r for r in corpus if parse_comments(r.get("maintainer_comments"))]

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

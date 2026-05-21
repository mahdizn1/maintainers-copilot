#!/usr/bin/env python
"""Bootstrap the classifier evaluation golden set.

Samples N=25 issues and writes them to
`data_ml/data/golden_sets/classifier_golden_set.json` in the shape
expected by `tests/evaluate_classifier.py`:

    [
      {"title": "...", "body": "...", "target_label": "bug"},
      ...
    ]

**WARNING — bootstrap quality, not real eval data.**
We sample from `rag_corpus.json` because there's no committed
train/val/test split yet. That file very likely overlaps with the
classifier's training corpus, so the macro-F1 measured against it
will be optimistic. Once a hand-curated `val.json` exists, swap the
`--source` flag and re-run.

Usage:
    .venv/bin/python scripts/generate_classifier_golden.py [-n 25] [--seed 1]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

DEFAULT_SOURCE = Path("data_ml/data/raw/val.json")
FALLBACK_SOURCE = Path("data_ml/data/raw/rag_corpus.json")
GOLDEN_PATH = Path("data_ml/data/golden_sets/classifier_golden_set.json")
VALID_LABELS = {"bug", "docs", "feature", "question"}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("-n", "--num", type=int, default=25, help="How many to sample.")
    p.add_argument("--seed", type=int, default=1, help="RNG seed for reproducibility.")
    p.add_argument(
        "--source",
        type=Path,
        default=None,
        help=(
            "Source JSON to sample from. Defaults to data_ml/data/raw/val.json, "
            "falling back to data_ml/data/raw/rag_corpus.json with a warning."
        ),
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    source = args.source
    if source is None:
        if DEFAULT_SOURCE.exists():
            source = DEFAULT_SOURCE
        else:
            source = FALLBACK_SOURCE
            print(
                f"WARNING: {DEFAULT_SOURCE} not found; sampling from "
                f"{FALLBACK_SOURCE} instead. The classifier likely trained on "
                f"this data, so macro-F1 will be optimistic.",
                file=sys.stderr,
            )

    if not source.exists():
        print(f"source not found: {source}", file=sys.stderr)
        return 1

    with source.open() as f:
        records = json.load(f)
    if not isinstance(records, list):
        print(f"expected a JSON list, got {type(records).__name__}", file=sys.stderr)
        return 1

    # Filter to records that have all three fields and a valid label.
    eligible = [
        r for r in records
        if r.get("title") and r.get("body") and r.get("target_label") in VALID_LABELS
    ]
    if len(eligible) < args.num:
        print(
            f"only {len(eligible)} eligible records — need {args.num}",
            file=sys.stderr,
        )
        return 1

    rng = random.Random(args.seed)
    sample = rng.sample(eligible, args.num)
    entries = [
        {
            "title": r["title"],
            "body": r["body"],
            "target_label": r["target_label"],
        }
        for r in sample
    ]

    GOLDEN_PATH.parent.mkdir(parents=True, exist_ok=True)
    with GOLDEN_PATH.open("w") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)

    print(f"wrote {len(entries)} entries → {GOLDEN_PATH}")
    # Quick distribution check so we notice if the sample is degenerate.
    counts: dict[str, int] = {}
    for e in entries:
        counts[e["target_label"]] = counts.get(e["target_label"], 0) + 1
    for lbl in sorted(VALID_LABELS):
        print(f"  {lbl:<10} {counts.get(lbl, 0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

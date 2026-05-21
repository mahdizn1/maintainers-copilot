#!/usr/bin/env python
"""Phase 2 of automated golden-set curation: pick the top-25 per category.

Reads `_judgments.jsonl` (produced by `judge_golden_candidates.py`),
sorts by score per category, picks the top-25 distinct examples for
each, and writes:

  * `data_ml/data/golden_sets/classifier_golden_set.json`
       — { title, body, target_label, _judge_reason }
  * `data_ml/data/golden_sets/rag_golden_set.json`
       — { question, ground_truth, expected_url, _judge_reason }

Pure offline work — no LLM calls, no token cost. Deterministic given
the same judgments file.

## Selection rules

  * Classifier set is **label-balanced** as much as the pool allows
    (target: ~6 per label for 25 total across 4 labels).
  * RAG set is purely top-25 by `rag.score`. (The judge's rubric
    already biases toward variety of query shapes.)
  * Ties broken by issue_url for determinism.
  * Disqualified rows (`qualifies=false` or per-category `score=0`)
    are skipped.

## Usage

    .venv/bin/python scripts/select_goldens.py
    .venv/bin/python scripts/select_goldens.py --n 25 --rag-only
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

# Project root on sys.path so app.services.* resolves when run directly.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app.services.corpus_text import (  # noqa: E402
    clean_whitespace,
    join_comment_bodies,
    parse_comments,
)

RAG_CORPUS_PATH = _REPO_ROOT / "data_ml" / "data" / "raw" / "rag_corpus.json"
CLF_CORPUS_PATH = _REPO_ROOT / "data_ml" / "data" / "raw" / "test_fixed.json"

RAG_JUDGMENTS_PATH = (
    _REPO_ROOT / "data_ml" / "data" / "golden_sets" / "_rag_judgments.jsonl"
)
CLF_JUDGMENTS_PATH = (
    _REPO_ROOT / "data_ml" / "data" / "golden_sets" / "_classifier_judgments.jsonl"
)

CLASSIFIER_OUT = (
    _REPO_ROOT / "data_ml" / "data" / "golden_sets" / "classifier_golden_set.json"
)
RAG_OUT = _REPO_ROOT / "data_ml" / "data" / "golden_sets" / "rag_golden_set.json"

VALID_LABELS = ("bug", "docs", "feature", "question")


def load_judgments(path: Path) -> list[dict[str, Any]]:
    """Returns one verdict per distinct issue_url.

    Source corpora can have duplicate rows (test_fixed.json has 23
    duplicate URLs out of 374); dedup at load time so the same issue
    can't land in the golden set twice. First-seen wins.
    """
    if not path.exists():
        print(f"judgments not found: {path}", file=sys.stderr)
        print(
            "Run scripts/judge_golden_candidates.py first "
            "(--target rag or --target classifier).",
            file=sys.stderr,
        )
        sys.exit(1)
    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                verdict = json.loads(line)
            except json.JSONDecodeError:
                continue
            url = verdict.get("issue_url")
            if not url or url in seen:
                continue
            seen.add(url)
            out.append(verdict)
    return out


def index_corpus(path: Path) -> dict[str, dict[str, Any]]:
    """issue_url → corpus record."""
    with path.open() as f:
        return {r["issue_url"]: r for r in json.load(f)}


def select_classifier(
    judgments: list[dict[str, Any]],
    corpus: dict[str, dict[str, Any]],
    n: int,
) -> list[dict[str, Any]]:
    """Label-balanced top-N by classifier score.

    Greedy round-robin across labels, picking each label's
    highest-scored candidate not yet chosen, until we have N.
    """
    # Group qualifying judgments by their record's target_label.
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for j in judgments:
        if not j.get("qualifies"):
            continue
        score = j.get("classifier", {}).get("score") or 0
        if score <= 0:
            continue
        record = corpus.get(j["issue_url"])
        if record is None:
            continue
        label = record.get("target_label")
        if label not in VALID_LABELS:
            continue
        by_label[label].append(j)

    # Sort each label's pool: highest score first, ties by issue_url.
    for label in by_label:
        by_label[label].sort(
            key=lambda j: (-j["classifier"]["score"], j["issue_url"])
        )

    # Round-robin pull until we hit n.
    picked: list[dict[str, Any]] = []
    cursors = {label: 0 for label in VALID_LABELS}
    while len(picked) < n:
        added_this_pass = 0
        for label in VALID_LABELS:
            if len(picked) >= n:
                break
            cursor = cursors[label]
            pool = by_label.get(label, [])
            if cursor < len(pool):
                picked.append(pool[cursor])
                cursors[label] = cursor + 1
                added_this_pass += 1
        if added_this_pass == 0:
            break  # all pools exhausted

    # Build the final golden-set rows.
    out: list[dict[str, Any]] = []
    for j in picked:
        rec = corpus[j["issue_url"]]
        out.append(
            {
                "title": rec["title"],
                "body": rec["body"],
                "target_label": rec["target_label"],
                "_judge_reason": j["classifier"].get("reason", ""),
            }
        )
    return out


def select_rag(
    judgments: list[dict[str, Any]],
    corpus: dict[str, dict[str, Any]],
    n: int,
) -> list[dict[str, Any]]:
    """Top-N by rag score. No label balancing — variety is the judge's job."""
    qualifying = [
        j for j in judgments
        if j.get("qualifies") and (j.get("rag", {}).get("score") or 0) > 0
    ]
    qualifying.sort(
        key=lambda j: (-j["rag"]["score"], j["issue_url"])
    )
    picked = qualifying[:n]

    out: list[dict[str, Any]] = []
    for j in picked:
        rec = corpus.get(j["issue_url"])
        if rec is None:
            continue
        title = (rec.get("title") or "").strip()
        body = clean_whitespace(rec.get("body") or "")
        question = f"{title}\n\n{body}" if title else body
        comments = parse_comments(rec.get("maintainer_comments"))
        ground_truth = (
            join_comment_bodies(comments) or "(no maintainer response on file)"
        )
        out.append(
            {
                "question": question,
                "ground_truth": ground_truth,
                "expected_url": rec["issue_url"],
                "_judge_reason": j["rag"].get("reason", ""),
            }
        )
    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--n",
        type=int,
        default=40,
        help=(
            "Examples per category. Default 40 so the human can hand-trim "
            "to ~25. Classifier uses label-balanced round-robin: with the "
            "labels in test_fixed.json (bug=233, docs=90, feature=47, "
            "question=4), --n 40 yields ~12/12/12/4."
        ),
    )
    p.add_argument("--classifier-only", action="store_true")
    p.add_argument("--rag-only", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not args.rag_only:
        clf_judgments = load_judgments(CLF_JUDGMENTS_PATH)
        clf_corpus = index_corpus(CLF_CORPUS_PATH)
        qual = sum(1 for j in clf_judgments if j.get("qualifies"))
        print(
            f"classifier judgments: {len(clf_judgments)} "
            f"(qualifying: {qual})",
            file=sys.stderr,
        )
        classifier_set = select_classifier(clf_judgments, clf_corpus, args.n)
        CLASSIFIER_OUT.parent.mkdir(parents=True, exist_ok=True)
        with CLASSIFIER_OUT.open("w") as f:
            json.dump(classifier_set, f, indent=2, ensure_ascii=False)
        dist: dict[str, int] = defaultdict(int)
        for row in classifier_set:
            dist[row["target_label"]] += 1
        print(
            f"classifier → {len(classifier_set)} rows ({dict(dist)}) "
            f"→ {CLASSIFIER_OUT}",
            file=sys.stderr,
        )

    if not args.classifier_only:
        rag_judgments = load_judgments(RAG_JUDGMENTS_PATH)
        rag_corpus = index_corpus(RAG_CORPUS_PATH)
        qual = sum(1 for j in rag_judgments if j.get("qualifies"))
        print(
            f"rag judgments: {len(rag_judgments)} "
            f"(qualifying: {qual})",
            file=sys.stderr,
        )
        rag_set = select_rag(rag_judgments, rag_corpus, args.n)
        RAG_OUT.parent.mkdir(parents=True, exist_ok=True)
        with RAG_OUT.open("w") as f:
            json.dump(rag_set, f, indent=2, ensure_ascii=False)
        print(f"rag → {len(rag_set)} rows → {RAG_OUT}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    sys.exit(main())

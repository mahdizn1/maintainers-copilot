#!/usr/bin/env python
"""LLM-as-classifier baseline for the 3-way comparison in DECISIONS.md.

Drives a Gemini Flash call per record and scores Macro-F1 against the
project's held-out test split. This is the "LLM zero-shot" column in
the comparison vs. the trained Random Forest (model_server) and any
other baselines we ship.

## Substitutions vs. the original spec

* **Data path**: `data/test.json` doesn't exist in this repo. The real
  held-out split is `data_ml/data/raw/test_fixed_deduped.json` (351
  records) — the deduped version the v3 model cards are scored on, so
  the printed F1 is directly comparable to ADR-5's classical / CodeBERT
  numbers. (`test_fixed.json` is the older non-deduped split.)
* **Model**: `gemini-1.5-flash` was retired by Google in 2026 and
  returns 404 for every variant (`flash`, `flash-001`, `flash-002`,
  `flash-latest`). We substitute `gemini-2.5-flash-lite` — the cheapest
  current Flash, same family the model_server uses for its other
  helper-class LLM calls. (`gemini-2.0-flash` is grandfathered to keys
  created before Google's cutoff but 404s on this key.)

## Rate limiting

The Gemini free tier is 15 RPM = one call every 4 seconds. We honor
that with a literal `time.sleep(SLEEP_BETWEEN_CALLS)` in the loop. On
paid tier this is overly cautious — drop the constant if you have
headroom. With sleep + ~1s per call, 350 records ≈ 30 minutes.

## Usage

    .venv/bin/python scripts/eval_llm_classifier.py
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

try:
    from google import genai
    from google.genai import types
except ImportError as exc:
    print("google-genai not installed: pip install -e '.[dev]'", file=sys.stderr)
    raise SystemExit(2) from exc

try:
    from sklearn.metrics import f1_score
except ImportError as exc:
    print("scikit-learn not installed: pip install -e '.[dev]'", file=sys.stderr)
    raise SystemExit(2) from exc


_REPO_ROOT = Path(__file__).resolve().parent.parent
# Deduped split — matches the support behind model_card_classical_v3 and
# model_card_codebert_v3, so the LLM number lands apples-to-apples
# against the trained models in ADR-5.
DATA_PATH = _REPO_ROOT / "data_ml" / "data" / "raw" / "test_fixed_deduped.json"

# Tunables. The deduped split is 351 rows so LIMIT just covers all of
# them. Drop SLEEP_BETWEEN_CALLS to 0 if you're on a paid tier.
MODEL: str = "gemini-2.5-flash-lite"
LIMIT: int = 351
SLEEP_BETWEEN_CALLS: float = 4.0  # 15 RPM ⇒ 60/15 = 4s spacing

# The fixed label set the classifier must choose from. Order matters
# only for the F1 macro-averaging printout — sklearn handles label sets
# internally.
LABELS: tuple[str, ...] = ("bug", "feature", "docs", "question")

PROMPT_TEMPLATE = """Classify the following GitHub issue into EXACTLY one of these labels:
- bug
- feature
- docs
- question

Reply with ONLY the single-word label, lowercase, no punctuation.

TITLE: {title}

BODY:
{body}"""


_LABEL_RE = re.compile(r"\b(bug|feature|docs|question)\b", re.IGNORECASE)


def parse_label(reply: str) -> str | None:
    """Pull the first valid label out of the model's reply.

    Models occasionally add a stray sentence ("This is a bug because…")
    even when told to reply with one word. Grab the first match and
    lowercase it; return None if nothing matched (we count those as
    errors, predicted as the most common class for sklearn's sake).
    """
    if not reply:
        return None
    m = _LABEL_RE.search(reply)
    return m.group(1).lower() if m else None


def classify_one(client: "genai.Client", title: str, body: str) -> str | None:
    prompt = PROMPT_TEMPLATE.format(title=title or "(empty)", body=body or "(empty)")
    try:
        response = client.models.generate_content(
            model=MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=8,  # the answer is one token; cap aggressively
            ),
        )
    except Exception as exc:
        # API failures are non-fatal for the eval — surface and continue.
        print(f"  WARN api failed: {str(exc)[:100]}", file=sys.stderr, flush=True)
        return None
    return parse_label((response.text or "").strip())


def main() -> int:
    if not os.environ.get("GEMINI_API_KEY"):
        print("GEMINI_API_KEY not set in env", file=sys.stderr)
        return 1
    if not DATA_PATH.exists():
        print(f"test set not found: {DATA_PATH}", file=sys.stderr)
        return 1

    with DATA_PATH.open() as f:
        records = json.load(f)

    if len(records) > LIMIT:
        records = records[:LIMIT]
    print(
        f"loaded {len(records)} records  model={MODEL}  sleep={SLEEP_BETWEEN_CALLS}s",
        file=sys.stderr,
        flush=True,
    )

    client = genai.Client()  # reads GEMINI_API_KEY

    y_true: list[str] = []
    y_pred: list[str] = []
    started_at = time.monotonic()

    for i, rec in enumerate(records, start=1):
        true_label = rec.get("target_label")
        if true_label not in LABELS:
            # Skip rows the trained-model eval also skips — keeps both
            # baselines apples-to-apples.
            continue

        predicted = classify_one(client, rec.get("title", ""), rec.get("body", ""))
        # When the LLM fails to return a usable label, count it as an
        # error by attributing it to a label that won't match the true
        # one (use a sentinel; F1 averaging handles this cleanly).
        if predicted is None:
            predicted = "_invalid_"

        y_true.append(true_label)
        y_pred.append(predicted)

        elapsed = time.monotonic() - started_at
        print(
            f"  [{i:>3}/{len(records)}] true={true_label:<8} "
            f"pred={predicted:<10} ({elapsed:.0f}s elapsed)",
            file=sys.stderr,
            flush=True,
        )
        time.sleep(SLEEP_BETWEEN_CALLS)

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=list(LABELS),
        average="macro",
        zero_division=0,
    )

    # The required output format. Print to stdout (not stderr) so it's
    # easy to capture from a pipeline.
    print(f"Classification - LLM: F1={macro_f1:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""3-way classifier evaluation suite.

Reads `data_ml/data/golden_sets/classifier_golden_set.json`, evaluates
the deployed Random Forest on it, runs placeholder evaluations for the
yet-to-be-implemented DL and LLM baselines, builds one combined report,
uploads to MinIO, and gates CI on the deployed model's macro-F1.

Not a pytest file (no `test_*` prefix) — sibling to `evaluate_rag.py`,
invoked directly by `.github/workflows/eval_ci.yml`.

Run locally:
    python tests/evaluate_classifier.py

Exits 0 if the deployed model's macro-F1 meets the threshold; 1 if it
trips the gate. MinIO upload failures are soft — they don't mask a
metric pass.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Make the project root importable so `app.*` resolves when this is
# invoked as a script from any cwd.
_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import joblib  # noqa: E402
import structlog  # noqa: E402
import yaml  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    classification_report,
    confusion_matrix,
    f1_score,
)

from app.core.config import get_settings  # noqa: E402
from app.infra.logging import configure_logging  # noqa: E402
from app.infra.minio_client import MinioClient  # noqa: E402

logger = structlog.get_logger(__name__)

GOLDEN_PATH = Path("data_ml/data/golden_sets/classifier_golden_set.json")
THRESHOLDS_PATH = Path("eval_thresholds.yaml")
REPORT_PATH = Path("classifier_eval_report.json")
EVAL_BUCKET = "evals"

MODELS_DIR = _REPO_ROOT / "model_server" / "models"
VECTORIZER_PATH = MODELS_DIR / "tfidf_vectorizer_v2.joblib"
CLASSIFIER_PATH = MODELS_DIR / "best_classical_model_v2.joblib"
MODEL_CARD_PATH = MODELS_DIR / "model_card_classical_v2.json"


# ---------------------------------------------------------------------------
# Deployed model — TF-IDF + Random Forest
# ---------------------------------------------------------------------------

def _load_classical_artifacts() -> tuple[Any, Any, list[str]]:
    """Vectorizer + classifier + index→label mapping.

    The RF predicts integer class indices. The model card's
    `per_class` dict preserves the LabelEncoder ordering at training
    time (`[bug, docs, feature, question]` → `[0, 1, 2, 3]`).
    """
    vectorizer = joblib.load(VECTORIZER_PATH)
    classifier = joblib.load(CLASSIFIER_PATH)
    with MODEL_CARD_PATH.open() as f:
        card = json.load(f)
    index_to_label = list(card["metrics"]["per_class"].keys())
    if len(index_to_label) != len(classifier.classes_):
        raise RuntimeError(
            f"label/class count mismatch: card={index_to_label} "
            f"classes_={list(classifier.classes_)}"
        )
    return vectorizer, classifier, index_to_label


def _confusion_matrix_dict(
    y_true: list[str], y_pred: list[str], labels: list[str]
) -> dict[str, dict[str, int]]:
    """`sklearn.metrics.confusion_matrix` → nested dict (JSON-friendly).

    `cm_dict[true_label][pred_label]` = count.
    """
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    return {
        labels[i]: {labels[j]: int(matrix[i][j]) for j in range(len(labels))}
        for i in range(len(labels))
    }


def evaluate_classical_model(golden_set: list[dict]) -> dict[str, Any]:
    """Score the deployed TF-IDF + RF against the golden set."""
    vectorizer, classifier, index_to_label = _load_classical_artifacts()

    texts = [f"{r['title']}\n{r['body']}".strip() for r in golden_set]
    y_true = [r["target_label"] for r in golden_set]

    X = vectorizer.transform(texts)
    pred_indices = classifier.predict(X)
    y_pred = [index_to_label[int(idx)] for idx in pred_indices]

    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0.0))
    per_class = f1_score(
        y_true, y_pred, average=None, labels=index_to_label, zero_division=0.0
    )
    cm = _confusion_matrix_dict(y_true, y_pred, index_to_label)
    report = classification_report(
        y_true,
        y_pred,
        labels=index_to_label,
        output_dict=True,
        zero_division=0.0,
    )

    logger.info(
        "classical_eval_done",
        macro_f1=round(macro, 4),
        per_class_f1={
            lbl: round(float(f), 4) for lbl, f in zip(index_to_label, per_class)
        },
    )

    return {
        "model_type": "Random Forest (TF-IDF) — deployed",
        "macro_f1": macro,
        "per_class_f1": {
            lbl: float(f) for lbl, f in zip(index_to_label, per_class)
        },
        "confusion_matrix": cm,
        "labels": index_to_label,
        "classification_report": report,
    }


# ---------------------------------------------------------------------------
# Baselines — placeholders. Real implementations will be filled in later.
# ---------------------------------------------------------------------------

def evaluate_dl_model(golden_set: list[dict]) -> dict[str, Any]:
    """Placeholder for the PyTorch deep-learning baseline.

    Returns a `status: not_implemented` sentinel so the eval report
    still has the slot wired up, but it doesn't get gated against the
    threshold. Replace this body with the real PyTorch eval once the
    model lands.
    """
    return {
        "model_type": "DL baseline (placeholder)",
        "status": "not_implemented",
        "macro_f1": None,
        "per_class_f1": {},
        "confusion_matrix": {},
        "note": (
            "Fill in with PyTorch model inference. Same shape as "
            "`evaluate_classical_model` output."
        ),
    }


def evaluate_llm_baseline(golden_set: list[dict]) -> dict[str, Any]:
    """Placeholder for the Gemini zero/few-shot classifier baseline.

    Will eventually call `gemini-2.5-flash-lite` with structured output
    forcing one of the four IssueLabel values per item. Same shape as
    `evaluate_classical_model` so the report is uniform.
    """
    return {
        "model_type": "LLM baseline — gemini-2.5-flash-lite (placeholder)",
        "status": "not_implemented",
        "macro_f1": None,
        "per_class_f1": {},
        "confusion_matrix": {},
        "note": (
            "Fill in with a Gemini structured-output classification call. "
            "Use the same f-string '{title}\\n{body}' the deployed model "
            "sees so the comparison is apples-to-apples."
        ),
    }


# ---------------------------------------------------------------------------
# Report + upload + gates
# ---------------------------------------------------------------------------

def load_thresholds() -> dict[str, float]:
    with THRESHOLDS_PATH.open() as f:
        cfg = yaml.safe_load(f)
    return cfg.get("classifier", {})


def upload_report(payload: dict[str, Any]) -> None:
    settings = get_settings()
    try:
        client = MinioClient(settings)
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        key = f"classifier_report_{timestamp}.json"
        client.upload_json(bucket=EVAL_BUCKET, key=key, payload=payload)
        logger.info("classifier_report_uploaded", bucket=EVAL_BUCKET, key=key)
    except Exception:
        # Soft-fail — don't mask a metric pass on a MinIO blip.
        logger.exception("classifier_report_upload_failed")


def check_classical_gate(
    classical: dict[str, Any], thresholds: dict[str, float]
) -> list[str]:
    failures: list[str] = []
    threshold = thresholds.get("macro_f1")
    if threshold is None:
        failures.append("classifier.macro_f1 threshold not configured")
        return failures
    observed = classical.get("macro_f1")
    if observed is None:
        failures.append("classical macro_f1 missing from eval output")
        return failures
    if observed < threshold:
        failures.append(
            f"classical macro_f1 {observed:.3f} < threshold {threshold:.3f}"
        )
    return failures


def main() -> int:
    configure_logging(get_settings())

    if not GOLDEN_PATH.exists():
        logger.error("golden_set_missing", path=str(GOLDEN_PATH))
        return 1
    with GOLDEN_PATH.open() as f:
        golden = json.load(f)
    logger.info("golden_set_loaded", count=len(golden), path=str(GOLDEN_PATH))

    classical = evaluate_classical_model(golden)
    dl = evaluate_dl_model(golden)
    llm = evaluate_llm_baseline(golden)

    thresholds = load_thresholds()
    timestamp = datetime.now(timezone.utc).isoformat()

    report = {
        "timestamp": timestamp,
        "golden_set_size": len(golden),
        "thresholds": thresholds,
        "models": {
            "classical": classical,
            "dl": dl,
            "llm": llm,
        },
    }

    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    logger.info(
        "classifier_report_written",
        path=str(REPORT_PATH),
        macro_f1=classical.get("macro_f1"),
    )

    upload_report(report)

    failures = check_classical_gate(classical, thresholds)
    if failures:
        for f in failures:
            logger.error("classifier_gate_failed", detail=f)
        logger.error("classifier_eval_failed", count=len(failures))
        return 1

    logger.info("classifier_eval_passed", macro_f1=classical["macro_f1"])
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)

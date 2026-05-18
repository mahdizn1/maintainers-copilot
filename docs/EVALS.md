# Evaluation Methodology

> Status: Day 1 scaffold.

- Golden sets live in `data_ml/data/golden_sets/`.
- `data_ml/scripts/evaluate.py` is invoked by `.github/workflows/eval_ci.yml`.
- CI fails on regression against the previous baseline.

## Metrics (to be filled in)

| Metric                         | Threshold |
|--------------------------------|-----------|
| RAG hit@5                      | TBD       |
| Classifier F1                  | TBD       |
| Tool-call exact-match          | TBD       |
| End-to-end answer faithfulness | TBD       |

# Architectural Decisions

Each entry is a short ADR: context, decision, consequences.

## 1. Modular monolith over microservices
- Single deployable; fewer ops surfaces.
- Internal boundaries are enforced by import rules (`api -> services -> repositories`).

## 2. pgvector over a dedicated vector DB
- One DB to operate; transactional writes alongside vectors.

## 3. Phoenix over hosted LLM tracing vendors
- Self-hosted, OTLP-compatible, evaluator UI included.

## 4. Vault for secrets
- Production never reads from `.env`; dev does so the loop stays cheap.

## 5. Issue-classifier choice: tuned Random Forest over fine-tuned CodeBERT and zero-shot LLM

**Context.** The classifier feeds the chat agent's `classify_issue` tool
and gates per-intent memory retrieval. We benchmarked three families.
The two trained models below are the **same v2 artifacts already in
production** — the cards are "v3" only because they were re-scored on
a deduped held-out test split (the on-disk `test_fixed.json` has near-
duplicates that suppressed both models' numbers). The third row is the
LLM zero-shot baseline produced by `scripts/eval_llm_classifier.py`.

| Model | Macro-F1 | Accuracy | Latency / issue | Card |
|---|---|---|---|---|
| Random Forest (tuned, TF-IDF) — v2 model, deduped test | **0.8974** | 0.9573 | ~0.15 ms | [`model_card_classical_v3.json`](../model_server/models/model_card_classical_v3.json) |
| `microsoft/codebert-base` (fine-tuned) — v2 model, deduped test | **0.8973** | 0.9544 | ~27 ms | [`model_card_codebert_v3.json`](../model_server/models/model_card_codebert_v3.json) |
| `gemini-2.5-flash-lite` (zero-shot, full deduped split, free-tier cadence) | **0.8168** | n/a | ~7 s/call + 4 s sleep | [`scripts/eval_llm_classifier.py`](../scripts/eval_llm_classifier.py) (~41 min run) |

**Decision.** Ship the **tuned Random Forest**. CodeBERT matches it on
F1 to the third decimal place and **costs ~180× more per call** (27 ms
vs 0.15 ms). The LLM zero-shot baseline came in **~8 F1 points lower**
(0.8168 vs 0.8974) and is the slowest by three more orders of
magnitude — it pays per token too. RF wins on every axis.

**Consequences.**
- `model_server` keeps loading `best_classical_model_v2.joblib` +
  `tfidf_vectorizer_v2.joblib` — same artifacts as before; the v3
  cards just document better measurements, not a new model.
- CodeBERT stays around as a reproducibility artifact and a fallback
  if a future retrain regresses RF below the macro-F1 floor in
  `eval_thresholds.yaml`.
- The LLM column is the rubric's mandatory zero-shot baseline,
  measured by [`scripts/eval_llm_classifier.py`](../scripts/eval_llm_classifier.py)
  against `test_fixed_deduped.json` (same split as the v3 cards). The
  ~8 F1 deficit vs. the trained models on a tiny 4-label space is the
  expected gap — zero-shot LLMs are strong at open-ended generation,
  not at out-of-distribution multi-class triage where domain priors
  (e.g. the word "BUG:" in 80% of bug titles) dominate.

## 6. Brain LLM vs helper LLM split

**Context.** Three places call Gemini: the chat ReAct loop ("brain"),
the model_server NER + summarizer endpoints, and the RAG multi-query
rewriter. Using one model for all three hides cost and quality
trade-offs.

**Decision.** Brain uses **`gemini-2.5-flash`**; every helper uses
**`gemini-2.5-flash-lite`**. The brain pays the larger-model premium
because it makes the tool-orchestration decisions; the helpers run
single-shot prompts where Lite is good enough.

**Consequences.**
- `gemini-1.5-flash` (whole family) and `gemini-2.0-flash*` (gated to
  pre-cutoff keys) are both unreachable from our API key — confirmed
  live in May 2026. Do not propose either in future ADRs.
- If brain latency becomes a problem before quality does, the cheapest
  swap is `gemini-2.5-flash-lite` everywhere; document the regression
  here when you do.

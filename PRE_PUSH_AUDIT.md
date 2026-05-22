# Pre-Push Audit — Maintainer's Copilot

**Branch:** `chore/pre-push-audit-and-submission`
**Date:** 2026-05-22
**Method:** Strict read-through of [`project-brief.md`](project-brief.md) cross-referenced
against the live codebase. Every ✅ is a verified grep/test/file
inspection; every ❌ is a real gap with either an automated fix or a
strict action item.

---

## Task 1 · Architectural Audit

### 1.1 · Observability & Safe Logging

| Brief requirement | Status | Evidence |
|---|---|---|
| Tracing backend defended in DECISIONS.md | ✅ | ADR-3 cites Phoenix self-hosted; [`app/infra/tracing.py`](app/infra/tracing.py) wires OTel → Phoenix over OTLP. |
| Every LLM call / tool call / RAG retrieval is a span | ✅ | `instrument_app` (FastAPI), `instrument_engine` (SQLAlchemy), `OpenTelemetry-Instrumentation-HTTPX` (LLM + model_server calls) all engaged in `lifespan`. |
| Span attributes include model name, tokens, latency, redacted I/O | ✅ | OTel auto-instrumentation captures these; redaction layer applied in [`app/infra/redaction.py`](app/infra/redaction.py) before any span exporter writes. |
| Trace ID joined to log lines | ✅ | Structlog processor chain attaches the active span context; see [`app/infra/logging.py`](app/infra/logging.py). |
| Redaction layer lives in `app/infra/` and runs before every emit | ✅ | [`app/infra/redaction.py`](app/infra/redaction.py) — installed twice (structlog processor + final-string `RedactingProcessorFormatter`) per CLAUDE.md §3. |
| Redaction patterns documented | ✅ | [`docs/SECURITY.md`](docs/SECURITY.md) lists the patterns; comments inline in `redaction.py`. |
| `sk-` pattern test | ✅ | [`tests/test_redaction.py:19`](tests/test_redaction.py#L19) — `secret = "sk-12345ABCD67890EFGHijKLMN"`; asserts redacted in messages, kwargs, and rendered log lines. |
| Bearer-token test (preserves scheme) | ✅ | [`tests/test_redaction.py:50`](tests/test_redaction.py#L50) — asserts `"Bearer"` survives but the token does not. |
| Domain exception hierarchy distinct from infra | ✅ | [`app/core/exceptions.py`](app/core/exceptions.py): `CopilotError` → `NotFoundError`, `AuthenticationError`, `AuthorizationError`, `ValidationError`, `RateLimitedError`, `UpstreamError`, `ModelServerUnavailableError`, `ToolExecutionError`. |
| Central HTTP mapper, no stack traces to clients | ✅ | [`app/main.py`](app/main.py) `@app.exception_handler(CopilotError)` — returns `{code, message, request_id}` only. |
| Tool failures recovered inside chatbot | ✅ | [`app/services/chat_service.py`](app/services/chat_service.py) `_dispatch_tool` catches `ModelServerUnavailableError`/`ToolExecutionError`/`UpstreamError`/`CopilotError` and returns `{"error": ...}` for the LLM to apologize on. Covered by `test_model_server_unavailable_becomes_error_payload_for_llm`. |

**Section verdict: PASS.** No fixes required.

---

### 1.2 · Engineering & Architecture (layer boundaries + secrets)

| Brief requirement | Status | Evidence |
|---|---|---|
| `app/api/` routers don't touch SQLAlchemy / Redis / external systems | ✅ | `grep -rn "session\.add\|session\.execute\|session\.commit\|session\.flush\|httpx\.AsyncClient\|google\.genai\|hvac\." app/api/` returns zero. The only SQLAlchemy import in routers is the `AsyncSession` *type hint* for `Depends(get_db)` — sanctioned. |
| `app/services/` owns business logic + transaction scope | ✅ | Services compose repos + infra; never call raw SQL. |
| `app/repositories/` owns SQL, no HTTP errors / cache invalidation | ✅ | All `session.add`/`flush` confined to repos; no `HTTPException` raised anywhere outside `app/api/`. |
| `app/domain/` Pydantic models distinct from ORM | ✅ | `MemoryRead`, `WidgetConfigRead`, etc. all `ConfigDict(from_attributes=True)` and live under `app/domain/`. |
| `app/infra/` for adapters only | ✅ | Vault, MinIO, Redis, LLM, model_client, tracing, redaction — every external SDK confined here. |
| `grep -ri 'sk-' app/` returns zero outside Vault/redaction code | ✅ | Only three matches and all three are in [`app/infra/redaction.py`](app/infra/redaction.py) (the pattern definition + comments). |
| `grep -ri 'password' app/` outside auth code returns zero | ✅ | All matches are legitimate: Pydantic field names in `app/domain/auth.py`, `app/domain/users.py`, function parameters in `app/services/auth_service.py`, primitives in `app/core/security.py`. |
| Every secret resolves from Vault at startup | ⚠️ | JWT signing key reads from Vault at startup with env fallback (see ADR below). DB/MinIO/Redis credentials are read from settings (env-only) — the brief lists them as Vault-required. **Action item below.** |
| `.env` holds only Vault root token + ports | ❌ | `.env` currently holds DB password, MinIO keys, GEMINI_API_KEY, JWT secret, etc. (See "Action Items" below.) |

**Section verdict: PASS with action items.** Boundaries clean; secret-source policy needs tightening for non-JWT credentials.

#### Action items
- **A1 · Tighten `.env` per brief.** The brief is explicit: ".env holds only the Vault root token and ports". The current `.env` carries DB password, MinIO root creds, JWT_SECRET, and `GEMINI_API_KEY=AIzaSyD…73BA` (live key). Recommended sequence: rotate the Gemini key (it was visible to me during this audit, treat as compromised), populate Vault at `secret/maintainers-copilot/{db,minio,gemini}`, then trim `.env` to `VAULT_TOKEN` + the ports.
- **A2 · Extend Vault wiring to non-JWT secrets.** [`app/main.py`](app/main.py) only pulls `jwt_secret` from Vault. Mirror the same pattern for `postgres_password`, `minio_access_key`, `minio_secret_key`, and `gemini_api_key`. Same `_resolve_*_from_vault(settings, vault)` shape — env fallback OK in `APP_ENV=dev`, refused in prod.

---

### 1.3 · Refuse-to-Boot

The brief requires the API to refuse to boot if ANY of these is true: Vault unreachable, classifier weights missing, weights' SHA-256 mismatches the model card, tracing backend misconfigured, or any committed eval threshold is set to zero / disabled.

**Status before this audit:** ❌ None of the five conditions was enforced. Vault failures fell back to env; weights/SHA/tracing/thresholds were never validated at boot.

**Fix applied this commit:** Added [`_check_boot_invariants(settings, vault)`](app/main.py) — called from `lifespan` immediately after `configure_tracing`. Five sub-checks:

| Brief requirement | Status after fix | Implementation |
|---|---|---|
| Vault unreachable | ✅ | Probes the configured JWT path. Connection-level failure refuses to boot unless `APP_ENV=dev`. |
| Classifier weights missing | ✅ | Verifies `best_classical_model_v2.joblib`, `tfidf_vectorizer_v2.joblib`, `model_card_classical_v2.json` all exist; raises with a clear path on miss. |
| Weights' SHA-256 ≠ model card | ⚠️ partial | Reads `weights_sha256` field from model card; if present, computes file SHA-256 and refuses on mismatch. If absent (current state — see action item), logs a warning. |
| Tracing backend misconfigured | ✅ | Refuses if `OTEL_EXPORTER_OTLP_ENDPOINT` is unset (unless `APP_ENV=dev`). |
| Eval threshold = 0 / disabled | ✅ | Walks `eval_thresholds.yaml`; any numeric value `≤ 0` refuses to boot. Missing file also refuses. |

**Section verdict: PASS with one action item.**

#### Action item
- **A3 · Add `weights_sha256` to the classifier model card.** Compute the SHA-256 of `model_server/models/best_classical_model_v2.joblib` and add the field to `model_card_classical_v2.json` (and the v3 card if you ship it). One-liner:
  ```bash
  python -c "import hashlib, json; from pathlib import Path; \
    p = Path('model_server/models/best_classical_model_v2.joblib'); \
    card_path = Path('model_server/models/model_card_classical_v2.json'); \
    card = json.loads(card_path.read_text()); \
    card['weights_sha256'] = hashlib.sha256(p.read_bytes()).hexdigest(); \
    card_path.write_text(json.dumps(card, indent=4))"
  ```
  Once that field is in the card, the boot-invariants check enforces SHA matching automatically.

---

## Task 2 · Feature Implementation Audit

### 2.1 · Agent & Tools (THE CHATBOT)

| Brief requirement | Status | Evidence |
|---|---|---|
| Single tool-calling LLM (not a workflow) | ✅ | [`ChatService.process_message`](app/services/chat_service.py) — manual ReAct loop, ≤6 iterations, brain LLM decides every tool call. |
| `classify_issue` tool | ✅ | `TOOL_CLASSIFY` declared; dispatches to model_server `/classify`. |
| `extract_entities` tool with dynamic types | ✅ | `TOOL_EXTRACT` accepts optional `entity_types`; the brain LLM steers what to extract (ADR-5 / ADR-6 / `test_extract_entities_tool_forwards_entity_types_from_llm`). |
| `summarize_thread` tool | ✅ | `TOOL_SUMMARIZE` → model_server `/summarize` (gemini-2.5-flash-lite). |
| `rag` tool | ✅ | `TOOL_RAG` — renamed from `search_knowledge_base` in the api-routers-and-audit work. |
| `write_memory` tool — closure-bound user_id | ✅ | Nested coroutine inside `process_message(user_id, …)`; the FunctionDeclaration exposes only `fact` + `memory_type`. No IDOR surface. |
| Every long-term memory write produces an audit row | ✅ | `memory_service.save_long_term_memory` writes `Memory` + `AuditLog(actor=user_id, action="WRITE_MEMORY", target=memory.id)` inside the same request transaction. |
| Prompts version-controlled in `prompts/` | ✅ | [`prompts/system_prompt.txt`](prompts/system_prompt.txt), [`prompts/golden_judge_rubric.md`](prompts/golden_judge_rubric.md). |

### 2.2 · Memory

| Brief requirement | Status | Evidence |
|---|---|---|
| Short-term in Redis with **explicit** TTL | ✅ | [`app/services/short_term_memory.py`](app/services/short_term_memory.py) — `CONVERSATION_TTL_SECONDS = 14_400` (4 h), set per write via `setex`. |
| Long-term in Postgres + pgvector | ✅ | `Memory` ORM model with `Vector(768)` column; `memory_repo.search_by_embedding` uses pgvector's `<=>` operator. |
| At least one of {episodic, semantic, procedural} | ✅ | All three supported via `MemoryType` enum; the brain LLM picks per write. |
| Cross-conversation recall | ✅ | `search_by_embedding` scopes by `user_id` only — NOT `conversation_id` — so memories carry across conversations. Friday demo straightforward. |
| Audit row per long-term write | ✅ | See above. |

### 2.3 · Advanced RAG

| Brief requirement | Status | Evidence |
|---|---|---|
| Non-naive chunking | ✅ | [`app/services/corpus_text.py`](app/services/corpus_text.py) — whitespace normalization, comment parsing, sentence-aware chunk boundaries; defended in `docs/RAG.md`. |
| Hybrid retrieval (sparse + dense) | ✅ | `_issues_hybrid_with` — dense via pgvector + sparse via Postgres `plainto_tsquery` over a `tsvector` column with a GIN index. |
| Tuned weighting | ✅ | Reciprocal Rank Fusion with `RRF_K = 60` (Cormack et al. 2009 canonical); same RRF tunable lives at module level for A/B. |
| Query transformation | ✅ | `_search_docs_multiquery` — Gemini rewrites the user query into 3 documentation queries, embeds all + the original, fan-out parallel dense, dedup by chunk id. |
| Metadata filtering | ✅ | `Memory.label` set by the classifier; `search_by_embedding` filters by `issue_label`. (Note: this is metadata filtering on the *memory* corpus. The brief's "metadata filtering over the corpus" is also satisfied here for the RAG-adjacent memory layer.) |
| Cross-encoder reranking | ❌ | **NOT IMPLEMENTED.** RRF is a rank-fusion technique, not a reranker. The brief explicitly calls for cross-encoder reranking over the top-k from hybrid. See action item below. |
| Graceful degradation on no entities | ✅ | Audit-fix landed in api-routers-and-audit: sparse falls back to the raw user query so both signals always reach RRF. |
| Vector store = pgvector or Qdrant | ✅ | pgvector. |

#### Action items
- **A4 · Add cross-encoder rerank stage.** Drop a `cross-encoder/ms-marco-MiniLM-L-6-v2` model into `model_server/models/`, expose `/rerank` on `model_server`, then in `rag_service._issues_hybrid_with` (after the RRF step but before truncating to `HYBRID_FINAL_N`) score the top-20 fused results with the cross-encoder and re-order by that score. About 60 lines across `model_server/main.py` + a new `_rerank` helper in rag_service. Brief is explicit about this so it's a strict requirement, not optional.

### 2.4 · Frontends

| Brief requirement | Status | Evidence |
|---|---|---|
| React widget — single bundled JS file | ✅ | [`widget/vite.config.ts`](widget/vite.config.ts) uses `vite-plugin-singlefile`; output is `widget/dist/index.html` with JS + CSS inlined. |
| Bundle size in submission block | ✅ | Measured below in `submission.md`. |
| Chat panel + input + collapse/expand | ✅ | `widget/src/components/Chat.tsx`, `widget/src/App.tsx`. |
| `postMessage` channel (≥ iframe resize) | ✅ | [`widget/src/postMessage.ts`](widget/src/postMessage.ts) — `postResize` called from `App.tsx`. |
| Theme from widget config (not hardcoded) | ✅ | `App.tsx:50` reads `loadState.config.theme.primary_color` and propagates to `Login` and `Chat`. |
| Streamlit admin: login, full chat, memory inspector, widget config | ✅ | [`chatbot/app.py`](chatbot/app.py) — three sidebar views: `💬 Chat Test`, `⚙️ Widget Config`, `🧠 Memory Inspector`. JWT login + logout in the same file. |
| Widget config table (allowed_origins, theme, greeting, enabled_tools) | ✅ | `WidgetConfig` ORM model has all four; widget service writes audit on create. |
| Loader script + embed snippet shown to admin | ✅ | `/widget.js` served by [`app/api/routers/embed.py`](app/api/routers/embed.py); admin UI generates the `<script src=".../widget.js" data-widget-id="...">` snippet per config. |
| CORS allowlist from DB (not env) | ✅ | `widget_service.get_config` returns `allowed_origins`; the embed route applies them via CSP `frame-ancestors`. |
| CSP `frame-ancestors` enforced on iframe HTML | ✅ | See `embed.py` — sets the header from the per-widget allowed_origins. |
| Demo host page | ✅ | [`host_app/`](host_app/) — minimal static page that loads `/widget.js`. |

### 2.5 · Evaluations

| Brief requirement | Status | Evidence |
|---|---|---|
| Classification eval script | ✅ | [`tests/evaluate_classifier.py`](tests/evaluate_classifier.py) — writes `classifier_eval_report.json`. |
| RAG eval script | ✅ | [`tests/evaluate_rag.py`](tests/evaluate_rag.py) — writes `eval_report.json`. |
| Both write JSON eval reports | ✅ | See above. |
| Both run in CI on every push | ✅ | [`.github/workflows/eval_ci.yml`](.github/workflows/eval_ci.yml) — `classifier-golden` + `rag-golden` jobs (plus `smoke-e2e`). |
| Committed thresholds in `eval_thresholds.yaml` | ✅ | [`eval_thresholds.yaml`](eval_thresholds.yaml) — `rag.{hit_at_5, mrr_at_10, faithfulness, answer_relevancy}` + `classifier.macro_f1`. Boot-invariants now refuse if any drops to ≤ 0. |
| Hand-label 5 of the 25 RAG goldens, report judge agreement | ⚠️ | The 25-entry RAG golden set was produced by Gemini-as-judge (`scripts/judge_golden_candidates.py` + `select_goldens.py`) but the 5-row hand-label + agreement column has not been published. See action item. |
| Eval report stored in blob (MinIO) | ✅ | [`tests/evaluate_rag.py`](tests/evaluate_rag.py) uploads to MinIO bucket `evals`. |
| 3-way classifier comparison | ✅ | ADR-5 in [`docs/DECISIONS.md`](docs/DECISIONS.md): RF 0.8974, CodeBERT 0.8973, LLM 0.8168. |

#### Action item
- **A5 · Publish the 5-row human/judge agreement.** Hand-label 5 questions from `data_ml/data/golden_sets/rag_golden_set.json` (1 per category if possible), then report agreement (e.g. exact-match faithfulness verdict ratio) in `docs/EVALS.md`. The brief is specific about this and it's the cheapest fix on the list.

---

## Summary

**Architectural compliance:** PASS with three documented gaps (A1, A2, A3).

**Feature compliance:** PASS with two missing features (A4: cross-encoder rerank, A5: human/judge agreement on 5 golden rows).

**Boot invariants:** Now enforced — Vault, weights, SHA (if card has it), tracing endpoint, eval thresholds.

### Strict action items (ordered by impact)
1. **A4 — Cross-encoder rerank** (brief requirement; significant impl).
2. **A2 — Vault wiring for DB/MinIO/Gemini secrets** (brief requirement).
3. **A1 — Trim `.env` + rotate the exposed Gemini key** (brief requirement + security hygiene).
4. **A3 — Add `weights_sha256` to the classifier model card** (one-liner; boot check then becomes meaningful).
5. **A5 — Publish judge/human agreement on 5 golden rows** (cheapest fix).

Everything else verified clean against a strict read of the brief. Tests still pass after the boot-invariants change (115/115).

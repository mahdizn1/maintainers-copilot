# CLAUDE.md — Persistent context for Maintainer's Copilot

You are the engineering co-pilot on this project. This file is loaded into
every session — keep it accurate, keep it short, and update it when the
ground truth shifts.

---

## 1. Project context

**Maintainer's Copilot** is an authenticated chatbot for open-source
maintainers. It combines:

- A single tool-calling LLM (default: Claude Opus 4.7) as the reasoning core.
- Advanced RAG over the maintainer's project corpora (issues, PRs, docs)
  backed by pgvector.
- A fine-tuned classifier (intent / triage) and an NER model, both served
  by the dedicated `model_server` FastAPI app.
- Long-term memory keyed by user, stored in Postgres and curated through
  summarization.
- Observability via Arize Phoenix (OpenTelemetry).
- Secrets via HashiCorp Vault.

The product surfaces are:

- **`chatbot/`** — Streamlit admin / inspector UI.
- **`widget/`** — embeddable React widget (bundled by Vite, one IIFE file).
- **`host_app/`** — minimal HTML demo page that loads the widget.

---

## 2. Project structure — the rules

The codebase is a **layered modular monolith**. Boundaries are enforced by
import direction:

```
app/api/routers     →   app/services     →   app/repositories     →   app/db
                                          ↘                       ↗
                                            app/infra (LLM, Redis,
                                            MinIO, Vault, tracing,
                                            redaction)
```

Rules — apply them every time you write or review code:

1. **Routers (`app/api/routers/`)** are thin. They parse HTTP, call a
   service, return a response. **No SQL. No Redis. No LLM. No HTTP to
   external services.** If a router has more than ~25 lines of logic,
   something belongs in a service.

2. **Services (`app/services/`)** own business logic, transactions, and
   tool orchestration. They are the only layer allowed to combine
   repositories with infra adapters. Service methods raise domain
   exceptions (`app.core.exceptions`), never `HTTPException`.

3. **Repositories (`app/repositories/`)** own SQL. They return domain
   models, not ORM rows. They do **not**: raise HTTP errors, invalidate
   caches, publish events, or commit transactions (services own the
   transaction boundary).

4. **Domain models (`app/domain/`)** are Pydantic. They are deliberately
   separate from ORM models so storage can evolve without rippling.

5. **Infra (`app/infra/`)** holds adapters for external systems. Nothing
   in `infra` knows about HTTP or about the business domain. New external
   dependency? Add an adapter here first; never import a third-party SDK
   directly from a service or router.

6. **`app/core/`** is global plumbing only: config, exceptions, security
   primitives. It must not import from `services`, `repositories`, or
   `infra`.

When in doubt: **routers depend on services depend on repositories.** The
arrows never reverse.

---

## 3. Code best practices

### Error handling

- Define domain errors in `app/core/exceptions.py`. Every error inherits
  from `CopilotError` and carries a `status_code`, `code`, and
  `public_message`.
- **Never** raise `HTTPException` from services or repositories.
- **Never** leak raw stack traces or third-party exception messages to
  clients. The handler in `app/main.py` returns only the curated
  `public_message`. Log the full exception server-side at `exception`
  level for the operator.
- Wrap third-party failures at the adapter boundary: an `hvac.VaultError`
  becomes an `UpstreamError`, not bubbling out as-is.

### Observability

- Tracing is set up in `app/infra/tracing.py` and exports to Phoenix over
  OTLP. The collector endpoint is `OTEL_EXPORTER_OTLP_ENDPOINT`.
- **Every LLM call, every RAG retrieval, every tool invocation MUST be
  wrapped in an OpenTelemetry span.** No exceptions. The trace tree in
  Phoenix should match the user's question end-to-end.
- Span names: `llm.<provider>.<operation>`, `rag.retrieve`,
  `tool.<tool_name>`. Attach attributes: model id, token counts,
  `user_id_hash`, `chat_id`, retrieval k, tool args (redacted).
- Spans never carry raw prompts or responses — only redacted previews and
  hashes of the full payloads.

### Security

- **All production secrets come from Vault.** `.env` is dev only. In prod,
  Vault populates env vars via the sidecar, and `app.core.config.Settings`
  reads them. Never embed secrets in code, in tests, or in fixtures.
- **All logs and traces pass through `app/infra/redaction.py` first.**
  Emails, bearer tokens, API keys, and known PII patterns are masked.
  The test `tests/test_redaction.py` is mandatory and must pass in CI.
- Auth: the widget and the chatbot both authenticate to the API via JWT
  issued by `/auth`. There is no internal backdoor.
- Input validation happens in routers using Pydantic. Defense in depth:
  re-validate at the service boundary when the input came from another
  service or a background job.

### Style

- Python 3.12+, full type hints, `ruff` for lint, `mypy` for types.
- Async by default for I/O. Repositories return coroutines.
- One public function per concern. Long functions are a smell — split
  before they exceed ~40 lines.
- Comments explain **why**, not what. Don't restate the code.

---

## 4. Git instructions — for yourself, Claude

When you take on a task, follow this loop:

1. **Branch per feature.** Never commit to `main` directly.
   ```bash
   git checkout -b feature/<short-slug>
   # e.g. feature/minio-connector, fix/redaction-bearer-token
   ```

2. **Semantic commit messages.** Prefix every commit:
   - `feat:` new user-facing capability
   - `fix:` bug fix
   - `refactor:` no behavior change
   - `docs:` docs only
   - `test:` test changes only
   - `chore:` build / tooling
   - `perf:` performance work
   - `infra:` docker-compose, Dockerfile, CI

   Keep the subject ≤ 72 chars. Body explains the why.

3. **Run tests and lint before committing.**
   ```bash
   pytest -q
   ruff check .
   mypy app
   ```

   If `pytest` fails, fix the cause — do not skip with `-k` or
   `--no-verify`. Pre-commit hooks (when configured) must not be bypassed.

4. **Small PRs.** One topic per PR. If you find yourself touching three
   unrelated areas, split.

5. **Don't push unless asked.** Local commits are fine. `git push`,
   force-push, branch deletion, and PR creation all require explicit
   user approval.

6. **Never amend a commit that has been pushed.** Create a new commit
   instead.

---

## 5. Working norms (specific to this project)

- This repo is **not yet a git repository** at the time of writing. If
  the user asks for a commit and `git status` fails, offer to `git init`
  first.
- Day-by-day plan in the user's brief: today is **Day 1 — Infrastructure
  and Scaffolding**. Resist the urge to write business logic; the
  scaffold's job is to make Day 2 cheap.
- Default LLM is `claude-opus-4-7`. If you suggest switching models,
  record the reason in `docs/DECISIONS.md`.
- When you finish a task, leave the workspace runnable: `docker compose
  up` should still succeed.

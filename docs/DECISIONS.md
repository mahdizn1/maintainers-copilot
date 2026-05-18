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

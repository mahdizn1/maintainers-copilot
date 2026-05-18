# Security

## Secrets

- All production secrets live in Vault under `secret/maintainers-copilot/*`.
- `.env` is **dev only**. Production containers receive credentials via
  Vault Agent / sidecar; `app.core.config.Settings` reads them as env vars
  but the source is Vault, not a file in the image.

## Redaction

- `app.infra.redaction.redact()` runs on every payload before it reaches
  logs, traces, or persisted memory.
- Mandatory unit test: `tests/test_redaction.py` (must pass in CI).

## Auth

- Widget → API: short-lived JWT issued by `/auth`.
- Chatbot (Streamlit) → API: same JWT path; no internal backdoor.

## Trace hygiene

- OTel spans never carry raw prompts/responses; only redacted previews and
  cryptographic hashes of the full payloads.

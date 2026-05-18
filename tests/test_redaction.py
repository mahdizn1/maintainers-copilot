"""Redaction is a security boundary — these tests are mandatory."""
from app.infra.redaction import redact


def test_redact_is_callable_and_returns_string() -> None:
    # Smoke test for Day 1 scaffold. Real assertions land with the
    # implementation: emails, bearer tokens, API keys must all be masked.
    assert isinstance(redact("hello"), str)

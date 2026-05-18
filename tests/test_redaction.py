"""Redaction is a security boundary — these tests are mandatory.

If anything here fails, secrets are leaking into logs, traces, or memory.
Do not weaken these assertions to make them pass.
"""
from __future__ import annotations

import io
import logging

from app.infra.redaction import REDACTED, RedactingFormatter, redact_text


# ---------------------------------------------------------------------------
# redact_text
# ---------------------------------------------------------------------------

def test_redacts_openai_style_key() -> None:
    secret = "sk-12345ABCD67890EFGHijKLMN"
    text = f"my key is {secret} please dont leak"
    result = redact_text(text)
    assert secret not in result
    assert REDACTED in result


def test_redacts_github_classic_pat() -> None:
    secret = "ghp_1234567890abcdef1234567890abcdef1234"
    text = f"using GitHub token {secret} to clone"
    result = redact_text(text)
    assert secret not in result
    assert REDACTED in result


def test_redacts_github_fine_grained_pat() -> None:
    secret = "github_pat_" + "A" * 82
    text = f"token={secret}"
    result = redact_text(text)
    assert secret not in result
    assert REDACTED in result


def test_redacts_jwt() -> None:
    secret = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.signaturepartXYZ"
    text = f"jwt={secret}"
    result = redact_text(text)
    assert secret not in result
    assert REDACTED in result


def test_redacts_bearer_token_but_keeps_scheme() -> None:
    text = "Authorization: Bearer abc123def456notajwt"
    result = redact_text(text)
    assert "abc123def456notajwt" not in result
    assert "Bearer" in result
    assert REDACTED in result


def test_clean_text_is_unchanged() -> None:
    text = "totally benign log line, no secrets here"
    assert redact_text(text) == text


def test_empty_string_is_safe() -> None:
    assert redact_text("") == ""


def test_redaction_is_idempotent() -> None:
    secret = "sk-1234567890ABCDEFGHIJK_xyz"
    once = redact_text(f"k={secret}")
    twice = redact_text(once)
    assert once == twice


# ---------------------------------------------------------------------------
# RedactingFormatter
# ---------------------------------------------------------------------------

def _build_capture_logger(name: str) -> tuple[logging.Logger, io.StringIO]:
    """Build an isolated logger that writes through RedactingFormatter."""
    buf = io.StringIO()
    handler = logging.StreamHandler(buf)
    handler.setFormatter(RedactingFormatter("%(message)s"))

    logger = logging.getLogger(name)
    logger.handlers.clear()
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    return logger, buf


def test_formatter_redacts_secret_in_log_args() -> None:
    """A secret passed via %-args must not appear in the formatted output."""
    logger, buf = _build_capture_logger("test_redaction.formatter_args")

    secret = "sk-1234567890ABCDEFGHIJK_xyz"
    logger.info("api call leaked token: %s", secret)

    output = buf.getvalue()
    assert secret not in output, f"secret leaked into log output: {output!r}"
    assert REDACTED in output


def test_formatter_redacts_github_token_inline_in_message() -> None:
    """Whether the secret is in the format string or in args, it must be masked."""
    logger, buf = _build_capture_logger("test_redaction.formatter_inline")

    secret = "ghp_1234567890abcdef1234567890abcdef1234"
    logger.info("token leaked inline: %s", secret)

    output = buf.getvalue()
    assert secret not in output
    assert REDACTED in output

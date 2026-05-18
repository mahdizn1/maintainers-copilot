"""Redaction layer.

Runs BEFORE anything is written to logs, traces, or memory. Every payload
that crosses the service boundary — log line, OTel span attribute, memory
write — MUST pass through `redact_text` (or be emitted by a logger
configured with `RedactingFormatter`).

The unit tests in `tests/test_redaction.py` are mandatory: a fake API key
must never appear unredacted in any captured output.
"""
from __future__ import annotations

import logging
import re
from typing import Final

REDACTED: Final[str] = "[REDACTED]"

# Compiled once at import time. Order is informational — every pattern is
# applied to the working string, so overlapping matches are harmless.
_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    # OpenAI / generic "sk-" secret keys. The 20-char floor keeps the
    # pattern from torching strings like "sk-test" in prose, and the
    # word-boundary anchors avoid matching inside a longer identifier.
    re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b"),
    # GitHub classic personal access tokens (fixed: ghp_ + 36 chars).
    re.compile(r"\bghp_[A-Za-z0-9]{36}\b"),
    # GitHub fine-grained PATs (fixed: github_pat_ + 82 chars).
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{82}\b"),
    # JWTs — three base64url segments separated by dots, leading "eyJ"
    # (the base64 of `{"`, which every real JWT header starts with).
    re.compile(r"\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b"),
    # `Authorization: Bearer …` headers — preserve the scheme so logs
    # still tell you *what* auth method was used.
    re.compile(r"(?i)\b(Bearer)\s+[A-Za-z0-9._\-]+"),
)


def redact_text(text: str) -> str:
    """Mask known secret patterns in `text` with `[REDACTED]`.

    Pure function — safe to call from sync or async code, and idempotent
    (running it twice on the same string is a no-op after the first pass).
    """
    if not text:
        return text
    redacted = text
    for pattern in _PATTERNS:
        if pattern.groups:
            # Preserve the captured prefix (e.g. "Bearer"), redact the rest.
            redacted = pattern.sub(rf"\1 {REDACTED}", redacted)
        else:
            redacted = pattern.sub(REDACTED, redacted)
    return redacted


class RedactingFormatter(logging.Formatter):
    """A `logging.Formatter` that redacts the FINAL formatted line.

    Redacting the post-interpolation string (rather than `record.msg`
    alone) is what makes this safe in the common case:

        logger.info("token=%s", secret)

    Here `secret` lives in `record.args` and only becomes part of the
    string after `Formatter.format()` does interpolation. Running
    `redact_text` on the result catches it regardless of whether the
    caller passed it via `%`, f-string, or `extra=`.
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact_text(super().format(record))

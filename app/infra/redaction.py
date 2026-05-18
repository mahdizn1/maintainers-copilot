"""Redaction layer.

Runs BEFORE anything is written to logs, traces, or memory. The unit test
in `tests/test_redaction.py` is mandatory: it asserts that emails, tokens,
and bearer headers never escape this boundary.
"""
from __future__ import annotations


def redact(payload: str) -> str:
    """Redact PII and secrets from a string. Implementation lands on Day 2."""
    return payload

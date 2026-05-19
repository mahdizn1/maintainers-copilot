"""SECURITY.md test — span attributes must be redacted before export.

Spins up an in-memory tracer wired through `RedactingSpanExporter`,
records a span with secret-bearing attributes, and asserts the inner
exporter sees the redacted form. This is the OTel-side equivalent of
`tests/test_redaction.py`, which covers the logging pipeline.
"""
from __future__ import annotations

from typing import Sequence

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    SimpleSpanProcessor,
    SpanExporter,
    SpanExportResult,
)

from app.infra.redaction import REDACTED
from app.infra.tracing import RedactingSpanExporter


class CapturingExporter(SpanExporter):
    """In-memory sink. Stores everything it's asked to export."""

    def __init__(self) -> None:
        self.spans: list[ReadableSpan] = []

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        self.spans.extend(spans)
        return SpanExportResult.SUCCESS

    def shutdown(self) -> None:
        pass


def _build_tracer() -> tuple[trace.Tracer, CapturingExporter]:
    """Fresh, isolated tracer for one test. Independent provider so test
    runs don't pollute each other or interact with any global state set
    by configure_tracing()."""
    capture = CapturingExporter()
    provider = TracerProvider(resource=Resource.create({"service.name": "t"}))
    provider.add_span_processor(SimpleSpanProcessor(RedactingSpanExporter(capture)))
    tracer = provider.get_tracer("test")
    return tracer, capture


def test_span_string_attribute_is_redacted() -> None:
    tracer, capture = _build_tracer()
    secret = "sk-1234567890ABCDEFGHIJK_xyz"

    with tracer.start_as_current_span("llm.gemini.generate") as span:
        span.set_attribute("llm.prompt", f"hi here is my key {secret}")
        span.set_attribute("llm.user_clean", "no secrets here")

    assert len(capture.spans) == 1
    attrs = capture.spans[0].attributes
    assert attrs is not None
    assert secret not in attrs["llm.prompt"]
    assert REDACTED in attrs["llm.prompt"]
    # Clean attributes survive untouched.
    assert attrs["llm.user_clean"] == "no secrets here"


def test_span_list_attribute_is_redacted_elementwise() -> None:
    tracer, capture = _build_tracer()
    secret = "ghp_1234567890abcdef1234567890abcdef1234"

    with tracer.start_as_current_span("tool.classify_issue") as span:
        span.set_attribute("tool.args", [f"token={secret}", "user query"])

    assert len(capture.spans) == 1
    args = capture.spans[0].attributes["tool.args"]  # type: ignore[index]
    joined = "\n".join(args)
    assert secret not in joined
    assert REDACTED in joined
    # Non-secret element is preserved.
    assert "user query" in args


def test_span_event_attributes_are_redacted() -> None:
    tracer, capture = _build_tracer()
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0In0.signaturepartXYZ"

    with tracer.start_as_current_span("rag.retrieve") as span:
        span.add_event(
            "auth_attempt",
            attributes={"authorization": f"Bearer {jwt}"},
        )

    assert len(capture.spans) == 1
    event = capture.spans[0].events[0]
    assert jwt not in event.attributes["authorization"]
    assert REDACTED in event.attributes["authorization"]

"""OpenTelemetry / Phoenix tracing setup.

`configure_tracing(settings)` runs once at process startup. After it,
auto-instrumentation captures:

  * FastAPI    — one span per HTTP request, with route + status code.
  * SQLAlchemy — one span per query, with the SQL statement.
  * HTTPX      — one span per outbound call (so `ModelServerClient`
                 invocations show up automatically).

Manual spans (LLM calls, RAG retrieval, tool dispatch) get added by
business code wrapping `tracer.start_as_current_span("llm.gemini.generate")`
etc., per CLAUDE.md §3.

# Redaction (mandatory)

The OTel pipeline runs through a `RedactingSpanExporter` that mutates
string attribute values via `app.infra.redaction.redact_text` before
spans leave the process. This catches:

  * SQL parameter bindings (sqlalchemy instrumentation).
  * Outbound URL query strings (httpx instrumentation).
  * LLM prompts/responses we explicitly attach as span attributes.
  * Any other string attribute set by app code.

Per `docs/SECURITY.md`: no span attribute leaves this service unredacted.
The unit test in `tests/test_redaction.py` covers the underlying
`redact_text` rules; the exporter is just the seam where they apply.
"""
from __future__ import annotations

from typing import Sequence

import structlog
from fastapi import FastAPI
from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import OTLPSpanExporter
from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
from opentelemetry.instrumentation.httpx import HTTPXClientInstrumentor
from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    SpanExporter,
    SpanExportResult,
)
from sqlalchemy.engine import Engine

from app.core.config import Settings
from app.infra.redaction import redact_text

logger = structlog.get_logger(__name__)

# Module-level guard so `configure_tracing` is idempotent — useful both
# for tests that call it twice and for the case where both the FastAPI
# lifespan and the model_server import-time bootstrap touch it.
_configured: bool = False


# ---------------------------------------------------------------------------
# Redaction-aware exporter
# ---------------------------------------------------------------------------

class RedactingSpanExporter(SpanExporter):
    """Wraps an inner exporter and redacts string attributes before export.

    We intercept at the exporter (not the processor) so the mutation
    happens immediately before serialization. Mutating earlier risks
    racing with concurrent `set_attribute` calls; mutating here is the
    last possible moment, after the span is ended and the SDK is about
    to hand it to the wire encoder.
    """

    def __init__(self, inner: SpanExporter) -> None:
        self._inner = inner

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        for span in spans:
            self._redact_span_attributes(span)
            self._redact_event_attributes(span)
        return self._inner.export(spans)

    def shutdown(self) -> None:
        self._inner.shutdown()

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    @staticmethod
    def _redact_value(value):  # type: ignore[no-untyped-def]
        if isinstance(value, str):
            return redact_text(value)
        if isinstance(value, (list, tuple)):
            redacted = [
                redact_text(v) if isinstance(v, str) else v for v in value
            ]
            return type(value)(redacted)
        return value

    @classmethod
    def _redact_attribute_mapping(cls, attrs) -> None:  # type: ignore[no-untyped-def]
        """Mutate a `BoundedAttributes` mapping in place.

        `ReadableSpan.attributes` is typed as a read-only Mapping, but the
        SDK backs it with a MutableMapping. Reach in via `_attributes`
        explicitly to make the type-checker honest about the breach.

        Span *event* attributes are constructed `immutable=True`, so
        `__setitem__` raises `TypeError`. In that case we fall back to
        mutating the underlying `_dict` — the only way to redact event
        attributes without rebuilding the span tree.
        """
        if not attrs:
            return
        for key in list(attrs.keys()):
            current = attrs.get(key)
            new = cls._redact_value(current)
            if new is current or new == current:
                continue
            try:
                attrs[key] = new
            except TypeError:
                # Immutable BoundedAttributes — bypass via the inner dict.
                inner = getattr(attrs, "_dict", None)
                if inner is not None:
                    inner[key] = new

    @classmethod
    def _redact_span_attributes(cls, span: ReadableSpan) -> None:
        cls._redact_attribute_mapping(span._attributes)  # type: ignore[attr-defined]

    @classmethod
    def _redact_event_attributes(cls, span: ReadableSpan) -> None:
        # Span events carry their own attribute bags. Walk them too.
        for event in span.events or []:
            cls._redact_attribute_mapping(getattr(event, "attributes", None))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_tracing(settings: Settings) -> None:
    """Wire OTel SDK → redacting exporter → OTLP collector (Phoenix).

    Idempotent. Call once at FastAPI lifespan startup. After this returns,
    HTTPX outbound spans are captured automatically; call `instrument_app`
    and `instrument_engine` from main.py to add FastAPI and SQLAlchemy.
    """
    global _configured
    if _configured:
        return

    endpoint = settings.otel_exporter_otlp_endpoint
    if not endpoint:
        logger.warning("tracing_disabled_no_endpoint")
        _configured = True
        return

    resource = Resource.create(
        {
            "service.name": settings.app_name,
            "service.namespace": settings.phoenix_project_name,
            "deployment.environment": settings.app_env,
        }
    )

    provider = TracerProvider(resource=resource)
    inner_exporter = OTLPSpanExporter(endpoint=endpoint, insecure=True)
    redacting_exporter = RedactingSpanExporter(inner_exporter)
    provider.add_span_processor(BatchSpanProcessor(redacting_exporter))

    trace.set_tracer_provider(provider)

    # HTTPX is instrumented globally — every AsyncClient created after
    # this point gets traced. FastAPI/SQLAlchemy need per-instance hooks
    # (see `instrument_app` / `instrument_engine`).
    HTTPXClientInstrumentor().instrument()

    _configured = True
    logger.info(
        "tracing_configured",
        endpoint=endpoint,
        project=settings.phoenix_project_name,
    )


def instrument_app(app: FastAPI) -> None:
    """Attach the FastAPI instrumentor to a built app.

    Call AFTER `configure_tracing` so spans land on the configured
    provider, and BEFORE the app starts serving requests (i.e. inside
    the lifespan startup phase).
    """
    FastAPIInstrumentor.instrument_app(app)


def instrument_engine(engine: Engine) -> None:
    """Wrap a SQLAlchemy engine with the SQLAlchemy instrumentor.

    For async engines, pass `async_engine.sync_engine` — the instrumentor
    hooks the underlying sync core.
    """
    SQLAlchemyInstrumentor().instrument(engine=engine)


def shutdown_tracing() -> None:
    """Flush pending spans on process exit. Safe to call when disabled."""
    provider = trace.get_tracer_provider()
    shutdown = getattr(provider, "shutdown", None)
    if callable(shutdown):
        try:
            shutdown()
        except Exception:
            logger.exception("tracing_shutdown_failed")

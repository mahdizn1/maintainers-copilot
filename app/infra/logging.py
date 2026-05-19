"""Structured logging configuration.

Wires structlog on top of stdlib `logging`. Three guarantees:

  1. Redaction. Every log line — whether emitted via structlog, stdlib
     `logging`, or a third-party library like uvicorn or sqlalchemy —
     passes through the redaction pipeline before it hits a handler.
     The rule (no secrets in logs) is not optional.

  2. One renderer. In dev we use the colored `ConsoleRenderer` so logs
     are skimmable; in staging/prod we use `JSONRenderer` so anything
     that tails stdout can parse it.

  3. One config call. `configure_logging(settings)` is called once at
     process startup (from the FastAPI lifespan or the model_server
     entry point) and is idempotent.

Usage in application code:

    import structlog
    logger = structlog.get_logger(__name__)
    logger.info("wrote_memory", memory_id=memory.id, user_id=user_id)

Positional `%`-style args still work because the underlying logger is
stdlib — but the kwarg form is preferred: it produces real structured
fields in JSON output and proper key=value attributes in Phoenix spans
later.
"""
from __future__ import annotations

import logging
import sys
from typing import Any

import structlog
from structlog.types import EventDict, Processor

from app.core.config import Settings
from app.infra.redaction import redact_text


# ---------------------------------------------------------------------------
# Redaction
# ---------------------------------------------------------------------------

def _redact_event_dict(_logger: Any, _method_name: str, event_dict: EventDict) -> EventDict:
    """Walk the event_dict and redact known secret patterns in any string value.

    Catching secrets at the event level — before rendering — means that
    when the same event_dict is later attached to an OTel span as
    attributes, the attribute values are already safe. It's the
    earliest place we can intercept.
    """
    for key, value in event_dict.items():
        if isinstance(value, str):
            event_dict[key] = redact_text(value)
    return event_dict


class RedactingProcessorFormatter(structlog.stdlib.ProcessorFormatter):
    """Final-pass redaction on the rendered string.

    Belt + suspenders: even if a future processor breaks the chain or a
    third-party library bypasses the foreign_pre_chain, every line that
    leaves a handler still gets one more pass through `redact_text`.
    """

    def format(self, record: logging.LogRecord) -> str:
        return redact_text(super().format(record))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def configure_logging(settings: Settings) -> None:
    """Configure stdlib `logging` and structlog. Call once at startup."""
    log_level = getattr(logging, settings.log_level.upper(), logging.INFO)

    timestamper = structlog.processors.TimeStamper(fmt="iso", utc=True)

    # `shared_processors` run for BOTH structlog-native log calls and
    # foreign (stdlib) log records. That's how third-party logs end up
    # with the same shape — and the same redaction — as our own.
    shared_processors: list[Processor] = [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        timestamper,
        _redact_event_dict,
    ]

    renderer: Processor = (
        structlog.dev.ConsoleRenderer(colors=True)
        if settings.app_env == "dev"
        else structlog.processors.JSONRenderer()
    )

    structlog.configure(
        processors=[
            *shared_processors,
            # Hand off to stdlib's formatter — keeps third-party logs in
            # the same pipeline as ours.
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        logger_factory=structlog.stdlib.LoggerFactory(),
        wrapper_class=structlog.make_filtering_bound_logger(log_level),
        cache_logger_on_first_use=True,
    )

    formatter = RedactingProcessorFormatter(
        foreign_pre_chain=shared_processors,
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            renderer,
        ],
    )

    # Replace the root handler so EVERY library in the process flows
    # through redaction + structlog rendering. This is the simplest way
    # to enforce the rule across uvicorn, sqlalchemy echo, httpx, etc.
    root = logging.getLogger()
    root.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)
    root.addHandler(handler)
    root.setLevel(log_level)

    # Tame the noisiest third parties — they default to INFO and flood
    # the trace with low-value lines. Tune as needed.
    for noisy in ("uvicorn.access", "httpx", "httpcore", "asyncio"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Convenience accessor — prefer this over `structlog.get_logger` directly.

    Keeps the import surface in app code small (`from app.infra.logging
    import get_logger`) and gives us a hook if we ever want to wrap the
    returned logger.
    """
    return structlog.get_logger(name)

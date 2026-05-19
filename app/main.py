"""FastAPI application entrypoint.

Responsibilities:
  * Build the FastAPI app and mount routers.
  * Initialize infra connectors (Redis, MinIO, Vault) at startup.
  * Configure OpenTelemetry / Phoenix tracing.
  * Map domain exceptions to HTTP responses — never leak tracebacks.
"""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import AsyncIterator

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.api.routers import auth as auth_router
from app.api.routers import chat as chat_router
from app.api.routers import widget_config as widget_router
from app.core.config import Settings, get_settings
from app.core.exceptions import CopilotError
from app.infra.llm_provider import CopilotLLM, load_system_prompt
from app.infra.logging import configure_logging
from app.infra.minio_client import MinioClient
from app.infra.model_client import ModelServerClient
from app.infra.redis_client import RedisClient, close_redis_client
from app.infra.tracing import (
    configure_tracing,
    instrument_app,
    instrument_engine,
    shutdown_tracing,
)
from app.infra.vault_client import VaultClient

logger = structlog.get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Wire up infra connectors and tracing for the lifetime of the process."""
    settings: Settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)

    # Per-instance instrumentation must happen AFTER configure_tracing
    # (so spans land on the configured provider) and BEFORE we start
    # serving requests. Both calls are idempotent.
    instrument_app(app)
    from app.db.session import engine as _db_engine  # local import: avoids
    # eager DB engine creation when this module is imported for tests.
    instrument_engine(_db_engine.sync_engine)

    app.state.settings = settings
    app.state.vault = VaultClient(settings)
    app.state.minio = MinioClient(settings)
    app.state.redis = RedisClient(settings)
    app.state.llm = CopilotLLM(settings)
    app.state.model_client = ModelServerClient(settings)
    app.state.system_prompt = load_system_prompt()

    logger.info("startup", env=settings.app_env, model=settings.llm_model)
    try:
        yield
    finally:
        await app.state.model_client.aclose()
        await app.state.redis.close()
        await close_redis_client()
        shutdown_tracing()


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Stamp every request with a UUID. Operators correlate logs <-> errors.

    The id lives on `request.state.request_id` and is echoed back on the
    `X-Request-ID` response header.
    """

    async def dispatch(self, request: Request, call_next):  # type: ignore[override]
        request.state.request_id = str(uuid.uuid4())
        response = await call_next(request)
        response.headers["X-Request-ID"] = request.state.request_id
        return response


def create_app() -> FastAPI:
    app = FastAPI(
        title="Maintainer's Copilot",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(RequestIDMiddleware)

    app.include_router(auth_router.router)
    app.include_router(chat_router.router, prefix="/api/chat")
    app.include_router(widget_router.router)

    @app.exception_handler(CopilotError)
    async def handle_domain_error(request: Request, exc: CopilotError) -> JSONResponse:
        # Full trace stays server-side. Clients see only the curated
        # public_message + a request_id they can quote in a support ticket.
        request_id = getattr(request.state, "request_id", None)
        logger.exception(
            "copilot_error",
            code=exc.code,
            method=request.method,
            path=request.url.path,
            request_id=request_id,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "error": {
                    "code": exc.code,
                    "message": exc.public_message,
                    "request_id": request_id,
                }
            },
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

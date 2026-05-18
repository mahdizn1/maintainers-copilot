"""FastAPI application entrypoint.

Responsibilities:
  * Build the FastAPI app and mount routers.
  * Initialize infra connectors (Redis, MinIO, Vault) at startup.
  * Configure OpenTelemetry / Phoenix tracing.
  * Map domain exceptions to HTTP responses — never leak tracebacks.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.api.routers import auth as auth_router
from app.api.routers import chat as chat_router
from app.api.routers import widget_config as widget_router
from app.core.config import Settings, get_settings
from app.core.exceptions import CopilotError
from app.infra.minio_client import MinioClient
from app.infra.redis_client import RedisClient
from app.infra.tracing import configure_tracing
from app.infra.vault_client import VaultClient

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Wire up infra connectors and tracing for the lifetime of the process."""
    settings: Settings = get_settings()
    configure_tracing(settings)

    app.state.settings = settings
    app.state.vault = VaultClient(settings)
    app.state.minio = MinioClient(settings)
    app.state.redis = RedisClient(settings)

    logger.info("Maintainer's Copilot started in %s mode", settings.app_env)
    try:
        yield
    finally:
        await app.state.redis.close()


def create_app() -> FastAPI:
    app = FastAPI(
        title="Maintainer's Copilot",
        version="0.1.0",
        lifespan=lifespan,
    )

    app.include_router(auth_router.router)
    app.include_router(chat_router.router)
    app.include_router(widget_router.router)

    @app.exception_handler(CopilotError)
    async def handle_domain_error(_: Request, exc: CopilotError) -> JSONResponse:
        # Never leak the raw exception message — only the curated public_message.
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": {"code": exc.code, "message": exc.public_message}},
        )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()

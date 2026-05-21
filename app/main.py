"""FastAPI application entrypoint.

Responsibilities:
  * Build the FastAPI app and mount routers.
  * Initialize infra connectors (Redis, MinIO, Vault) at startup.
  * Configure OpenTelemetry / Phoenix tracing.
  * Map domain exceptions to HTTP responses — never leak tracebacks.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import structlog
import yaml
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.api.routers import auth as auth_router
from app.api.routers import chat as chat_router
from app.api.routers import embed as embed_router
from app.api.routers import memory as memory_router
from app.api.routers import widgets as widgets_router
from app.core.config import Settings, get_settings
from app.core.exceptions import CopilotError, UpstreamError
from app.infra.embeddings import Embedder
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


# ---------------------------------------------------------------------------
# Refuse-to-boot invariants — project brief, "REFUSE TO BOOT"
# ---------------------------------------------------------------------------
#
# Files we expect on disk before the API can serve a single request. Paths
# are resolved relative to the repo root (parent of `app/`). If any of
# these are missing, `_check_boot_invariants` raises and uvicorn exits.

_REPO_ROOT = Path(__file__).resolve().parents[1]
_CLASSIFIER_WEIGHTS = (
    _REPO_ROOT / "model_server" / "models" / "best_classical_model_v2.joblib"
)
_CLASSIFIER_VECTORIZER = (
    _REPO_ROOT / "model_server" / "models" / "tfidf_vectorizer_v2.joblib"
)
_CLASSIFIER_CARD = (
    _REPO_ROOT / "model_server" / "models" / "model_card_classical_v2.json"
)
_EVAL_THRESHOLDS = _REPO_ROOT / "eval_thresholds.yaml"


def _check_boot_invariants(settings: Settings, vault: VaultClient) -> None:
    """Per the brief: api refuses to boot if any of these is false.

    1. Vault is reachable (unless APP_ENV=dev, where the env-var
       fallback is sanctioned for local loops).
    2. Classifier weights, vectorizer, and model card all exist on disk.
    3. If the model card carries a `weights_sha256` field, it matches
       the file's actual SHA-256. (When the field is absent we log a
       warning rather than refuse — the SHA is opt-in until the
       training pipeline starts emitting it. See PRE_PUSH_AUDIT.md.)
    4. Tracing backend is configured (unless APP_ENV=dev).
    5. Every committed eval threshold is strictly > 0 — a zero or
       missing value means the gate is effectively disabled, which is
       worse than no gate at all.

    Any failure raises `UpstreamError` with a public_message that the
    central exception handler would render — but in the lifespan this
    propagates out of `asynccontextmanager` and exits the process with
    a non-zero code, which is what we want for a missing-invariant
    boot.
    """
    is_dev = settings.app_env == "dev"

    # 1. Vault reachability. We probe the configured JWT secret path —
    #    `read_secret` raises `UpstreamError` if Vault is unreachable
    #    OR the path is missing. Path-missing is OK; transport failure
    #    is not (outside dev).
    try:
        vault.read_secret(settings.vault_jwt_path)
    except UpstreamError as exc:
        if "unreachable" in exc.public_message.lower() or "connect" in str(exc).lower():
            if is_dev:
                logger.warning("boot_vault_unreachable_dev_continuing")
            else:
                raise UpstreamError(
                    "Refusing to boot: Vault is unreachable. "
                    "Production must read every secret from Vault."
                ) from exc

    # 2. Classifier artifacts on disk.
    for path in (_CLASSIFIER_WEIGHTS, _CLASSIFIER_VECTORIZER, _CLASSIFIER_CARD):
        if not path.exists():
            raise UpstreamError(
                f"Refusing to boot: classifier artifact missing at {path}. "
                "Run the classifier training pipeline and place the "
                "outputs under model_server/models/."
            )

    # 3. Weights SHA-256 vs. model card.
    try:
        card = json.loads(_CLASSIFIER_CARD.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        raise UpstreamError(
            f"Refusing to boot: classifier model card at {_CLASSIFIER_CARD} "
            f"is unreadable ({exc})."
        ) from exc
    expected_sha = card.get("weights_sha256")
    if expected_sha:
        actual_sha = hashlib.sha256(_CLASSIFIER_WEIGHTS.read_bytes()).hexdigest()
        if actual_sha != expected_sha:
            raise UpstreamError(
                "Refusing to boot: classifier weights SHA-256 does not match "
                f"the model card. card={expected_sha!s} actual={actual_sha!s}."
            )
        logger.info("boot_classifier_sha_verified")
    else:
        logger.warning(
            "boot_classifier_card_missing_weights_sha256",
            advice="add weights_sha256 to model_card_classical_v2.json",
        )

    # 4. Tracing backend configured.
    if not settings.otel_exporter_otlp_endpoint:
        if is_dev:
            logger.warning("boot_tracing_unconfigured_dev_continuing")
        else:
            raise UpstreamError(
                "Refusing to boot: OTEL_EXPORTER_OTLP_ENDPOINT is unset. "
                "Wire the tracing backend before serving production "
                "traffic — every LLM/tool/RAG call must be a span."
            )

    # 5. Eval thresholds — a committed zero is a disabled gate.
    if not _EVAL_THRESHOLDS.exists():
        raise UpstreamError(
            f"Refusing to boot: {_EVAL_THRESHOLDS} not present. "
            "The CI threshold file is part of the runtime contract."
        )
    try:
        thresholds = yaml.safe_load(_EVAL_THRESHOLDS.read_text())
    except yaml.YAMLError as exc:
        raise UpstreamError(
            f"Refusing to boot: {_EVAL_THRESHOLDS} is not valid YAML ({exc})."
        ) from exc

    def _walk(prefix: str, node: object) -> None:
        if isinstance(node, dict):
            for k, v in node.items():
                _walk(f"{prefix}.{k}" if prefix else k, v)
        elif isinstance(node, (int, float)):
            if node <= 0:
                raise UpstreamError(
                    f"Refusing to boot: eval threshold '{prefix}' is "
                    f"set to {node} (≤ 0) — disabled gates fail this "
                    f"check by design."
                )

    _walk("", thresholds or {})
    logger.info("boot_invariants_ok")


def _resolve_jwt_secret(settings: Settings, vault: VaultClient) -> str:
    """Pull the JWT signing key from Vault, fall back to `Settings.jwt_secret`.

    Production should always populate Vault at `secret/<vault_jwt_path>`
    with a `signing_key` field. The env-var fallback exists so the dev
    loop (where Vault dev-mode starts empty) is tractable. We refuse to
    start if neither source returns a usable value — a missing JWT
    secret is a startup failure, not something to paper over.
    """
    try:
        data = vault.read_secret(settings.vault_jwt_path)
        signing_key = data.get("signing_key")
        if isinstance(signing_key, str) and signing_key:
            logger.info("jwt_secret_loaded_from_vault", path=settings.vault_jwt_path)
            return signing_key
    except UpstreamError:
        # Path missing or Vault unreachable — try env fallback before failing.
        logger.info(
            "jwt_secret_vault_miss_using_env_fallback",
            path=settings.vault_jwt_path,
        )

    if settings.jwt_secret:
        logger.info("jwt_secret_loaded_from_env")
        return settings.jwt_secret

    raise UpstreamError(
        "JWT signing secret not configured. Populate Vault at "
        f"'{settings.vault_jwt_path}' (field: signing_key) or set "
        "JWT_SECRET in the environment."
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Wire up infra connectors and tracing for the lifetime of the process."""
    settings: Settings = get_settings()
    configure_logging(settings)
    configure_tracing(settings)

    # Refuse-to-boot invariants per the project brief. Construct the
    # Vault client early so the Vault probe inside the invariants
    # check uses the same one the rest of the app will see.
    _vault = VaultClient(settings)
    _check_boot_invariants(settings, _vault)

    # Per-instance instrumentation must happen AFTER configure_tracing
    # (so spans land on the configured provider) and BEFORE we start
    # serving requests. Both calls are idempotent.
    instrument_app(app)
    from app.db.session import engine as _db_engine  # local import: avoids
    # eager DB engine creation when this module is imported for tests.
    instrument_engine(_db_engine.sync_engine)

    app.state.settings = settings
    app.state.vault = _vault
    app.state.minio = MinioClient(settings)
    app.state.redis = RedisClient(settings)
    app.state.llm = CopilotLLM(settings)
    app.state.model_client = ModelServerClient(settings)
    app.state.system_prompt = load_system_prompt()
    app.state.jwt_secret = _resolve_jwt_secret(settings, app.state.vault)

    # RAG stack: Embedder + the existing CopilotLLM (for the multi-query
    # rewriter) + the existing async session factory. Lazy-imported here
    # so module-level test imports stay cheap.
    from app.db.session import async_session_factory
    from app.services.rag_service import RAGService

    app.state.embedder = Embedder(settings)
    app.state.rag = RAGService(
        embedder=app.state.embedder,
        llm=app.state.llm,
        session_factory=async_session_factory,
    )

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
    app.include_router(widgets_router.router)
    app.include_router(memory_router.router)
    app.include_router(embed_router.router)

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

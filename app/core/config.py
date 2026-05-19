"""Application configuration.

Single source of truth for environment-driven settings. All infra connectors,
services, and routers MUST pull values from a `Settings` instance — never read
`os.environ` directly.

In production the values originate from Vault and are injected as env vars by
the orchestrator; in local dev they come from `.env`. The shape of `Settings`
is identical either way.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed settings loaded from environment variables / `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ---- App ----
    app_env: Literal["dev", "staging", "prod"] = "dev"
    app_name: str = "maintainers-copilot"
    log_level: str = "INFO"

    # ---- Postgres / pgvector ----
    postgres_host: str = "postgres"
    postgres_port: int = 5432
    postgres_user: str = "copilot"
    postgres_password: str = "copilot"
    postgres_db: str = "copilot"

    @property
    def postgres_dsn(self) -> str:
        return (
            f"postgresql+asyncpg://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )

    # ---- MinIO ----
    minio_endpoint: str = "http://minio:9000"
    minio_access_key: str = Field(default="minioadmin")
    minio_secret_key: str = Field(default="minioadmin")
    minio_bucket: str = "copilot"
    minio_region: str = "us-east-1"
    minio_secure: bool = False

    # ---- Vault ----
    vault_addr: str = "http://vault:8200"
    vault_token: str = Field(default="dev-root-token")
    vault_mount_point: str = "secret"

    # ---- Redis ----
    redis_host: str = "redis"
    redis_port: int = 6379
    redis_db: int = 0
    redis_password: str | None = None

    @property
    def redis_url(self) -> str:
        auth = f":{self.redis_password}@" if self.redis_password else ""
        return f"redis://{auth}{self.redis_host}:{self.redis_port}/{self.redis_db}"

    # ---- Observability ----
    otel_exporter_otlp_endpoint: str = "http://phoenix:4317"
    phoenix_project_name: str = "maintainers-copilot"

    # ---- LLM ----
    llm_provider: Literal["anthropic", "openai", "google"] = "google"
    llm_model: str = "gemini-2.5-flash-lite"
    llm_api_key: str | None = None
    gemini_api_key: str | None = None

    # ---- Model server (separate FastAPI process) ----
    model_server_url: str = "http://model_server:8001"
    model_server_timeout_seconds: float = 30.0

    # ---- JWT auth ----
    # `jwt_secret` is the *fallback* — production must populate this via
    # Vault. The lifespan tries `secret/maintainers-copilot/jwt` first
    # (field: `signing_key`) and only falls back to this value if the
    # Vault read returns nothing. Per CLAUDE.md §3 (Security).
    jwt_secret: str | None = None
    jwt_algorithm: str = "HS256"
    jwt_access_token_ttl_minutes: int = 30
    vault_jwt_path: str = "maintainers-copilot/jwt"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Cached settings accessor. Use this as a FastAPI dependency."""
    return Settings()

"""MinIO / S3 blob storage connector.

Uses the `minio` SDK (lighter than boto3 and sufficient for our needs).
Construct one instance per process and inject it into services.
"""
from __future__ import annotations

from urllib.parse import urlparse

import structlog
from minio import Minio
from minio.error import S3Error

from app.core.config import Settings
from app.core.exceptions import UpstreamError

logger = structlog.get_logger(__name__)


class MinioClient:
    """Thin wrapper around `minio.Minio` with init-time health checks."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        parsed = urlparse(settings.minio_endpoint)
        host = parsed.netloc or parsed.path
        secure = parsed.scheme == "https" if parsed.scheme else settings.minio_secure

        self._client = Minio(
            endpoint=host,
            access_key=settings.minio_access_key,
            secret_key=settings.minio_secret_key,
            secure=secure,
            region=settings.minio_region,
        )

    @property
    def client(self) -> Minio:
        return self._client

    def ensure_bucket(self, bucket: str | None = None) -> None:
        """Create the default bucket if it does not already exist."""
        target = bucket or self._settings.minio_bucket
        try:
            if not self._client.bucket_exists(target):
                self._client.make_bucket(target)
                logger.info("minio_bucket_created", bucket=target)
        except S3Error as exc:
            logger.exception("minio_bucket_check_failed", bucket=target)
            raise UpstreamError(f"MinIO unavailable: {exc.code}") from exc
        except Exception as exc:
            logger.exception("minio_unexpected_failure")
            raise UpstreamError("MinIO unavailable") from exc

    def healthcheck(self) -> bool:
        """Used by the FastAPI startup probe."""
        try:
            self._client.list_buckets()
            return True
        except Exception:
            logger.exception("minio_healthcheck_failed")
            return False

"""HashiCorp Vault connector.

Wraps `hvac` and exposes a single `read_secret` helper. Credentials are
always retrieved through this client; never embed them in code or read them
from the process environment outside `app.core.config`.

In dev mode the local container runs with a fixed root token (see
docker-compose). In prod we expect AppRole / k8s auth and short-lived
tokens — the constructor is the seam where that swap happens.
"""
from __future__ import annotations

import logging
from typing import Any

import hvac
from hvac.exceptions import InvalidPath, VaultError

from app.core.config import Settings
from app.core.exceptions import UpstreamError

logger = logging.getLogger(__name__)


class VaultClient:
    """Authenticated Vault client with a small read API."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        try:
            self._client = hvac.Client(
                url=settings.vault_addr,
                token=settings.vault_token,
            )
            if not self._client.is_authenticated():
                raise UpstreamError("Vault token rejected at startup")
        except VaultError as exc:
            logger.exception("Vault initialization failed")
            raise UpstreamError("Vault unavailable") from exc

    @property
    def client(self) -> hvac.Client:
        return self._client

    def read_secret(self, path: str) -> dict[str, Any]:
        """Read a KV v2 secret. Returns the inner `data` dict."""
        try:
            resp = self._client.secrets.kv.v2.read_secret_version(
                path=path,
                mount_point=self._settings.vault_mount_point,
                raise_on_deleted_version=True,
            )
            return resp["data"]["data"]
        except InvalidPath as exc:
            logger.warning("Vault secret not found at %s", path)
            raise UpstreamError(f"Secret '{path}' not found") from exc
        except VaultError as exc:
            logger.exception("Vault read failed for %s", path)
            raise UpstreamError("Vault read failed") from exc

    def healthcheck(self) -> bool:
        try:
            return bool(self._client.sys.read_health_status(method="GET"))
        except Exception:
            logger.exception("Vault healthcheck failed")
            return False

"""Embeddable widget delivery surface.

Three responsibilities, all unauthenticated (the loader runs on third-party
sites; auth happens inside the iframe via the existing /auth/login):

  1. ``GET /api/widgets/{widget_id}`` — public theme/greeting JSON the
     React app reads on boot. No allowed_origins exposed — browsers
     enforce that via the CSP we set on the HTML below.
  2. ``GET /widget/{widget_id}`` — the React-app HTML served *inside the
     iframe*. We set ``Content-Security-Policy: frame-ancestors ...`` so
     the browser blocks the iframe from rendering on un-allowlisted
     origins. This is the security boundary; do not weaken it.
  3. ``GET /widget_loader.js`` — the tiny vanilla-JS shim the maintainer
     pastes into their docs site. ``no-cache`` so we can ship fixes
     without busting customer caches.

A built widget bundle is expected at ``widget/dist/index.html``
(produced by ``vite build`` with ``vite-plugin-singlefile``). The
loader source lives at ``host_app/widget_loader.js``. Paths resolve
from the repo root by default; override with the
``WIDGET_ASSETS_ROOT`` env var if needed.
"""
from __future__ import annotations

import os
from pathlib import Path
from uuid import UUID

import structlog
from fastapi import APIRouter, Depends
from fastapi.responses import HTMLResponse, PlainTextResponse, Response
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError
from app.db.session import get_db
from app.domain.widget import WidgetTheme
from app.services import widget_service

logger = structlog.get_logger(__name__)

router = APIRouter(tags=["embed"])

# Repo root: app/api/routers/embed.py -> three parents up = repo root.
_REPO_ROOT = Path(__file__).resolve().parents[3]
_ASSETS_ROOT = Path(os.environ.get("WIDGET_ASSETS_ROOT", str(_REPO_ROOT)))

_WIDGET_BUNDLE = _ASSETS_ROOT / "widget" / "dist" / "index.html"
_LOADER_SCRIPT = _ASSETS_ROOT / "host_app" / "widget_loader.js"


def _public_theme(theme: WidgetTheme) -> dict[str, str]:
    return {"primary_color": theme.primary_color, "position": theme.position}


@router.get("/api/widgets/{widget_id}")
async def get_widget_public_config(
    widget_id: UUID,
    session: AsyncSession = Depends(get_db),
) -> dict:
    """Public config the iframe-loaded React app reads on boot.

    Returns theme/greeting/enabled_tools — does **not** expose
    ``allowed_origins`` (an operator detail; the browser enforces it
    via CSP on the iframe HTML response).
    """
    config = await widget_service.get_config(session, widget_id)
    return {
        "widget_id": str(config.id),
        "theme": _public_theme(config.theme),
        "greeting": config.greeting,
        "enabled_tools": config.enabled_tools,
    }


def _frame_ancestors_header(allowed_origins: list[str]) -> str:
    """Build a CSP value that whitelists exactly the configured origins.

    Empty list -> ``'none'`` (block all framing). A widget with no
    origins configured is effectively offline; that's the safer default.
    """
    if not allowed_origins:
        return "frame-ancestors 'none'"
    # Origins are stored as full schemes (e.g. ``https://example.com``).
    # CSP accepts them space-separated; we don't quote them.
    joined = " ".join(allowed_origins)
    return f"frame-ancestors {joined}"


@router.get("/widget/{widget_id}", response_class=HTMLResponse)
async def serve_widget_html(
    widget_id: UUID,
    session: AsyncSession = Depends(get_db),
) -> Response:
    """Serve the React app HTML, scoped to the configured allowed_origins.

    The CSP ``frame-ancestors`` directive is what makes the embed safe:
    the browser refuses to render the iframe inside a parent page whose
    origin isn't on the list. Without this, anyone could embed someone
    else's widget and harvest credentials.
    """
    config = await widget_service.get_config(session, widget_id)

    if not _WIDGET_BUNDLE.is_file():
        # Build hasn't been run yet. Return something operator-friendly
        # rather than a generic 500 — this is a deployment issue, not a
        # user-facing bug.
        logger.error(
            "widget_bundle_missing",
            expected_path=str(_WIDGET_BUNDLE),
            widget_id=str(widget_id),
        )
        return HTMLResponse(
            content=(
                "<!doctype html><html><body>"
                "<p>Widget bundle not built. Run <code>npm run build</code> "
                "in <code>widget/</code>.</p>"
                "</body></html>"
            ),
            status_code=503,
        )

    html = _WIDGET_BUNDLE.read_text(encoding="utf-8")
    csp = _frame_ancestors_header(config.allowed_origins)
    return HTMLResponse(
        content=html,
        headers={
            "Content-Security-Policy": csp,
            # CSP frame-ancestors supersedes the legacy header in modern
            # browsers, but X-Frame-Options is still consulted by some
            # older crawlers/proxies. ``ALLOWALL`` isn't a real value;
            # we omit the header entirely so it doesn't conflict.
            "Cache-Control": "no-store",
        },
    )


@router.get("/widget_loader.js", response_class=PlainTextResponse)
async def serve_widget_loader() -> Response:
    """The vanilla-JS shim maintainers paste into their docs site.

    Served with ``no-cache`` so we can ship loader fixes without waiting
    for customer browser caches to expire. The loader itself is tiny;
    the React bundle (immutable, hashed) lives elsewhere.
    """
    if not _LOADER_SCRIPT.is_file():
        raise NotFoundError("Widget loader script not deployed.")
    body = _LOADER_SCRIPT.read_text(encoding="utf-8")
    return PlainTextResponse(
        content=body,
        media_type="application/javascript",
        headers={"Cache-Control": "no-cache"},
    )


# The chatbot admin app currently generates ``<script src="/widget.js">``
# snippets. Alias ``/widget.js`` to the same loader to keep that snippet
# working without forcing a coordinated frontend update.
@router.get("/widget.js", response_class=PlainTextResponse, include_in_schema=False)
async def serve_widget_loader_alias() -> Response:
    return await serve_widget_loader()

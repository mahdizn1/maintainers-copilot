"""Embeddable widget configuration service.

Service layer. Owns:
  * Pairing the widget INSERT with an audit INSERT (same transaction).
  * Translating SQLAlchemy errors into domain exceptions.

Does NOT own SQL — that lives in `widget_repo`. The router never
reaches into the repo directly; it goes through this service.

Rules enforced here (mirrors `memory_service.save_long_term_memory`):
  * Every widget creation produces an `audit_logs` row with
    `action = "CREATE_WIDGET_CONFIG"` and `target = widget.id`.
  * Both writes ride on the same request-scoped transaction opened in
    `get_db`. If either INSERT fails, the whole request rolls back.
"""
from __future__ import annotations

from uuid import UUID

import structlog
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import NotFoundError, UpstreamError
from app.domain.widget import WidgetConfigCreate, WidgetConfigRead
from app.repositories import audit_repo, widget_repo

logger = structlog.get_logger(__name__)

AUDIT_ACTION_CREATE_WIDGET: str = "CREATE_WIDGET_CONFIG"


async def create_widget(
    session: AsyncSession,
    *,
    user_id: UUID,
    payload: WidgetConfigCreate,
) -> WidgetConfigRead:
    """Persist a widget config + audit row atomically."""
    try:
        widget = await widget_repo.create(
            session,
            allowed_origins=payload.allowed_origins,
            theme=payload.theme.model_dump(),
            greeting=payload.greeting,
            enabled_tools=payload.enabled_tools,
            created_by=user_id,
        )
        await audit_repo.create(
            session,
            actor=str(user_id),
            action=AUDIT_ACTION_CREATE_WIDGET,
            target=str(widget.id),
        )
    except SQLAlchemyError as exc:
        logger.exception("widget_create_failed", user_id=str(user_id))
        raise UpstreamError("Failed to create widget config.") from exc

    logger.info(
        "widget_created", widget_id=str(widget.id), user_id=str(user_id)
    )
    return widget


async def list_user_widgets(
    session: AsyncSession,
    *,
    user_id: UUID,
) -> list[WidgetConfigRead]:
    return await widget_repo.list_by_user(session, user_id=user_id)


async def get_config(
    session: AsyncSession, widget_id: UUID
) -> WidgetConfigRead:
    """Lookup used by the public embed surface.

    Unlike `create_widget` / `list_user_widgets`, this path is
    unauthenticated — the loader runs on third-party docs sites — so
    we deliberately return only the row, not anything user-scoped.
    `allowed_origins` becomes the CSP frame-ancestors directive; the
    rest goes back as JSON to the React app.
    """
    config = await widget_repo.get_by_id(session, widget_id)
    if config is None:
        raise NotFoundError(f"Widget {widget_id} not found.")
    return config

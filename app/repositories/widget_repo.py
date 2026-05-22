"""SQL for the `widget_configs` table.

Repository layer: SQL only. The service owns the transaction and pairs
this with an audit insert. Returns domain models, never ORM rows.
"""
from __future__ import annotations

from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import WidgetConfig
from app.domain.widget import WidgetConfigRead


async def create(
    session: AsyncSession,
    *,
    allowed_origins: list[str],
    theme: dict,
    greeting: str,
    enabled_tools: list[str],
    created_by: UUID,
) -> WidgetConfigRead:
    """INSERT a widget config and flush so the generated UUID is available
    to the caller (the service needs `widget.id` for the audit row inside
    the same transaction)."""
    row = WidgetConfig(
        allowed_origins=allowed_origins,
        theme=theme,
        greeting=greeting,
        enabled_tools=enabled_tools,
        created_by=created_by,
    )
    session.add(row)
    await session.flush()
    return WidgetConfigRead.model_validate(row)


async def list_by_user(
    session: AsyncSession,
    *,
    user_id: UUID,
) -> list[WidgetConfigRead]:
    """Every widget config owned by `user_id`, newest first by UUID v4
    insertion order (no created_at on this table yet — fine for the
    admin inspector use case)."""
    stmt = (
        select(WidgetConfig)
        .where(WidgetConfig.created_by == user_id)
        .order_by(WidgetConfig.id)
    )
    result = await session.execute(stmt)
    return [WidgetConfigRead.model_validate(row) for row in result.scalars()]


async def get_by_id(
    session: AsyncSession, widget_id: UUID
) -> WidgetConfigRead | None:
    """Lookup by primary key. Used by the public `embed` router so the
    widget JS can fetch its theme/greeting before the maintainer's
    docs-site visitor opens the chat."""
    stmt = select(WidgetConfig).where(WidgetConfig.id == widget_id)
    result = await session.execute(stmt)
    row = result.scalar_one_or_none()
    return WidgetConfigRead.model_validate(row) if row is not None else None

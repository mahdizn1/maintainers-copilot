"""Widget configuration HTTP endpoints.

Mounted at `/api/widgets`. Both endpoints require an authenticated
maintainer. Listing is filtered to the calling user — no cross-tenant
reads.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.domain.users import UserRead
from app.domain.widget import WidgetConfigCreate, WidgetConfigRead
from app.services import widget_service

router = APIRouter(prefix="/api/widgets", tags=["widgets"])


@router.post(
    "",
    response_model=WidgetConfigRead,
    status_code=status.HTTP_201_CREATED,
)
async def create_widget(
    payload: WidgetConfigCreate,
    current_user: UserRead = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> WidgetConfigRead:
    return await widget_service.create_widget(
        session, user_id=current_user.id, payload=payload
    )


@router.get("", response_model=list[WidgetConfigRead])
async def list_widgets(
    current_user: UserRead = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> list[WidgetConfigRead]:
    return await widget_service.list_user_widgets(
        session, user_id=current_user.id
    )

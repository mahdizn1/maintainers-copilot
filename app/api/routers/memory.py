"""Memory inspector HTTP endpoint.

Mounted at `/api/memory`. Read-only surface for the admin UI to inspect
what the Copilot has saved about the maintainer. Strictly scoped to the
authenticated user — cross-tenant reads would be an IDOR.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.domain.memory import MemoryRead
from app.domain.users import UserRead
from app.services import memory_service

router = APIRouter(prefix="/api/memory", tags=["memory"])


@router.get("", response_model=list[MemoryRead])
async def list_my_memories(
    current_user: UserRead = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> list[MemoryRead]:
    return await memory_service.list_user_memories(
        session, user_id=current_user.id
    )

"""Chat HTTP endpoint.

The router is thin: validate input via Pydantic, build the service with
per-request and process-singleton collaborators, hand off, return the
domain response. No SQL, no Redis, no LLM here.
"""
from __future__ import annotations

from uuid import UUID

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.session import get_db
from app.domain.chat import ChatRequest, ChatResponse
from app.infra.redis_client import get_redis_client
from app.services.chat_service import ChatService
from app.services.short_term_memory import ShortTermMemoryManager

router = APIRouter(tags=["chat"])

# TODO: replace with `current_user: User = Depends(get_current_user)` when
# /auth lands. For now every request runs as the same well-known user so
# memory writes have somewhere to land.
MOCK_USER_ID: UUID = UUID("00000000-0000-0000-0000-000000000001")


@router.post("/", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    session: AsyncSession = Depends(get_db),
) -> ChatResponse:
    short_term = ShortTermMemoryManager(get_redis_client())
    service = ChatService(
        llm=request.app.state.llm,
        model_client=request.app.state.model_client,
        short_term=short_term,
        system_prompt=request.app.state.system_prompt,
    )
    reply = await service.process_message(
        user_id=MOCK_USER_ID,
        conversation_id=payload.conversation_id,
        user_message=payload.message,
        session=session,
    )
    return ChatResponse(response=reply)

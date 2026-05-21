"""Chat HTTP endpoint.

The router is thin: validate input via Pydantic, resolve the
authenticated user, build the service with per-request and
process-singleton collaborators, hand off, return the domain response.
No SQL, no Redis, no LLM here.
"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Request
from sqlalchemy.ext.asyncio import AsyncSession

from app.api.deps import get_current_user
from app.db.session import get_db
from app.domain.chat import ChatRequest, ChatResponse
from app.domain.users import UserRead
from app.infra.redis_client import get_redis_client
from app.services.chat_service import ChatService
from app.services.short_term_memory import ShortTermMemoryManager

router = APIRouter(tags=["chat"])


@router.post("/", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    current_user: UserRead = Depends(get_current_user),
    session: AsyncSession = Depends(get_db),
) -> ChatResponse:
    short_term = ShortTermMemoryManager(get_redis_client())
    service = ChatService(
        llm=request.app.state.llm,
        model_client=request.app.state.model_client,
        short_term=short_term,
        system_prompt=request.app.state.system_prompt,
        rag=request.app.state.rag,
        minio=request.app.state.minio,
    )
    reply = await service.process_message(
        user_id=current_user.id,
        conversation_id=payload.conversation_id,
        user_message=payload.message,
        session=session,
    )
    return ChatResponse(response=reply)

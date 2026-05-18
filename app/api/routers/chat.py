"""Chat HTTP endpoints.

Routers MUST stay thin: parse the request, hand off to `app.services.chat_service`,
return the response. No SQL, no Redis, no LLM calls here.
"""
from fastapi import APIRouter

router = APIRouter(prefix="/chat", tags=["chat"])


@router.get("/health")
async def health() -> dict[str, str]:
    """Cheap liveness probe for the chat surface."""
    return {"status": "ok"}

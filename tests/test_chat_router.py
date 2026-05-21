"""Integration tests for POST /api/chat/.

Drives the real router + ChatService over httpx.AsyncClient via
ASGITransport (no live server). Mocks the seams that need external
services: get_current_user, get_db, get_redis_client, and the LLM /
model_server / memory_service collaborators.

Focus areas:
  * authenticated user_id flows from the JWT-decoded principal into
    ChatService.process_message
  * short-term memory keys are namespaced by user_id (two users can
    share a conversation_id without colliding)
  * write_memory tool uses the authenticated user, not anything from
    the LLM's args
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api.deps import get_current_user
from app.api.routers.chat import router as chat_router
from app.db.session import get_db
from app.domain.memory import MemoryRead
from app.domain.users import UserRead
from app.domain.enums import IssueLabel, MemoryType  # noqa: F401 — used by tests
from app.domain.inference import ClassificationResponse


# ---------------------------------------------------------------------------
# Fake collaborators
# ---------------------------------------------------------------------------

class FakeAsyncRedis:
    """In-memory async-redis duck. Backs the real ShortTermMemoryManager."""

    def __init__(self) -> None:
        self.store: dict[str, str] = {}

    async def get(self, key: str):
        return self.store.get(key)

    async def set(self, key: str, value: str, ex: int | None = None) -> None:
        self.store[key] = value

    async def delete(self, key: str) -> None:
        self.store.pop(key, None)


def _user(uid: UUID, email: str) -> UserRead:
    return UserRead(
        id=uid,
        email=email,
        is_active=True,
        is_superuser=False,
        role="user",
    )


def _fake_text_response(text: str):
    return SimpleNamespace(text=text, function_calls=None, candidates=[])


def _fake_tool_response(tool_calls: list[tuple[str, dict]]):
    return SimpleNamespace(
        text="",
        function_calls=[SimpleNamespace(name=n, args=a) for n, a in tool_calls],
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model"))],
    )


# ---------------------------------------------------------------------------
# App + client fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def fake_redis() -> FakeAsyncRedis:
    return FakeAsyncRedis()


@pytest.fixture
def llm():
    m = MagicMock()
    m.generate_with_contents = AsyncMock(return_value=_fake_text_response("ack"))
    return m


@pytest.fixture
def model_client():
    """Default classify return value — the chat service pre-classifies
    every message before the ReAct loop. Tests can override to assert
    on the in-loop tool dispatch."""
    m = MagicMock()
    m.classify = AsyncMock(
        return_value=ClassificationResponse(
            label=IssueLabel.QUESTION, confidence=0.5
        )
    )
    m.ner = AsyncMock()
    m.summarize = AsyncMock()
    return m


@pytest.fixture
def test_app(llm, model_client, fake_redis, monkeypatch):
    """A minimal FastAPI app with only the chat router mounted.

    All external collaborators are stubbed: LLM, model_server, Redis,
    DB session, and memory_service functions. get_current_user is left
    unset here so each test installs its own override.
    """
    app = FastAPI()
    app.include_router(chat_router, prefix="/api/chat")

    app.state.llm = llm
    app.state.model_client = model_client
    app.state.system_prompt = "TEST_SYSTEM"

    # Stub RAGService — no real corpus queries in the router test.
    from app.services.rag_service import RetrievalResult

    rag = MagicMock()
    rag.retrieve_context = AsyncMock(
        return_value=RetrievalResult(markdown="", issue_hits=[], docs_hits=[])
    )
    app.state.rag = rag

    # Stub MinioClient — snapshots are fire-and-forget; not exercised here.
    app.state.minio = None

    # get_redis_client() is called directly inside the route — not via
    # Depends — so we monkey-patch the module-level reference.
    monkeypatch.setattr(
        "app.api.routers.chat.get_redis_client", lambda: fake_redis
    )

    # Default memory_service stubs — individual tests can override.
    async def _retrieve(*_args, **_kwargs):
        return ""

    async def _save(session, user_id, content, memory_type):
        return MemoryRead(
            id=uuid4(),
            user_id=user_id,
            memory_type=memory_type,
            content=content,
        )

    monkeypatch.setattr(
        "app.services.chat_service.memory_service.retrieve_relevant_memories",
        _retrieve,
    )
    monkeypatch.setattr(
        "app.services.chat_service.memory_service.save_long_term_memory", _save
    )

    # get_db override — yield a MagicMock; nothing in this path actually
    # touches SQL because memory_service is stubbed above.
    async def _fake_get_db():
        yield MagicMock()

    app.dependency_overrides[get_db] = _fake_get_db
    return app


@pytest.fixture
async def client(test_app):
    transport = ASGITransport(app=test_app)
    async with AsyncClient(transport=transport, base_url="http://test") as c:
        yield c


def _with_user(app: FastAPI, user: UserRead) -> None:
    app.dependency_overrides[get_current_user] = lambda: user


# ---------------------------------------------------------------------------
# Auth wiring
# ---------------------------------------------------------------------------

async def test_unauthenticated_request_is_rejected(client):
    """No Authorization header → HTTPBearer rejects before our handler.

    FastAPI returns 401 here (newer versions) or 403 (older). Both are
    "not authenticated" — what matters is the route never runs.
    """
    resp = await client.post(
        "/api/chat/", json={"conversation_id": "c1", "message": "hi"}
    )
    assert resp.status_code in (401, 403)


async def test_authenticated_request_returns_chat_response_shape(
    client, test_app, user_id_a
):
    _with_user(test_app, _user(user_id_a, "a@example.com"))

    resp = await client.post(
        "/api/chat/", json={"conversation_id": "c1", "message": "hi"}
    )

    assert resp.status_code == 200
    body = resp.json()
    assert list(body.keys()) == ["response"]
    assert body["response"] == "ack"


# ---------------------------------------------------------------------------
# User isolation in Redis short-term memory
# ---------------------------------------------------------------------------

async def test_two_users_with_same_conversation_id_do_not_collide(
    client, test_app, fake_redis, user_id_a, user_id_b
):
    """Identical conversation_id, different authenticated users → two keys."""
    _with_user(test_app, _user(user_id_a, "a@example.com"))
    resp_a = await client.post(
        "/api/chat/",
        json={"conversation_id": "shared", "message": "A's secret message"},
    )
    assert resp_a.status_code == 200

    _with_user(test_app, _user(user_id_b, "b@example.com"))
    resp_b = await client.post(
        "/api/chat/",
        json={"conversation_id": "shared", "message": "B's question"},
    )
    assert resp_b.status_code == 200

    key_a = f"chat:{user_id_a}:shared"
    key_b = f"chat:{user_id_b}:shared"
    assert key_a in fake_redis.store
    assert key_b in fake_redis.store
    assert key_a != key_b

    # And user B's history cannot contain user A's message.
    assert "A's secret message" not in fake_redis.store[key_b]


async def test_users_history_is_keyed_by_authenticated_principal_only(
    client, test_app, fake_redis, user_id_a
):
    """The user_id used for keying is the authenticated one, not anything
    from the request body. The body has no user field anyway, but we
    pin this property explicitly."""
    _with_user(test_app, _user(user_id_a, "a@example.com"))

    await client.post(
        "/api/chat/", json={"conversation_id": "c1", "message": "remember me"}
    )

    assert f"chat:{user_id_a}:c1" in fake_redis.store


# ---------------------------------------------------------------------------
# Long-term memory writes use the authenticated user
# ---------------------------------------------------------------------------

async def test_write_memory_records_authenticated_user(
    client, test_app, llm, user_id_a, monkeypatch
):
    """The LLM cannot spoof the user_id for memory writes — the router
    passes the authenticated principal."""
    _with_user(test_app, _user(user_id_a, "a@example.com"))

    captured: dict = {}

    async def _save(session, user_id, content, memory_type):
        captured["user_id"] = user_id
        captured["content"] = content
        return MemoryRead(
            id=uuid4(),
            user_id=user_id,
            memory_type=memory_type,
            content=content,
        )

    monkeypatch.setattr(
        "app.services.chat_service.memory_service.save_long_term_memory", _save
    )

    llm.generate_with_contents.side_effect = [
        _fake_tool_response(
            [("write_memory", {"fact": "uses pytest", "memory_type": "procedural"})]
        ),
        _fake_text_response("saved!"),
    ]

    resp = await client.post(
        "/api/chat/",
        json={"conversation_id": "mem", "message": "please remember"},
    )

    assert resp.status_code == 200
    assert captured["user_id"] == user_id_a
    assert captured["content"] == "uses pytest"


# ---------------------------------------------------------------------------
# Resilience surfaces through the HTTP boundary as 200, not 500
# ---------------------------------------------------------------------------

async def test_classify_tool_failure_returns_200_not_500(
    client, test_app, llm, model_client, user_id_a
):
    """When the model server is unreachable, the LLM gets an error
    payload back; the user sees a graceful string and an HTTP 200."""
    from app.core.exceptions import ModelServerUnavailableError

    _with_user(test_app, _user(user_id_a, "a@example.com"))

    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("classify_issue", {"text": "boom"})]),
        _fake_text_response("Sorry, I couldn't classify that right now."),
    ]
    model_client.classify.side_effect = ModelServerUnavailableError()

    resp = await client.post(
        "/api/chat/", json={"conversation_id": "c1", "message": "classify"}
    )

    assert resp.status_code == 200
    assert "Sorry" in resp.json()["response"]


async def test_invalid_payload_returns_422(client, test_app, user_id_a):
    """Missing required field → FastAPI/Pydantic 422, never a 500."""
    _with_user(test_app, _user(user_id_a, "a@example.com"))
    resp = await client.post("/api/chat/", json={"conversation_id": "c1"})
    assert resp.status_code == 422

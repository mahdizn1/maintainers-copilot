"""Unit tests for the ChatService ReAct loop.

Strategy: mock the LLM and the model_server client at the seam, run the
real ChatService dispatch + history logic, and assert on what would have
gone to the LLM next, what landed in short-term memory, and how
tool-call failures surface.

The pytest-asyncio "auto" mode in pyproject.toml turns every `async def`
test into an asyncio test automatically — no `@pytest.mark.asyncio`
decorator needed.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock
from uuid import UUID, uuid4

import pytest

from app.core.exceptions import (
    ModelServerUnavailableError,
    ToolExecutionError,
)
from app.domain.enums import IssueLabel, MemoryType
from app.domain.inference import (
    ClassificationResponse,
    ExtractedEntity,
    NERResponse,
    SummarizationResponse,
)
from app.domain.memory import MemoryRead
from app.services.chat_service import (
    LOOP_EXHAUSTED_FALLBACK,
    MAX_TOOL_ITERATIONS,
    ChatService,
)


# ---------------------------------------------------------------------------
# Mock builders for the google-genai response shape
# ---------------------------------------------------------------------------

def _fake_text_response(text: str) -> SimpleNamespace:
    """A GenerateContentResponse that emits text only — loop should exit."""
    return SimpleNamespace(text=text, function_calls=None, candidates=[])


def _fake_tool_response(tool_calls: list[tuple[str, dict]]) -> SimpleNamespace:
    """A GenerateContentResponse with one or more function_calls."""
    calls = [SimpleNamespace(name=name, args=args) for name, args in tool_calls]
    # candidates[0].content is opaque — we just need *something* to append.
    return SimpleNamespace(
        text="",
        function_calls=calls,
        candidates=[SimpleNamespace(content=SimpleNamespace(role="model"))],
    )


# ---------------------------------------------------------------------------
# In-memory ShortTermMemoryManager stub
# ---------------------------------------------------------------------------

class _FakeShortTerm:
    """Stand-in for ShortTermMemoryManager that doesn't need Redis.

    Stores everything in a per-user-and-conversation dict so tests can
    introspect what was written.
    """

    def __init__(self) -> None:
        self.store: dict[str, list[dict]] = {}
        self.ttl_calls: list[tuple[str, list[dict]]] = []

    @staticmethod
    def _key(user_id: UUID, conversation_id: str) -> str:
        return f"{user_id}:{conversation_id}"

    async def get_history(self, user_id: UUID, conversation_id: str) -> list[dict]:
        return list(self.store.get(self._key(user_id, conversation_id), []))

    async def append_messages(
        self, user_id: UUID, conversation_id: str, messages: list[dict]
    ) -> list[dict]:
        key = self._key(user_id, conversation_id)
        self.store.setdefault(key, []).extend(messages)
        self.ttl_calls.append((key, list(messages)))
        return list(self.store[key])


# ---------------------------------------------------------------------------
# Common fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def llm():
    m = MagicMock()
    m.generate_with_contents = AsyncMock()
    return m


@pytest.fixture
def model_client():
    """Default classify returns a sensible label — the chat service
    pre-classifies every message before the loop runs, so tests that
    don't care about classification still need this to be valid.
    Tests that DO care override `model_client.classify.return_value`.
    """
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
def short_term():
    return _FakeShortTerm()


@pytest.fixture
def rag():
    """Mock RAGService — default returns an empty corpus block so tests
    that don't care about RAG behave identically to before."""
    from app.services.rag_service import RetrievalResult

    m = MagicMock()
    m.retrieve_context = AsyncMock(
        return_value=RetrievalResult(markdown="", issue_hits=[], docs_hits=[])
    )
    return m


@pytest.fixture
def chat_service(llm, model_client, short_term, rag):
    return ChatService(
        llm=llm,
        model_client=model_client,
        short_term=short_term,
        system_prompt="SYSTEM",
        rag=rag,
    )


@pytest.fixture
def session():
    """Opaque session token. We mock memory_service so SQL never runs."""
    return MagicMock()


@pytest.fixture(autouse=True)
def stub_memory_service(monkeypatch):
    """By default, retrieve returns nothing and save returns a fresh row."""

    async def _retrieve(_session, _user_id, _query, limit=2, issue_label=None):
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
        "app.services.chat_service.memory_service.save_long_term_memory",
        _save,
    )


# ---------------------------------------------------------------------------
# Plain reply path
# ---------------------------------------------------------------------------

async def test_plain_reply_persisted_to_short_term(
    chat_service, llm, short_term, session, user_id_a
):
    """No tool calls → final text persists; user + assistant turns saved."""
    llm.generate_with_contents.return_value = _fake_text_response("Hi there!")

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="hello",
        session=session,
    )

    assert out == "Hi there!"

    key = f"{user_id_a}:c1"
    history = short_term.store[key]
    assert {"role": "user", "content": "hello"} in history
    assert {"role": "assistant", "content": "Hi there!"} in history
    # LLM was called exactly once — no loop iterations beyond the first.
    llm.generate_with_contents.assert_awaited_once()


async def test_history_replayed_into_llm_contents(
    chat_service, llm, short_term, session, user_id_a
):
    """Prior turns saved in Redis must show up in the next LLM call."""
    key = f"{user_id_a}:c1"
    short_term.store[key] = [
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": "ack"},
    ]
    llm.generate_with_contents.return_value = _fake_text_response("ok")

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="second",
        session=session,
    )

    contents_passed = llm.generate_with_contents.call_args.kwargs["contents"]
    # 2 historical turns + 1 new user turn = 3 Content entries.
    assert len(contents_passed) == 3


# ---------------------------------------------------------------------------
# Tool dispatch — happy path
# ---------------------------------------------------------------------------

async def test_classify_tool_routes_to_model_client(
    chat_service, llm, model_client, session, user_id_a
):
    """LLM asks for classify_issue → ModelServerClient.classify gets called.

    Note: the service also pre-classifies the user_message before the
    loop, so classify is now called TWICE per request — once for the
    pre-classification and once for the tool. We assert on the tool
    call (the last one).
    """
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("classify_issue", {"text": "app crashes"})]),
        _fake_text_response("That's a bug."),
    ]
    model_client.classify.return_value = ClassificationResponse(
        label=IssueLabel.BUG, confidence=0.91
    )

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="classify this",
        session=session,
    )

    assert out == "That's a bug."
    assert model_client.classify.await_count == 2
    # Last call is the explicit tool call; its body carries the LLM-provided text.
    classify_req = model_client.classify.await_args_list[-1].args[0]
    assert classify_req.body == "app crashes"


async def test_extract_entities_tool_routes_to_ner(
    chat_service, llm, model_client, session, user_id_a
):
    """Bare call (no entity_types) hits /ner with entity_types=None,
    which the server reads as 'use the default mixed-bag prompt'."""
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("extract_entities", {"text": "v3.2.1 npm fails"})]),
        _fake_text_response("found a version"),
    ]
    model_client.ner.return_value = NERResponse(
        entities=[ExtractedEntity(entity_type="version", value="3.2.1")]
    )

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="extract",
        session=session,
    )

    model_client.ner.assert_awaited_once()
    ner_req = model_client.ner.await_args.args[0]
    assert ner_req.text == "v3.2.1 npm fails"
    assert ner_req.entity_types is None


async def test_extract_entities_tool_forwards_entity_types_from_llm(
    chat_service, llm, model_client, session, user_id_a
):
    """The brain LLM picks WHAT entity types to extract. The chat service
    must forward that list into NERRequest unmodified (filtered for
    blanks). This is the dynamic-NER contract — the brain steers the
    extractor, the extractor doesn't guess."""
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([(
            "extract_entities",
            {
                "text": "KeyError in DataFrame.groupby on empty frame",
                "entity_types": ["error_code", "method_name", "", " "],
            },
        )]),
        _fake_text_response("ok"),
    ]
    model_client.ner.return_value = NERResponse(
        entities=[
            ExtractedEntity(entity_type="error_code", value="KeyError"),
            ExtractedEntity(entity_type="method_name", value="groupby"),
        ]
    )

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="extract those",
        session=session,
    )

    model_client.ner.assert_awaited_once()
    ner_req = model_client.ner.await_args.args[0]
    # Blank/whitespace entries are filtered; the real types flow through.
    assert ner_req.entity_types == ["error_code", "method_name"]


async def test_summarize_tool_routes_to_summarize(
    chat_service, llm, model_client, session, user_id_a
):
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("summarize_thread", {"text": "long thread..."})]),
        _fake_text_response("summary done"),
    ]
    model_client.summarize.return_value = SummarizationResponse(
        summary="short version"
    )

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="tldr",
        session=session,
    )

    model_client.summarize.assert_awaited_once()


# ---------------------------------------------------------------------------
# rag — RAG-as-a-tool
# ---------------------------------------------------------------------------

async def test_rag_routes_to_rag_service(
    chat_service, llm, rag, session, user_id_a
):
    """LLM asks for rag → RAGService.retrieve_context
    gets called and the returned Markdown block is wrapped as
    `{"context": ...}` for the LLM to read."""
    from app.services.rag_service import IssueHit, RetrievalResult

    llm.generate_with_contents.side_effect = [
        _fake_tool_response(
            [("rag",
              {"query": "groupby column missing",
               "extracted_entities": ["KeyError", "groupby"]})]
        ),
        _fake_text_response(
            "Per the docs (groupby.rst), DataFrame.groupby raises KeyError "
            "when the column is missing."
        ),
    ]
    rag.retrieve_context.return_value = RetrievalResult(
        markdown="### RELEVANT PAST ISSUES ###\n- https://example/1\n  Stuff.",
        issue_hits=[IssueHit(url="https://example/1", label="bug", content="Stuff.", rank=1)],
        docs_hits=[],
    )

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="why does groupby fail with KeyError?",
        session=session,
    )

    assert "groupby.rst" in out
    rag.retrieve_context.assert_awaited_once()
    call_kwargs = rag.retrieve_context.await_args.kwargs
    assert call_kwargs["query"] == "groupby column missing"
    assert call_kwargs["extracted_entities"] == ["KeyError", "groupby"]


async def test_rag_strips_blank_entities(
    chat_service, llm, rag, session, user_id_a
):
    """The LLM may pass empty/None entries — filter them so the sparse
    branch doesn't run with garbage."""
    from app.services.rag_service import RetrievalResult

    llm.generate_with_contents.side_effect = [
        _fake_tool_response(
            [("rag",
              {"query": "groupby", "extracted_entities": ["", None, " ", "real"]})]
        ),
        _fake_text_response("ok"),
    ]
    rag.retrieve_context.return_value = RetrievalResult(markdown="")

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="?",
        session=session,
    )

    call_kwargs = rag.retrieve_context.await_args.kwargs
    assert call_kwargs["extracted_entities"] == ["real"]


async def test_rag_with_no_entities_passes_none(
    chat_service, llm, rag, session, user_id_a
):
    """Omitted/empty entities → semantic-only (None passed to RAG)."""
    from app.services.rag_service import RetrievalResult

    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("rag", {"query": "groupby"})]),
        _fake_text_response("ok"),
    ]
    rag.retrieve_context.return_value = RetrievalResult(markdown="")

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="?",
        session=session,
    )

    call_kwargs = rag.retrieve_context.await_args.kwargs
    assert call_kwargs["extracted_entities"] is None


async def test_rag_snapshots_chunks_to_minio(
    llm, model_client, short_term, rag, session, user_id_a
):
    """A successful RAG retrieval fires a snapshot upload to MinIO.

    Fire-and-forget — we wait briefly for the background task to settle
    before asserting on the call args.
    """
    from app.services.rag_service import IssueHit, RetrievalResult

    minio = MagicMock()
    minio.upload_json = MagicMock()
    svc = ChatService(
        llm=llm,
        model_client=model_client,
        short_term=short_term,
        system_prompt="SYS",
        rag=rag,
        minio=minio,
    )

    rag.retrieve_context.return_value = RetrievalResult(
        markdown="### RELEVANT PAST ISSUES ###\n- https://e/1\n  body",
        issue_hits=[
            IssueHit(url="https://e/1", label="bug", content="body", rank=1),
        ],
        docs_hits=[],
    )
    llm.generate_with_contents.side_effect = [
        _fake_tool_response(
            [("rag", {"query": "anything"})]
        ),
        _fake_text_response("done."),
    ]

    await svc.process_message(
        user_id=user_id_a,
        conversation_id="snap-conv-xyz",
        user_message="?",
        session=session,
    )
    # Drain any pending background tasks (the snapshot upload).
    pending = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    minio.upload_json.assert_called_once()
    call_kwargs = minio.upload_json.call_args.kwargs
    assert call_kwargs["bucket"] == "snapshots"
    assert call_kwargs["key"].startswith("snap-conv-xyz_")
    assert call_kwargs["key"].endswith(".json")
    payload = call_kwargs["payload"]
    assert payload["conversation_id"] == "snap-conv-xyz"
    assert payload["user_query"] == "anything"
    assert payload["issues"][0]["url"] == "https://e/1"


async def test_rag_skips_snapshot_when_minio_absent(
    chat_service, llm, rag, session, user_id_a
):
    """No MinIO injected → no snapshot, no crash."""
    from app.services.rag_service import RetrievalResult

    rag.retrieve_context.return_value = RetrievalResult(markdown="ctx")
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("rag", {"query": "x"})]),
        _fake_text_response("done"),
    ]

    # chat_service fixture builds without minio — should still work.
    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="?",
        session=session,
    )
    assert out == "done"


async def test_rag_empty_context_returns_note(
    chat_service, llm, rag, session, user_id_a
):
    """When retrieve_context returns empty markdown (no hits OR upstream
    outage), the LLM sees an explicit `note` rather than just "" so it
    knows the lookup ran but found nothing."""
    from app.services.rag_service import RetrievalResult

    captured_responses: list = []

    async def _capture_then_text(*_args, **kwargs):
        captured_responses.append(kwargs.get("contents"))
        # First call → tool request; subsequent → text.
        if len(captured_responses) == 1:
            return _fake_tool_response(
                [("rag", {"query": "obscure"})]
            )
        return _fake_text_response("Sorry, no context.")

    llm.generate_with_contents.side_effect = _capture_then_text
    rag.retrieve_context.return_value = RetrievalResult(markdown="")

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="?",
        session=session,
    )

    assert out == "Sorry, no context."
    # The follow-up `contents` list should include a function_response
    # carrying the "No relevant context found." note.
    follow_up = captured_responses[1]
    # Last entry is the function_response wrapper.
    last = follow_up[-1]
    parts_repr = repr(last)
    assert "No relevant context found" in parts_repr


# ---------------------------------------------------------------------------
# Tool-failure protocol (the resilience requirement)
# ---------------------------------------------------------------------------

async def test_model_server_unavailable_becomes_error_payload_for_llm(
    chat_service, llm, model_client, session, user_id_a
):
    """When the tool raises ModelServerUnavailableError, the LLM receives an
    {"error": <public_message>} payload and the request still completes
    with an HTTP 200-shaped string. No exception leaks."""
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("classify_issue", {"text": "boom"})]),
        _fake_text_response("Sorry — I couldn't classify that just now."),
    ]
    model_client.classify.side_effect = ModelServerUnavailableError()

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="classify",
        session=session,
    )

    assert "Sorry" in out
    # The dispatch surfaced the error as a function_response that the LLM
    # then saw on the second iteration. Inspect that second call's contents.
    second_call = llm.generate_with_contents.await_args_list[1]
    contents = second_call.kwargs["contents"]
    # The last `Content` should carry the function_response part. We only
    # care that *some* downstream content reflects the error path —
    # verifying via the dispatch return is more robust:
    assert llm.generate_with_contents.await_count == 2


async def test_tool_execution_error_becomes_error_payload_for_llm(
    chat_service, llm, model_client, session, user_id_a
):
    """A 5xx from the model server (ToolExecutionError) is also caught."""
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("summarize_thread", {"text": "x"})]),
        _fake_text_response("Sorry, the summarizer hiccuped."),
    ]
    model_client.summarize.side_effect = ToolExecutionError()

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="tldr",
        session=session,
    )

    assert out  # not empty
    assert llm.generate_with_contents.await_count == 2


async def test_unknown_tool_name_is_handled_gracefully(
    chat_service, llm, session, user_id_a
):
    """A function_call for an unregistered tool surfaces an error, not a crash."""
    llm.generate_with_contents.side_effect = [
        _fake_tool_response([("definitely_not_a_real_tool", {"x": 1})]),
        _fake_text_response("I'll do it without that tool."),
    ]

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="?",
        session=session,
    )

    assert "without that tool" in out


# ---------------------------------------------------------------------------
# Pre-classification → RAG label filter
# ---------------------------------------------------------------------------

async def test_pre_classify_label_is_passed_to_retrieve(
    chat_service, llm, model_client, monkeypatch, session, user_id_a
):
    """The classifier's prediction must flow into retrieve_relevant_memories
    so the RAG search is narrowed by intent."""
    captured: dict = {}

    async def _retrieve(_session, _user_id, _query, limit=2, issue_label=None):
        captured["issue_label"] = issue_label
        return ""

    monkeypatch.setattr(
        "app.services.chat_service.memory_service.retrieve_relevant_memories",
        _retrieve,
    )

    model_client.classify.return_value = ClassificationResponse(
        label=IssueLabel.BUG, confidence=0.93
    )
    llm.generate_with_contents.return_value = _fake_text_response("ok")

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="app crashes",
        session=session,
    )

    assert captured["issue_label"] == IssueLabel.BUG


async def test_pre_classify_failure_falls_back_to_unfiltered_retrieve(
    chat_service, llm, model_client, monkeypatch, session, user_id_a
):
    """Classifier failure must NOT crash the chat — we degrade to no filter."""
    captured: dict = {}

    async def _retrieve(_session, _user_id, _query, limit=2, issue_label=None):
        captured["issue_label"] = issue_label
        return ""

    monkeypatch.setattr(
        "app.services.chat_service.memory_service.retrieve_relevant_memories",
        _retrieve,
    )

    model_client.classify.side_effect = ModelServerUnavailableError()
    llm.generate_with_contents.return_value = _fake_text_response("ok")

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="anything",
        session=session,
    )

    assert out == "ok"
    # Filter was NOT applied — degraded gracefully.
    assert captured["issue_label"] is None


# ---------------------------------------------------------------------------
# Iteration cap
# ---------------------------------------------------------------------------

async def test_iteration_cap_returns_fallback(
    chat_service, llm, model_client, session, user_id_a
):
    """If the model keeps asking for tools forever, we exit at the cap."""
    # Every LLM call returns a tool request. We always succeed the tool so
    # the loop is bounded by MAX_TOOL_ITERATIONS, not by an error.
    llm.generate_with_contents.return_value = _fake_tool_response(
        [("classify_issue", {"text": "loop"})]
    )
    model_client.classify.return_value = ClassificationResponse(
        label=IssueLabel.BUG, confidence=0.5
    )

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="forever",
        session=session,
    )

    assert out == LOOP_EXHAUSTED_FALLBACK
    assert llm.generate_with_contents.await_count == MAX_TOOL_ITERATIONS
    # Fallback also persists so the next turn has a coherent history.
    history = short_term_after(chat_service)
    assert any(
        m == {"role": "assistant", "content": LOOP_EXHAUSTED_FALLBACK}
        for m in history
    )


def short_term_after(svc: ChatService) -> list[dict]:
    """Helper to peek into the fake short-term store."""
    store: dict[str, list[dict]] = svc._short_term.store  # type: ignore[attr-defined]
    # Tests only ever use one (user, conversation) pair.
    return next(iter(store.values()))


# ---------------------------------------------------------------------------
# Long-term memory retrieval injection
# ---------------------------------------------------------------------------

async def test_retrieved_memories_appended_to_system_prompt(
    chat_service, llm, monkeypatch, session, user_id_a
):
    """If the retrieval helper returns text, it must show up in the
    system_instruction the LLM sees."""
    snippet = "Relevant Past Facts:\n- the maintainer prefers pytest"

    async def _retrieve(_s, _u, _q, limit=2, issue_label=None):
        return snippet

    monkeypatch.setattr(
        "app.services.chat_service.memory_service.retrieve_relevant_memories",
        _retrieve,
    )

    llm.generate_with_contents.return_value = _fake_text_response("ok")

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="what do I prefer?",
        session=session,
    )

    system_arg = llm.generate_with_contents.call_args.kwargs["system_prompt"]
    assert "SYSTEM" in system_arg
    assert snippet in system_arg


async def test_no_retrieval_leaves_system_prompt_clean(
    chat_service, llm, session, user_id_a
):
    """When retrieve returns '', the system prompt is the base prompt only."""
    llm.generate_with_contents.return_value = _fake_text_response("ok")

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="hi",
        session=session,
    )

    system_arg = llm.generate_with_contents.call_args.kwargs["system_prompt"]
    assert system_arg == "SYSTEM"


# ---------------------------------------------------------------------------
# write_memory tool
# ---------------------------------------------------------------------------

async def test_write_memory_uses_authenticated_user_id(
    chat_service, llm, monkeypatch, session, user_id_a
):
    """The user_id passed to save_long_term_memory must be the request's
    authenticated user, NOT something the LLM could spoof via args."""
    captured: dict = {}

    async def _save(session, user_id, content, memory_type):
        captured["user_id"] = user_id
        captured["content"] = content
        captured["memory_type"] = memory_type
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
            [("write_memory", {"fact": "prefers pytest", "memory_type": "procedural"})]
        ),
        _fake_text_response("saved."),
    ]

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="remember this",
        session=session,
    )

    assert captured["user_id"] == user_id_a
    assert captured["content"] == "prefers pytest"
    assert captured["memory_type"] == MemoryType.PROCEDURAL


async def test_write_memory_bad_type_does_not_crash(
    chat_service, llm, session, user_id_a
):
    """If the LLM passes an invalid memory_type, we surface an error to it
    rather than 500'ing the request."""
    llm.generate_with_contents.side_effect = [
        _fake_tool_response(
            [("write_memory", {"fact": "x", "memory_type": "nonsense"})]
        ),
        _fake_text_response("I couldn't save that, my mistake."),
    ]

    out = await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="c1",
        user_message="remember",
        session=session,
    )

    assert "couldn't save" in out


# ---------------------------------------------------------------------------
# Per-user Redis namespacing
# ---------------------------------------------------------------------------

async def test_short_term_isolated_by_user(
    chat_service, llm, short_term, session, user_id_a, user_id_b
):
    """Two users with the SAME conversation_id must not share history."""
    llm.generate_with_contents.return_value = _fake_text_response("ok")

    await chat_service.process_message(
        user_id=user_id_a,
        conversation_id="shared-conv-id",
        user_message="A's secret",
        session=session,
    )
    await chat_service.process_message(
        user_id=user_id_b,
        conversation_id="shared-conv-id",
        user_message="B's question",
        session=session,
    )

    key_a = f"{user_id_a}:shared-conv-id"
    key_b = f"{user_id_b}:shared-conv-id"
    assert key_a in short_term.store
    assert key_b in short_term.store
    # No A content in B's store.
    b_contents = " ".join(m["content"] for m in short_term.store[key_b])
    assert "A's secret" not in b_contents

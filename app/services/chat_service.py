"""Chat service — owns the ReAct tool-calling loop.

Per CLAUDE.md §2: services orchestrate. This service combines four
collaborators and never writes SQL or HTTP itself:

  * `ShortTermMemoryManager` — Redis history with explicit 4h TTL.
  * `memory_service.retrieve_relevant_memories` — long-term RAG.
  * `ModelServerClient` — classifier / NER / summarizer over HTTP.
  * `CopilotLLM` — Gemini wrapper.

The loop is intentionally manual (not the SDK's automatic function
calling): we need to intercept every tool dispatch and translate
`ModelServerUnavailableError` / `ToolExecutionError` into a structured
function_response that the LLM can apologize for, rather than letting
the request 500.

## Closure binding for `write_memory` (rubric §Rule 2)

`write_memory` is the one tool the LLM could turn into an IDOR if we
let it. The tool surface MUST NOT expose `user_id` as a parameter the
LLM can populate. The defensive design here is two-layered:

  1. The `FunctionDeclaration` exposes only `fact` + `memory_type` —
     the LLM literally cannot ask for a different user.
  2. `write_memory` is built as a nested coroutine inside
     `process_message(user_id, ...)`. The trusted `user_id` is captured
     by closure and forwarded straight to the repository. There is no
     intermediate parameter the LLM could spoof and no instance method
     to reach for it from outside the request.

Every memory write also produces an `audit_logs` row inside the same
request transaction (see `memory_service.save_long_term_memory`).
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from datetime import datetime, timezone
from uuid import UUID

import structlog
from google.genai import types
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import (
    CopilotError,
    ModelServerUnavailableError,
    ToolExecutionError,
    UpstreamError,
)
from app.domain.enums import IssueLabel, MemoryType
from app.domain.inference import (
    ClassificationRequest,
    NERRequest,
    SummarizationRequest,
)
from app.infra.llm_provider import CopilotLLM
from app.infra.minio_client import MinioClient
from app.infra.model_client import ModelServerClient
from app.services import memory_service
from app.services.rag_service import RAGService, RetrievalResult
from app.services.short_term_memory import ShortTermMemoryManager

logger = structlog.get_logger(__name__)

# Hard cap on loop iterations. If the LLM is still calling tools after
# this many rounds, something is wrong — we cut it off and apologize
# instead of letting a request hang forever.
MAX_TOOL_ITERATIONS: int = 6

# Polite fallback used when the loop cap is hit. Persisted to Redis like
# any other assistant turn so the user can follow up.
LOOP_EXHAUSTED_FALLBACK: str = (
    "I'm having trouble assembling an answer right now. "
    "Could you rephrase that, or try again in a moment?"
)

# Per-conversation retrieval snapshot bucket. The rubric calls for
# "MinIO holds per-conversation retrieved-chunks snapshots for the last
# N conversations" — we write one object per RAG call here. Retention /
# N-tail trimming is a separate housekeeping concern.
SNAPSHOT_BUCKET: str = "snapshots"

# The ReAct tool name set declared to the LLM. Rubric Rule 1 requires
# exactly these five — and only these five — to keep the tool surface
# auditable.
TOOL_RAG: str = "rag"
TOOL_CLASSIFY: str = "classify_issue"
TOOL_EXTRACT: str = "extract_entities"
TOOL_SUMMARIZE: str = "summarize_thread"
TOOL_WRITE_MEMORY: str = "write_memory"


# ---------------------------------------------------------------------------
# Tool declarations
# ---------------------------------------------------------------------------

def _build_tool_declarations() -> list[types.Tool]:
    """Return the FunctionDeclaration set Gemini will see.

    Names and arg shapes line up with the wrapper docs in
    `prompts/system_prompt.txt`. If you rename a tool here, update the
    prompt in the same PR.

    Note: `write_memory` does NOT expose `user_id`. The trusted user
    flows in via closure in `process_message` — see the module
    docstring for the why.
    """
    str_param = lambda desc: types.Schema(  # noqa: E731 — local helper
        type=types.Type.STRING, description=desc
    )

    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=TOOL_CLASSIFY,
                    description=(
                        "Classify a GitHub issue or message into one of "
                        "bug | feature | docs | question. Use when the user "
                        "asks 'what kind of issue is this' or pastes a raw "
                        "issue body and wants quick triage."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={"text": str_param("The issue body or message to classify.")},
                        required=["text"],
                    ),
                ),
                types.FunctionDeclaration(
                    name=TOOL_EXTRACT,
                    description=(
                        "Pull structured entities out of a wall of text. "
                        "Use BEFORE calling `rag` when the question "
                        "mentions specific identifiers worth keyword-"
                        "filtering on — the extracted values feed "
                        "`rag`'s sparse branch. You CHOOSE what to look "
                        "for: pass `entity_types` (e.g. ['error_code', "
                        "'function_name', 'method_name']) to direct the "
                        "extractor at exactly the kinds of identifiers "
                        "this question depends on. Omit `entity_types` "
                        "for a generic mixed-bag extraction "
                        "(package_name, version, file_path, error_code, "
                        "username)."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "text": str_param(
                                "Text to extract entities from."
                            ),
                            "entity_types": types.Schema(
                                type=types.Type.ARRAY,
                                items=types.Schema(type=types.Type.STRING),
                                description=(
                                    "Optional list of entity types to "
                                    "extract (e.g. ['error_code', "
                                    "'function_name']). The model returns "
                                    "ONLY entities matching these types. "
                                    "Omit for the default mixed-bag "
                                    "extraction."
                                ),
                            ),
                        },
                        required=["text"],
                    ),
                ),
                types.FunctionDeclaration(
                    name=TOOL_SUMMARIZE,
                    description=(
                        "Compress a long issue or PR thread into a digest. "
                        "Use when the user pastes >30 lines of thread or "
                        "asks 'what is happening on issue X'."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "text": str_param("Full thread text to summarize.")
                        },
                        required=["text"],
                    ),
                ),
                types.FunctionDeclaration(
                    name=TOOL_RAG,
                    description=(
                        "Two-branch retrieval over the curated maintainer "
                        "knowledge base (past pandas issues + official "
                        "documentation). Returns a Markdown block with "
                        "'### RELEVANT PAST ISSUES ###' (hybrid dense + "
                        "sparse, RRF-fused) and '### OFFICIAL "
                        "DOCUMENTATION ###' (multi-query, deduped). Use "
                        "this when the user asks about pandas behavior, "
                        "an error message, or how to do something. "
                        "Optionally pass `extracted_entities` (error "
                        "class names, function names, package names) to "
                        "improve the keyword half of the issues branch — "
                        "call `extract_entities` first if the question "
                        "contains specific identifiers."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": str_param(
                                "Free-text query to look up in the corpus. "
                                "Use the user's natural-language question, "
                                "lightly normalized if needed."
                            ),
                            "extracted_entities": types.Schema(
                                type=types.Type.ARRAY,
                                items=types.Schema(type=types.Type.STRING),
                                description=(
                                    "Optional keyword list (error names, "
                                    "function names, etc.) for the sparse "
                                    "search. Omit to let RAG fall back to "
                                    "the raw query for sparse matching."
                                ),
                            ),
                        },
                        required=["query"],
                    ),
                ),
                types.FunctionDeclaration(
                    name=TOOL_WRITE_MEMORY,
                    description=(
                        "Persist a stable fact about the maintainer to "
                        "long-term memory. Use AFTER the user states a "
                        "preference or decision worth remembering next "
                        "session. Do not use for transient chatter. The "
                        "tool runs against the authenticated user — the "
                        "LLM cannot specify which user the fact is for."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "fact": str_param(
                                "The fact to remember, phrased as a "
                                "self-contained statement."
                            ),
                            "memory_type": types.Schema(
                                type=types.Type.STRING,
                                enum=["episodic", "semantic", "procedural"],
                                description=(
                                    "Type of memory. Default 'semantic' "
                                    "for plain facts; 'episodic' for "
                                    "specific events; 'procedural' for "
                                    "how-to / workflow preferences."
                                ),
                            ),
                        },
                        required=["fact"],
                    ),
                ),
            ]
        )
    ]


# Type alias for the per-request tool callable. Every closure built in
# `process_message` matches this shape: take the LLM-supplied args dict,
# return the function_response payload as a dict.
ToolFn = Callable[[dict], Awaitable[dict]]


# ---------------------------------------------------------------------------
# Service
# ---------------------------------------------------------------------------

class ChatService:
    """Owns the ReAct loop. One instance per request is fine."""

    def __init__(
        self,
        llm: CopilotLLM,
        model_client: ModelServerClient,
        short_term: ShortTermMemoryManager,
        system_prompt: str,
        rag: RAGService,
        minio: MinioClient | None = None,
    ) -> None:
        self._llm = llm
        self._model_client = model_client
        self._short_term = short_term
        self._base_system_prompt = system_prompt
        self._rag = rag
        self._minio = minio
        self._tools = _build_tool_declarations()

    async def process_message(
        self,
        *,
        user_id: UUID,
        conversation_id: str,
        user_message: str,
        session: AsyncSession,
    ) -> str:
        log = logger.bind(conversation_id=conversation_id, user_id=str(user_id))

        # 1. Pre-classify the incoming message so we can narrow the RAG
        #    search by intent. Classifier failure is non-fatal: we just
        #    skip the filter and search across all labels.
        issue_label = await self._classify_user_intent(user_message)
        if issue_label is not None:
            log = log.bind(intent=issue_label.value)
            log.info("user_intent_classified")

        # 2. System instructions (base prompt loaded once at startup,
        #    augmented per-request with retrieved memories filtered by
        #    the inferred intent).
        retrieved = await memory_service.retrieve_relevant_memories(
            session, user_id, user_message, issue_label=issue_label
        )
        system_prompt = self._base_system_prompt
        if retrieved:
            system_prompt = f"{self._base_system_prompt}\n\n{retrieved}"

        # 3. Short-term history + the new user turn.
        history_dicts = await self._short_term.get_history(user_id, conversation_id)
        contents: list[types.Content] = self._history_to_contents(history_dicts)
        contents.append(
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=user_message)],
            )
        )

        # 4. Build the per-request tool registry. Every callable below
        #    is a CLOSURE over the request-scoped principal (`user_id`),
        #    the conversation, and the SQL session — the LLM never gets
        #    to see or supply any of those.
        #
        #    `write_memory` is the security-critical case (rubric §2):
        #    its closure passes `user_id` straight to the repo, so the
        #    LLM cannot ask the system to write on another user's
        #    behalf (IDOR). The tool's FunctionDeclaration above
        #    deliberately does not include a `user_id` parameter.
        async def write_memory_tool(args: dict) -> dict:
            memory_type_str = args.get("memory_type", "semantic")
            try:
                memory_type = MemoryType(memory_type_str)
            except ValueError:
                return {"error": f"unknown memory_type: {memory_type_str}"}
            memory = await memory_service.save_long_term_memory(
                session=session,
                user_id=user_id,  # ← closed-over principal, NOT from args
                content=args["fact"],
                memory_type=memory_type,
            )
            return {"saved": True, "memory_id": str(memory.id)}

        tools: dict[str, ToolFn] = {
            TOOL_CLASSIFY: self._classify_issue_tool,
            TOOL_EXTRACT: self._extract_entities_tool,
            TOOL_SUMMARIZE: self._summarize_tool,
            TOOL_RAG: self._make_rag_tool(conversation_id),
            TOOL_WRITE_MEMORY: write_memory_tool,
        }

        # 5. Loop until the model emits text only.
        final_text: str | None = None
        for iteration in range(MAX_TOOL_ITERATIONS):
            response = await self._llm.generate_with_contents(
                system_prompt=system_prompt,
                contents=contents,
                tools=self._tools,
            )

            function_calls = response.function_calls or []
            if not function_calls:
                final_text = (response.text or "").strip()
                break

            # Append the model's function-call turn verbatim so the next
            # iteration sees the exchange in context.
            model_turn = response.candidates[0].content
            if model_turn is not None:
                contents.append(model_turn)

            # Dispatch each call. All exceptions get turned into a
            # structured {"error": ...} response — never bubble up.
            tool_response_parts: list[types.Part] = []
            for fc in function_calls:
                result = await self._dispatch_tool(
                    tools, name=fc.name, args=dict(fc.args or {})
                )
                log.info("tool_dispatched", tool=fc.name, iteration=iteration)
                tool_response_parts.append(
                    types.Part.from_function_response(
                        name=fc.name, response=result
                    )
                )

            contents.append(
                types.Content(role="user", parts=tool_response_parts)
            )

        if final_text is None:
            log.warning("react_loop_exhausted", iterations=MAX_TOOL_ITERATIONS)
            final_text = LOOP_EXHAUSTED_FALLBACK

        # 6. Persist user + assistant turns (refreshes the 4h TTL).
        await self._short_term.append_messages(
            user_id,
            conversation_id,
            [
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": final_text},
            ],
        )
        return final_text

    # ------------------------------------------------------------------
    # Intent pre-classification
    # ------------------------------------------------------------------

    async def _classify_user_intent(
        self, user_message: str
    ) -> IssueLabel | None:
        """Best-effort classifier call. Returns the label or `None`.

        The classifier is a soft signal used to narrow RAG retrieval. If
        the model server is down or the call errors, we degrade
        gracefully: search across all labels instead of failing the
        whole request. Same resilience guarantee as the in-loop tool
        calls.
        """
        try:
            resp = await self._model_client.classify(
                ClassificationRequest(
                    title=user_message[:80], body=user_message
                )
            )
        except (
            ModelServerUnavailableError,
            ToolExecutionError,
            UpstreamError,
            CopilotError,
        ) as exc:
            logger.warning(
                "intent_classify_failed_falling_back",
                error=exc.public_message,
            )
            return None
        return resp.label

    # ------------------------------------------------------------------
    # Tool dispatch
    # ------------------------------------------------------------------

    async def _dispatch_tool(
        self, tools: dict[str, ToolFn], *, name: str, args: dict
    ) -> dict:
        """Route one LLM tool call to its closure. Catches every domain
        error so the LLM sees a structured `{"error": "..."}` payload
        rather than the request 500'ing. Per CLAUDE.md §3 (error
        handling) and the protocol in `prompts/system_prompt.txt`.
        """
        fn = tools.get(name)
        if fn is None:
            return {"error": f"unknown tool: {name}"}
        try:
            return await fn(args)
        except (
            ModelServerUnavailableError,
            ToolExecutionError,
            UpstreamError,
            CopilotError,
        ) as exc:
            return {"error": exc.public_message}

    # ------------------------------------------------------------------
    # Stateless tool implementations
    # ------------------------------------------------------------------
    #
    # These four don't need request-scoped state, so they live as
    # methods rather than nested closures. `write_memory` is the
    # exception — see `process_message` for why.

    async def _classify_issue_tool(self, args: dict) -> dict:
        text = args["text"]
        resp = await self._model_client.classify(
            ClassificationRequest(title=text[:80], body=text)
        )
        return {"label": resp.label.value, "confidence": resp.confidence}

    async def _extract_entities_tool(self, args: dict) -> dict:
        # `entity_types` is optional and may arrive as None, missing, or
        # as a list with empty/whitespace entries. Filter to non-empty
        # strings so the model_server doesn't get a junk list. An empty
        # final list ≡ "no preference" → request without entity_types,
        # letting /ner use its default mixed-bag prompt.
        raw_types = args.get("entity_types") or []
        entity_types = [
            t for t in raw_types if isinstance(t, str) and t.strip()
        ] or None
        resp = await self._model_client.ner(
            NERRequest(text=args["text"], entity_types=entity_types)
        )
        return {"entities": [e.model_dump() for e in resp.entities]}

    async def _summarize_tool(self, args: dict) -> dict:
        resp = await self._model_client.summarize(
            SummarizationRequest(issue_thread_text=args["text"])
        )
        return {"summary": resp.summary}

    def _make_rag_tool(self, conversation_id: str) -> ToolFn:
        """Build the `rag` tool closure for this request.

        Captures `conversation_id` so the retrieval snapshot can be
        keyed correctly. The actual RAGService is process-wide and
        injected via the constructor.
        """

        async def rag_tool(args: dict) -> dict:
            rag_query = args["query"]
            # The agent may pass entities as None or as a list. Filter
            # empty/blank entries so the sparse branch doesn't run with
            # garbage. Empty list ≡ no entities → RAG falls back to the
            # raw query for sparse search (graceful degradation).
            raw_entities = args.get("extracted_entities") or []
            entities = [
                e for e in raw_entities if isinstance(e, str) and e.strip()
            ]
            result = await self._rag.retrieve_context(
                query=rag_query,
                extracted_entities=entities or None,
            )
            # Fire-and-forget snapshot — never block the request on
            # object storage, and never let an outage in MinIO take
            # down chat.
            self._schedule_retrieval_snapshot(
                conversation_id=conversation_id,
                user_query=rag_query,
                result=result,
            )
            if not result.markdown:
                return {
                    "context": "",
                    "note": "No relevant context found in the corpus.",
                }
            return {"context": result.markdown}

        return rag_tool

    # ------------------------------------------------------------------
    # Retrieval snapshots → MinIO
    # ------------------------------------------------------------------

    def _schedule_retrieval_snapshot(
        self,
        *,
        conversation_id: str,
        user_query: str,
        result: RetrievalResult,
    ) -> None:
        """Background-task the snapshot upload. Never blocks the request.

        Skipped silently when MinIO isn't wired in (e.g. in unit tests
        with no app.state.minio set). MinIO's put_object is sync, so
        we offload to a thread via `asyncio.to_thread` and detach with
        `asyncio.create_task` — failures log but never raise back into
        the chat loop.
        """
        if self._minio is None:
            return
        try:
            asyncio.create_task(
                self._upload_retrieval_snapshot(conversation_id, user_query, result)
            )
        except RuntimeError:
            # No running loop (defensive — `_dispatch_tool` runs inside one).
            logger.warning("snapshot_no_loop_skipping")

    async def _upload_retrieval_snapshot(
        self,
        conversation_id: str,
        user_query: str,
        result: RetrievalResult,
    ) -> None:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        key = f"{conversation_id}_{timestamp}.json"
        payload = {
            "conversation_id": conversation_id,
            "timestamp": timestamp,
            "user_query": user_query,
            "issues": [h.model_dump() for h in result.issue_hits],
            "docs": [h.model_dump() for h in result.docs_hits],
        }
        try:
            assert self._minio is not None
            await asyncio.to_thread(
                self._minio.upload_json,
                bucket=SNAPSHOT_BUCKET,
                key=key,
                payload=payload,
            )
        except Exception:
            # Snapshot is a "nice to have" — never fail the user request.
            logger.exception(
                "retrieval_snapshot_failed",
                conversation_id=conversation_id,
                key=key,
            )
        else:
            logger.info(
                "retrieval_snapshot_uploaded",
                conversation_id=conversation_id,
                key=key,
                issues=len(result.issue_hits),
                docs=len(result.docs_hits),
            )

    # ------------------------------------------------------------------
    # History conversion
    # ------------------------------------------------------------------

    @staticmethod
    def _history_to_contents(history: list[dict]) -> list[types.Content]:
        """Map Redis-persisted history → Gemini Content sequence.

        We persist user + assistant text turns only. System / tool
        turns from prior rounds are not replayed.
        """
        out: list[types.Content] = []
        for entry in history:
            role = entry.get("role")
            content = entry.get("content", "")
            if role == "user":
                out.append(
                    types.Content(
                        role="user", parts=[types.Part.from_text(text=content)]
                    )
                )
            elif role == "assistant":
                out.append(
                    types.Content(
                        role="model", parts=[types.Part.from_text(text=content)]
                    )
                )
            # system / tool entries are intentionally skipped.
        return out

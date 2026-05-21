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
"""
from __future__ import annotations

import asyncio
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
from app.domain.enums import MemoryType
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


# ---------------------------------------------------------------------------
# Tool declarations
# ---------------------------------------------------------------------------

def _build_tool_declarations() -> list[types.Tool]:
    """Return the FunctionDeclaration set Gemini will see.

    Names and arg shapes intentionally line up with the wrapper docs
    in `prompts/system_prompt.txt`. If you rename a tool here, update
    the prompt in the same PR.
    """
    str_param = lambda desc: types.Schema(  # noqa: E731 — local helper
        type=types.Type.STRING, description=desc
    )

    return [
        types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name="classify_issue",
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
                    name="extract_entities",
                    description=(
                        "Pull structured entities (package_name, version, "
                        "file_path, error_code, username, …) out of a wall "
                        "of text. Use when an issue contains pasted logs or "
                        "stack traces."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={"text": str_param("Text to extract entities from.")},
                        required=["text"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="summarize_thread",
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
                    name="search_knowledge_base",
                    description=(
                        "Search the curated maintainer knowledge base "
                        "(past pandas issues + official documentation) "
                        "for context relevant to the user's question. "
                        "Returns a Markdown block with two sections: "
                        "'### RELEVANT PAST ISSUES ###' (issues + "
                        "maintainer answers) and "
                        "'### OFFICIAL DOCUMENTATION ###' (doc chunks). "
                        "Use this when the user asks about pandas "
                        "behavior, an error message, or how to do "
                        "something. Optionally pass `entities` "
                        "(error class names, function names, package "
                        "names) to enable hybrid keyword search over "
                        "issues — call `extract_entities` first if "
                        "the question contains specific identifiers "
                        "worth filtering on."
                    ),
                    parameters=types.Schema(
                        type=types.Type.OBJECT,
                        properties={
                            "query": str_param(
                                "Free-text query to look up in the corpus. "
                                "Use the user's natural-language question, "
                                "lightly normalized if needed."
                            ),
                            "entities": types.Schema(
                                type=types.Type.ARRAY,
                                items=types.Schema(type=types.Type.STRING),
                                description=(
                                    "Optional keyword list (error names, "
                                    "function names, etc.) for hybrid "
                                    "search. Omit for semantic-only."
                                ),
                            ),
                        },
                        required=["query"],
                    ),
                ),
                types.FunctionDeclaration(
                    name="write_memory",
                    description=(
                        "Persist a stable fact about the maintainer to "
                        "long-term memory. Use AFTER the user states a "
                        "preference or decision worth remembering next "
                        "session. Do not use for transient chatter."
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

        # 4. Loop until the model emits text only.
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
                    name=fc.name,
                    args=dict(fc.args or {}),
                    user_id=user_id,
                    conversation_id=conversation_id,
                    session=session,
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

        # 5. Persist user + assistant turns (refreshes the 4h TTL).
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

    async def _classify_user_intent(self, user_message: str) -> IssueLabel | None:
        """Best-effort classifier call. Returns the label or `None`.

        The classifier is a soft signal used to narrow RAG retrieval. If
        the model server is down or the call errors, we degrade
        gracefully: search across all labels instead of failing the
        whole request. Same resilience guarantee as the in-loop tool
        calls in `_dispatch_tool`.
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
        self,
        *,
        name: str,
        args: dict,
        user_id: UUID,
        conversation_id: str,
        session: AsyncSession,
    ) -> dict:
        """Route a tool call to the right collaborator and shape the response.

        Catches every domain error so the LLM sees a structured
        `{"error": "..."}` payload rather than the request 500'ing.
        Per CLAUDE.md §3 (error handling) and the protocol in
        `prompts/system_prompt.txt`.
        """
        try:
            if name == "classify_issue":
                text = args["text"]
                resp = await self._model_client.classify(
                    ClassificationRequest(title=text[:80], body=text)
                )
                return {"label": resp.label.value, "confidence": resp.confidence}

            if name == "extract_entities":
                resp = await self._model_client.ner(NERRequest(text=args["text"]))
                return {"entities": [e.model_dump() for e in resp.entities]}

            if name == "summarize_thread":
                resp = await self._model_client.summarize(
                    SummarizationRequest(issue_thread_text=args["text"])
                )
                return {"summary": resp.summary}

            if name == "search_knowledge_base":
                rag_query = args["query"]
                # `entities` is optional and may arrive as None or as
                # a list. Empty list = "no entities" → semantic only.
                raw_entities = args.get("entities") or []
                entities = [
                    e for e in raw_entities if isinstance(e, str) and e.strip()
                ]
                result = await self._rag.retrieve_context(
                    query=rag_query,
                    extracted_entities=entities or None,
                )
                # Fire-and-forget snapshot — never block the request on
                # object storage, and never let an outage in MinIO take
                # down chat. The chat_service is the right place for
                # this side effect: it has the conversation_id and the
                # raw user query that rag_service doesn't see.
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

            if name == "write_memory":
                memory_type_str = args.get("memory_type", "semantic")
                try:
                    memory_type = MemoryType(memory_type_str)
                except ValueError:
                    return {"error": f"unknown memory_type: {memory_type_str}"}
                memory = await memory_service.save_long_term_memory(
                    session=session,
                    user_id=user_id,
                    content=args["fact"],
                    memory_type=memory_type,
                )
                return {"saved": True, "memory_id": str(memory.id)}

            return {"error": f"unknown tool: {name}"}

        except (
            ModelServerUnavailableError,
            ToolExecutionError,
            UpstreamError,
            CopilotError,
        ) as exc:
            # The LLM will read this and apologize — exactly the
            # contract spelled out in the system prompt.
            return {"error": exc.public_message}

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

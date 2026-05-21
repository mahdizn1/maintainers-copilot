# LLM Agent

The chat surface — what happens between `POST /api/chat/` and the
answer the user reads.

If you're debugging a weird response (looping, apologizing, ignoring
RAG), start at **the loop** below. If you're adding a tool, jump to
**adding a new tool**.

---

## The 30-second version

```
POST /api/chat/  {conversation_id, message}
     │  Authorization: Bearer <JWT>
     ▼
ChatService.process_message
     ├─ pre-classify intent  (model_server /classify)
     ├─ retrieve user memories  (pgvector, label-filtered)
     ├─ load short-term history  (Redis, user-namespaced)
     │
     ▼  ── ReAct loop, max 6 iters ──
     │
     │  gemini-2.5-flash-lite  ── tool? ──┐
     │                                    │
     │                              ┌─────┴───────────┐
     │                              │ dispatch tool   │
     │                              │ (5 of them)     │
     │                              └─────┬───────────┘
     │                                    │
     │  ◄─── function_response ───────────┘
     │
     │  ...or text → final answer
     │
     ▼
persist user + assistant turns to Redis  (4h TTL refreshed)
     │
     ▼
{response: "..."}
```

---

## The loop — `ChatService.process_message`

[app/services/chat_service.py](../app/services/chat_service.py).

```python
async def process_message(
    self,
    *,
    user_id: UUID,
    conversation_id: str,
    user_message: str,
    session: AsyncSession,
) -> str:
```

Five phases:

### 1. Intent pre-classification

```python
issue_label = await self._classify_user_intent(user_message)
```

Calls the model_server's `/classify` endpoint (the trained Random
Forest + TF-IDF in `model_server/models/`). Returns one of
`bug | feature | docs | question`, or `None` if the classifier is down.

The label is bound onto the structlog logger as `intent=<label>` for
the rest of the request, so every downstream log line carries it.

**Graceful degradation**: classifier failure is non-fatal — falls back
to `None`, the long-term memory retrieval below skips its label filter.

### 2. Long-term (user) memory retrieval

```python
retrieved = await memory_service.retrieve_relevant_memories(
    session, user_id, user_message, issue_label=issue_label,
)
```

pgvector cosine search over `memories` (per-user, intent-filtered when
a label was inferred). Returns a pre-formatted "Relevant Past Facts:"
block or `""`. If non-empty, it's appended to the base system prompt
for this request only.

This is **per-user** memory (what the maintainer prefers / decided).
It's a different concern from the global RAG corpus — see
[RAG.md](./RAG.md) for that.

### 3. Build the conversation `Content` list

```python
history_dicts = await self._short_term.get_history(user_id, conversation_id)
contents = self._history_to_contents(history_dicts)
contents.append(Content(role="user", parts=[Part.from_text(user_message)]))
```

Short-term history lives in Redis at `chat:{user_id}:{conversation_id}`
with a 4-hour TTL **refreshed on every write**. The key is
**namespaced by user_id** so two users with the same `conversation_id`
never collide ([app/services/short_term_memory.py](../app/services/short_term_memory.py)).

Role mapping into Gemini:
* `user` → `user`
* `assistant` → `model`
* `system` / `tool` → dropped (system instructions ride
  `GenerateContentConfig.system_instruction`; we don't replay prior
  tool turns from Redis)

### 4. ReAct loop

```python
for iteration in range(MAX_TOOL_ITERATIONS):   # = 6
    response = await self._llm.generate_with_contents(
        system_prompt=system_prompt,
        contents=contents,
        tools=self._tools,
    )

    function_calls = response.function_calls or []
    if not function_calls:
        final_text = (response.text or "").strip()
        break

    # Append the model's function-call turn
    contents.append(response.candidates[0].content)

    # Dispatch each call, collect function_response parts
    parts = []
    for fc in function_calls:
        result = await self._dispatch_tool(
            name=fc.name, args=dict(fc.args or {}),
            user_id=user_id, conversation_id=conversation_id,
            session=session,
        )
        parts.append(Part.from_function_response(name=fc.name, response=result))

    contents.append(Content(role="user", parts=parts))
```

**Manual** function calling, not the SDK's automatic mode. Reason: we
need to intercept every dispatch to wrap it in try/except and
translate `ModelServerUnavailableError` / `ToolExecutionError` /
`UpstreamError` / `CopilotError` into a structured
`{"error": "<public_message>"}` payload the LLM can apologize for.
With automatic FC we'd lose that seam.

The model is `gemini-2.5-flash-lite` (hardcoded; changes require an
ADR — see [DECISIONS.md](./DECISIONS.md)).

### 5. Persist

```python
await self._short_term.append_messages(
    user_id, conversation_id,
    [{"role": "user", "content": user_message},
     {"role": "assistant", "content": final_text}],
)
```

The TTL is set on every write (no implicit forever-keys).

---

## The tools

Five `types.FunctionDeclaration` entries built in
`_build_tool_declarations`. Each is documented in
[prompts/system_prompt.txt](../prompts/system_prompt.txt) — if you
rename one here, update the prompt in the same PR.

### `classify_issue(text: str)`
Calls the model_server's trained classifier. Returns
`{label, confidence}`. Useful when the LLM wants a quick triage label
mid-conversation — the pre-classification in phase 1 isn't visible to
it.

### `extract_entities(text: str)`
Calls the model_server's NER endpoint (Gemini 2.5 Flash Lite with
structured-output JSON schema). Returns
`{entities: [{entity_type, value}, ...]}`. The agent typically calls
this **before** `search_knowledge_base` when it wants to enable hybrid
keyword search.

### `summarize_thread(text: str)`
Calls the model_server's summarizer (Gemini 2.0 Flash). Returns
`{summary}`. For long pasted issue threads.

### `search_knowledge_base(query: str, entities?: list[str])`
Calls `RAGService.retrieve_context`. Returns
`{context: <markdown>}` with two sections (issues + docs) or
`{context: "", note: "No relevant context found..."}` for an explicit
"lookup ran but found nothing" signal. Full details:
[RAG.md](./RAG.md).

**Side effect**: every successful call fire-and-forgets a snapshot of
the raw chunks to MinIO under `snapshots/{conversation_id}_{ts}.json`.

### `write_memory(fact: str, memory_type?: "episodic"|"semantic"|"procedural")`
Calls `memory_service.save_long_term_memory`. The user_id is the
**authenticated** principal — the LLM can't spoof which user a memory
is being written for. Default type is `semantic`. Memory + audit rows
are written atomically inside the request-scoped transaction
(see [CLAUDE.md §2](../CLAUDE.md)).

---

## Tool failure protocol

The contract is spelled out in three places — kept in sync:

| Layer                     | Behavior                                                                 |
| ------------------------- | ------------------------------------------------------------------------ |
| `ModelServerClient`       | Translates `httpx.RequestError → ModelServerUnavailableError` and `httpx.HTTPStatusError → ToolExecutionError` at the boundary. |
| `ChatService._dispatch_tool` | Catches every `CopilotError` subclass and returns `{"error": exc.public_message}` to the LLM. Never re-raises. |
| `prompts/system_prompt.txt` | Tells the LLM: apologize briefly, don't retry, don't expose raw error text. |

End-to-end: the request never 5xx's on a tool blip; the user gets a
polite "I had trouble doing X, please try again." HTTP 200.

---

## Iteration cap

`MAX_TOOL_ITERATIONS = 6`. If the model keeps emitting tool calls
after six rounds, the loop returns `LOOP_EXHAUSTED_FALLBACK`:

> "I'm having trouble assembling an answer right now. Could you
> rephrase that, or try again in a moment?"

That fallback is persisted to Redis like any normal assistant turn so
the conversation stays coherent.

---

## Authentication

`POST /api/chat/` requires `Authorization: Bearer <jwt>`.

* `/auth/register` → 201 (user + audit row in one transaction).
* `/auth/login` → 200 with `{access_token, token_type, expires_in}`.
  Token is HS256, 30-min TTL, `sub=<user_uuid>`.
* `Depends(get_current_user)` decodes the bearer, loads the user from
  Postgres, returns `UserRead`. The chat router uses `current_user.id`
  as the authenticated principal everywhere downstream.

JWT signing secret is read from Vault at
`secret/maintainers-copilot/jwt` with an env-var fallback for dev. The
app refuses to start if neither produces a key. Details:
[SECURITY.md](./SECURITY.md), [app/main.py](../app/main.py).

---

## Observability

Every meaningful step emits a structlog event:

| Event                       | Where                                                  |
| --------------------------- | ------------------------------------------------------ |
| `user_intent_classified`    | Phase 1, with `intent=<label>` bound to the logger      |
| `tool_dispatched`           | Each tool dispatch, with `tool` + `iteration`          |
| `model_server_unreachable`  | When the http client can't reach the model_server      |
| `react_loop_exhausted`      | Iteration cap hit                                      |
| `retrieval_snapshot_uploaded` | Successful MinIO upload after `search_knowledge_base` |
| `issues_hybrid_done`        | RAG Branch A (see [RAG.md](./RAG.md))                  |
| `docs_multiquery_done`      | RAG Branch B                                           |

JSON output in staging/prod (via `RedactingProcessorFormatter`),
console renderer in dev. The redaction layer scrubs `sk-…`, `ghp_…`,
JWTs, and `Authorization: Bearer …` headers from log lines AND OTel
span attributes before either leaves the process. See
[SECURITY.md](./SECURITY.md) and `app/infra/redaction.py`.

---

## Adding a new tool

Three changes, one PR:

1. **Declare** the schema in `_build_tool_declarations`. Use
   `types.FunctionDeclaration` with a clear description (what the tool
   does AND when to call it — the LLM reads this) and an explicit
   `types.Schema` for parameters.

2. **Dispatch** in `_dispatch_tool` — a new `if name == "..."` branch.
   Return a `dict` (Gemini's `Part.from_function_response` wants a
   dict, not a string). Wrap any infra/service call so domain errors
   become `{"error": ...}` payloads.

3. **Document** in [prompts/system_prompt.txt](../prompts/system_prompt.txt)
   with the same name and parameter shape. The LLM uses the prompt
   text as its primary signal for when to call you.

Tests live in `tests/test_chat_service.py`. Mock the new collaborator,
write at least:
* Happy-path arg passthrough (your fixture call args match the LLM's
  `function_call.args`).
* Failure case (collaborator raises → LLM sees `{"error": ...}`).

---

## Where to look

| Concern                  | File                                                                            |
| ------------------------ | ------------------------------------------------------------------------------- |
| Loop + tool dispatch     | [app/services/chat_service.py](../app/services/chat_service.py)                 |
| LLM adapter              | [app/infra/llm_provider.py](../app/infra/llm_provider.py)                       |
| Model server client      | [app/infra/model_client.py](../app/infra/model_client.py)                       |
| Short-term memory        | [app/services/short_term_memory.py](../app/services/short_term_memory.py)       |
| Long-term memory         | [app/services/memory_service.py](../app/services/memory_service.py)             |
| RAG service              | [app/services/rag_service.py](../app/services/rag_service.py) — and [RAG.md](./RAG.md) |
| Auth dependency          | [app/api/deps.py](../app/api/deps.py)                                           |
| HTTP route               | [app/api/routers/chat.py](../app/api/routers/chat.py)                           |
| System prompt            | [prompts/system_prompt.txt](../prompts/system_prompt.txt)                       |
| Redaction (logs + traces) | [app/infra/redaction.py](../app/infra/redaction.py), [app/infra/tracing.py](../app/infra/tracing.py) |

## Tradeoffs worth knowing

* **Manual function calling.** We pass `Tool(function_declarations=[...])`
  and dispatch by name instead of letting the SDK auto-execute. That's
  what gives us the resilience layer.
* **Per-user Redis keys.** `chat:{user_id}:{conv_id}` rather than
  `chat:{conv_id}` so colliding conversation IDs across users never
  leak history. Costs nothing; closes a real footgun.
* **Pre-classify + memory retrieve happen on every request**, even ones
  that don't need them. Two extra round-trips per call. We accept the
  latency for now; both endpoints are fast and the value is real.
* **The agent's first move is often `search_knowledge_base`.** That's
  by design — the corpus is curated maintainer answers, far better
  signal than the LLM's parametric knowledge of pandas as of 2026.

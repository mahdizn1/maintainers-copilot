# RAG

The retrieval-augmented generation stack: how the maintainer's corpus is
laid out, how it's queried, how the agent calls it, and how we measure
whether it works.

If you're here to debug a bad answer, jump to **Where to look** at the
bottom. If you're here to extend the pipeline, read top to bottom.

---

## What we built

Two corpora, dual-branch retrieval, RAGAS gating in CI.

```
                    user question
                          │
                          ▼
           ┌──── search_knowledge_base ────┐
           │   (LLM-callable tool)         │
           ▼                               ▼
   Branch A: IssueCorpus            Branch B: DocsCorpus
   hybrid (dense + sparse + RRF)    multi-query (rewrite + dedup)
           │                               │
           └─────────────┬─────────────────┘
                         ▼
              Markdown block returned
              to the LLM as tool output
                         │
                         ▼
              answer with citations
              + snapshot to MinIO
```

---

## Schema

Two tables, one migration (`alembic/versions/09ed14877fc6_*.py`).

### `issue_corpus` — curated GitHub issues + maintainer answers

| Column        | Type             | Notes                                                          |
| ------------- | ---------------- | -------------------------------------------------------------- |
| `id`          | `UUID` PK        |                                                                |
| `issue_url`   | `String` UNIQUE  | The natural key — re-ingest is idempotent.                     |
| `label`       | `IssueLabel` enum | `bug | feature | docs | question` (from the trained classifier). |
| `content`     | `Text`           | Semantically formatted (see ingestion below).                  |
| `embedding`   | `Vector(768)`    | pgvector. Cosine distance via `<=>`.                           |
| `text_search` | `TSVECTOR`       | **`Computed("to_tsvector('english', content)", persisted=True)`**. Postgres keeps it in sync. |

Index: `ix_issue_corpus_text_search` (GIN on `text_search`).

### `docs_corpus` — chunked pandas documentation

| Column       | Type           | Notes                                |
| ------------ | -------------- | ------------------------------------ |
| `id`         | `UUID` PK      |                                      |
| `source_url` | `String` (idx) | The .rst URL on github.com/pandas-dev. |
| `chunk_id`   | `Integer`      | 0-based offset within `source_url`.  |
| `content`    | `Text`         | ~1500-char chunk, paragraph-aligned. |
| `embedding`  | `Vector(768)`  | pgvector cosine.                     |

Dense-only — docs are short and well-structured; keyword search doesn't
move the needle here.

The ORM is in [app/db/models.py](../app/db/models.py).

---

## Ingestion

[scripts/ingest_corpora.py](../scripts/ingest_corpora.py). Standalone
async script, run via:

```bash
docker compose exec api python scripts/ingest_corpora.py [--reset] [--sleep-seconds 60]
```

### What it does

1. **Reads** `data_ml/data/raw/rag_corpus.json` (1000 issues) and
   `data_ml/data/raw/pandas_docs_corpus.json` (29 docs).
2. **Formats** issues semantically — not raw concatenation:

   ```
   Issue: <title>

   Problem Description:
   <body>

   Maintainer Solution:
   <comment 1>

   ---

   <comment 2>
   ```
   The headers force the embedder to see the Q&A structure rather than
   melting body and answers together. The `maintainer_comments` field
   arrives as a Python-repr string; we parse it with `ast.literal_eval`
   and tolerate garbage (degrades to `[]`).

3. **Cleans** docs of Sphinx artifacts before embedding:
   `{{ header }}`, rule lines (`*****`, `=====`, `-----`),
   `:suppress:` blocks, `.. directive::` lines.

4. **Chunks** docs at ~1500 chars on paragraph boundaries
   (`chunk_doc(content, target_chars=1500)`).

5. **Embeds** 50 contents per HTTP call to `gemini-embedding-001`,
   truncated to 768 dims via `EmbedContentConfig(output_dimensionality=768)`
   (the model is natively Matryoshka — `text-embedding-004` was retired
   in early 2026).

6. **Writes** per batch with explicit commits so a crash leaves
   partial progress intact. Issues use `ON CONFLICT (issue_url) DO
   UPDATE` for resume; docs `DELETE` chunks for the source URLs in the
   run before re-inserting.

### Tunables

```python
EMBEDDING_MODEL = "gemini-embedding-001"
EMBEDDING_DIM   = 768
BATCH_SIZE      = 50          # text-embedding API takes a list
ISSUES_PATH     = data_ml/data/raw/rag_corpus.json
DOCS_PATH       = data_ml/data/raw/pandas_docs_corpus.json
```

### Free-tier note

`--sleep-seconds 60` was needed once during the first full run to stay
under Gemini's 30K-TPM cap on free tier. Use it on fresh API keys; the
script's idempotency means a partial run can be resumed cheaply.

---

## Retrieval — `RAGService` + `corpus_repo`

The retrieval stack is split per CLAUDE.md §2:

* [app/repositories/corpus_repo.py](../app/repositories/corpus_repo.py)
  owns every SQL statement. Three primitives:
  `search_issues_dense`, `search_issues_sparse`, `search_docs_dense`.
  Each returns domain models (`IssueCorpusRead` / `DocsCorpusRead`),
  never ORM rows.
* [app/services/rag_service.py](../app/services/rag_service.py)
  orchestrates: calls the LLM for query rewrites, the embedder for
  vectors, opens the concurrent sessions, awaits the repo via
  `asyncio.gather`, and runs RRF in pure Python.

One process-singleton service. The orchestrator runs both branches in
parallel via `asyncio.gather`.

### Branch A — `IssueCorpus` hybrid

Two stages:

1. **Dense**: top-10 by cosine distance over `embedding`.
   ```python
   select(IssueCorpus).order_by(
       IssueCorpus.embedding.cosine_distance(query_vec)
   ).limit(10)
   ```
2. **Sparse**: top-10 by FTS rank, **only when `extracted_entities` is
   passed**.
   ```python
   tsq = func.plainto_tsquery("english", " ".join(entities))
   select(IssueCorpus).where(
       IssueCorpus.text_search.op("@@")(tsq)
   ).order_by(func.ts_rank(IssueCorpus.text_search, tsq).desc()).limit(10)
   ```

The agent decides whether to extract entities first. Without them,
sparse is skipped and dense passes through unchanged. With them, the
two lists go through:

### Reciprocal Rank Fusion (RRF)

```
score(d) = Σ over each list it appears in of 1 / (60 + rank)
```

`k=60` is the canonical Cormack et al. constant. Documents missing
from one list contribute 0 from that list. Top-5 fused hits surface
to the caller.

Implementation: `RAGService._rrf_fuse`.

### Branch B — `DocsCorpus` multi-query

Four queries → 12 candidates → 5 unique chunks:

1. **Rewrite** the user's question into 3 formal documentation queries
   via `CopilotLLM.rewrite_to_documentation_queries` (uses
   `gemini-2.5-flash-lite` with `response_schema=_QueryRewriteResult`
   for structured JSON output — `gemini-1.5-flash` was retired in
   early 2026).
2. **Embed** all 4 strings (original + 3 rewrites) in a single API call.
3. **Search** dense top-3 per embedding, concurrent — **each on its own
   session**. asyncpg connections can't multiplex queries, so sharing
   one session across `asyncio.gather` legs would serialize at best
   and raise at worst. The service takes `async_sessionmaker` in
   `__init__` precisely so it can fan out cleanly.
4. **Dedupe** by primary key, preserving the order each chunk first
   appeared (a chunk that ranks first under multiple rewrites stays
   near the top).

### Return shape

```python
class RetrievalResult(BaseModel):
    markdown: str               # what the LLM sees
    issue_hits: list[IssueHit]  # for snapshots + evals
    docs_hits: list[DocsHit]
```

`markdown` carries the two-section block:

```
### RELEVANT PAST ISSUES ###
- <url> (<label>)
  <600-char preview>
...

### OFFICIAL DOCUMENTATION ###
- <source_url>#chunk-<chunk_id>
  <600-char preview>
...
```

Empty branches skip their header (no orphans).

### Graceful degradation

`retrieve_context` wraps the whole gather in `try/except`. A total RAG
outage returns `RetrievalResult(markdown="", issue_hits=[], docs_hits=[])`
— chat answers from the LLM's parametric knowledge rather than 5xx'ing.

---

## Agent integration

The LLM doesn't call `RAGService` directly. It calls a tool, and the
chat service handles the rest.

### Tool declaration

```
search_knowledge_base(query: str, entities?: list[str]) -> {context: str}
```

Defined in [app/services/chat_service.py](../app/services/chat_service.py)
as a `types.FunctionDeclaration` and dispatched in `_dispatch_tool`.

System prompt teaches the agent when to call it
([prompts/system_prompt.txt](../prompts/system_prompt.txt)):

> Use this whenever the user asks about pandas behavior, a specific
> error, or how to do something. Optionally pass `entities` to enable
> hybrid keyword search — call `extract_entities` first if the
> question contains identifiers worth filtering on.

### Side effect: MinIO snapshot

After every successful `search_knowledge_base` call, the chat service
**fire-and-forgets** a JSON snapshot to MinIO:

```
snapshots/{conversation_id}_{ISO-timestamp}.json
```

Payload:

```json
{
  "conversation_id": "...",
  "timestamp": "...",
  "user_query": "...",
  "issues": [{"url", "label", "content", "rank"}, ...],
  "docs":   [{"source_url", "chunk_id", "content", "rank"}, ...]
}
```

Implemented in `ChatService._upload_retrieval_snapshot`, scheduled via
`asyncio.create_task(asyncio.to_thread(...))` so the request never
blocks on object storage. A MinIO outage logs and moves on.

---

## Evaluation

[tests/evaluate_rag.py](../tests/evaluate_rag.py). CI-only script
(not a pytest file, despite the path).

### Metrics

| Metric              | Source                  | What it measures                                  |
| ------------------- | ----------------------- | ------------------------------------------------- |
| `hit_at_5`          | Custom                  | Is the expected URL in the top-5 retrieved URLs?  |
| `mrr_at_10`         | Custom                  | Mean reciprocal rank in top-10.                   |
| `faithfulness`      | RAGAS                   | Does the answer stay grounded in retrieved context? |
| `answer_relevancy`  | RAGAS                   | Does the answer actually address the question?   |

Retrieval metrics use `RAGService.retrieve_dense_issue_urls(query, limit=10)`
— pure dense, no RRF, no sparse. RRF rank orders aren't comparable
across runs the way pure cosine is.

Generation metrics use the full hybrid `retrieve_context`, fed into a
single-shot "answer this question using these contexts" call via
`CopilotLLM.generate_chat_response`. The agent loop is intentionally
bypassed — we're measuring retrieval × answer quality, not
multi-turn tool dynamics.

### Thresholds — [eval_thresholds.yaml](../eval_thresholds.yaml)

```yaml
rag:
  hit_at_5: 0.80
  mrr_at_10: 0.60
  faithfulness: 0.75
  answer_relevancy: 0.75
```

Any metric below its threshold → `sys.exit(1)` and CI fails.

### RAGAS × Gemini

RAGAS is wired to Gemini (not OpenAI):

```python
judge_llm = LangchainLLMWrapper(
    ChatGoogleGenerativeAI(model="gemini-2.5-flash-lite", ...)
)
judge_emb = LangchainEmbeddingsWrapper(
    GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001", ...)
)
evaluate(dataset, metrics=[faithfulness, answer_relevancy],
         llm=judge_llm, embeddings=judge_emb)
```

The `[eval]` extras (`pip install -e ".[eval]"`) pull in `ragas`,
`datasets`, `langchain-google-genai`, `pyyaml`.

### Golden set

[scripts/generate_temp_golden.py](../scripts/generate_temp_golden.py)
samples 5 issues with `{question, ground_truth, expected_url}`. Fixed
RNG seed so eval diffs are comparable between commits. Written to
[data_ml/data/golden_sets/rag_golden_set.json](../data_ml/data/golden_sets/rag_golden_set.json).

### Report + upload

Each run writes `eval_report.json` locally and uploads a copy to
`minio://evals/rag_report_{timestamp}.json`. Upload failure is soft —
it never masks a metric pass.

### CI flow

[.github/workflows/eval_ci.yml](../.github/workflows/eval_ci.yml):

1. `unit-tests` job runs `pytest -q` first.
2. `rag-evaluation` job (needs: unit-tests) spins up `pgvector/pgvector:pg16`
   + `minio/minio` as GHA services, applies migrations, ingests a small
   smoke corpus (`--limit 10`), regenerates the golden set, runs
   `tests/evaluate_rag.py`. `GEMINI_API_KEY` is a repo secret.

---

## Where to look

| Concern                       | File                                                                            |
| ----------------------------- | ------------------------------------------------------------------------------- |
| Schema + ORM                  | [app/db/models.py](../app/db/models.py)                                         |
| Schema migration              | [alembic/versions/09ed14877fc6_*.py](../alembic/versions/09ed14877fc6_add_rag_corpus_tables.py) |
| Ingestion                     | [scripts/ingest_corpora.py](../scripts/ingest_corpora.py)                       |
| Retrieval orchestration       | [app/services/rag_service.py](../app/services/rag_service.py)                   |
| Retrieval SQL                 | [app/repositories/corpus_repo.py](../app/repositories/corpus_repo.py)           |
| Corpus domain models          | [app/domain/corpus.py](../app/domain/corpus.py)                                 |
| Embedder adapter              | [app/infra/embeddings.py](../app/infra/embeddings.py)                           |
| Query rewriter (Branch B)     | `CopilotLLM.rewrite_to_documentation_queries` in [app/infra/llm_provider.py](../app/infra/llm_provider.py) |
| Tool definition + dispatch    | [app/services/chat_service.py](../app/services/chat_service.py) (search the tool name) |
| Snapshot upload               | `ChatService._upload_retrieval_snapshot` in the same file                       |
| MinIO `upload_json`           | [app/infra/minio_client.py](../app/infra/minio_client.py)                       |
| Eval script                   | [tests/evaluate_rag.py](../tests/evaluate_rag.py)                               |
| Thresholds                    | [eval_thresholds.yaml](../eval_thresholds.yaml)                                 |
| Golden-set generator          | [scripts/generate_temp_golden.py](../scripts/generate_temp_golden.py)           |
| CI                            | [.github/workflows/eval_ci.yml](../.github/workflows/eval_ci.yml)               |

## Tradeoffs worth knowing

* **Dense-only docs.** We don't TSVECTOR the docs corpus. Pandas docs
  are well-structured paragraphs where semantic similarity dominates;
  adding sparse would cost a column + GIN index without clear lift.
* **Strict `Memory.label` filter on user-memory retrieval.** Memory
  rows without a label are excluded when a filter is applied. That's
  intentional — the classifier writes labels on new memories; legacy
  null-label rows pre-date the classifier and won't re-surface until
  backfilled.
* **`asyncio.gather` over two branches** uses two short-lived sessions
  rather than one shared one. Pays one extra connection per request
  for predictable concurrency.
* **Free-tier embedding**: a single full ingest is ~21 batches × 30K
  TPM, which trips the throttle once. We accept that and resume.

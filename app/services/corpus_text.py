"""Pure-function text preprocessing for the RAG corpora.

These helpers MUST be called by both index-time code (the ingestion
script) and query-time code (the eval harness, the golden-set
generator). If query strings carry `\\r\\n` artifacts that index
content was stripped of, embedding-vector comparisons drift — same
content, different vectors.

No I/O, no SQL, no LLM calls in this module. The functions live under
`app/services/` because that's where corpus orchestration lives;
they're written as plain functions (no class) because there's no
state to keep.
"""
from __future__ import annotations

import ast
import re

# ---------------------------------------------------------------------------
# Whitespace normalization — applied to every piece of corpus text
# ---------------------------------------------------------------------------

_TRIPLE_NEWLINE_RE = re.compile(r"\n{3,}")
_TRAILING_WS_RE = re.compile(r"[ \t]+\n")


def clean_whitespace(text: str) -> str:
    """Normalize line endings and collapse runs of blank lines.

    Keeps paragraph structure (single blank line = paragraph break) but
    kills the `\\r\\n\\r\\n\\r\\n` runs that GitHub's API hands back
    on issue bodies and comments.

    Order of operations matters: trim per-line trailing whitespace
    BEFORE collapsing 3+ newline runs. If we don't, input like
    `foo\\n   \\n   \\n   \\nbar` (blank lines that hold spaces)
    survives the triple-newline pass intact (the spaces broke up the
    run), and only the trailing-whitespace pass produces the bare
    `\\n\\n\\n\\n` — which is then never re-collapsed.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = _TRAILING_WS_RE.sub("\n", text)
    text = _TRIPLE_NEWLINE_RE.sub("\n\n", text)
    return text.strip()


# ---------------------------------------------------------------------------
# Sphinx artifact stripping — only applied to the docs corpus
# ---------------------------------------------------------------------------

_DOCS_HEADER_RE = re.compile(r"\{\{\s*header\s*\}\}", re.IGNORECASE)
_RULE_LINE_RE = re.compile(r"^[*=\-~^#]{4,}\s*$", re.MULTILINE)
_SUPPRESS_RE = re.compile(r":suppress:.*$", re.MULTILINE)
_DIRECTIVE_RE = re.compile(r"^\.\.\s+[\w:-]+::.*$", re.MULTILINE)


def clean_docs(content: str) -> str:
    """Strip Sphinx artifacts that would otherwise add noise to the vector."""
    content = _DOCS_HEADER_RE.sub("", content)
    content = _RULE_LINE_RE.sub("", content)
    content = _SUPPRESS_RE.sub("", content)
    content = _DIRECTIVE_RE.sub("", content)
    return clean_whitespace(content)


# ---------------------------------------------------------------------------
# `maintainer_comments` parsing — repr-string → list[dict]
# ---------------------------------------------------------------------------

def parse_comments(raw: object) -> list[dict]:
    """`maintainer_comments` arrives as a Python-repr string in the corpus.

    Tolerates garbage: anything that doesn't parse, or that parses but
    isn't a list of dicts, degrades to `[]` — the caller never has to
    handle parse errors.
    """
    if isinstance(raw, list):
        return [c for c in raw if isinstance(c, dict)]
    if not isinstance(raw, str) or not raw.strip():
        return []
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError):
        return []
    if not isinstance(parsed, list):
        return []
    return [c for c in parsed if isinstance(c, dict)]


def join_comment_bodies(comments: list[dict]) -> str:
    """Concatenate comment bodies with a horizontal rule between them."""
    return "\n\n---\n\n".join(
        clean_whitespace(c.get("body") or "")
        for c in comments
        if c.get("body")
    ).strip()


# ---------------------------------------------------------------------------
# Semantic formatting for the issue corpus — INDEX-TIME ONLY
# ---------------------------------------------------------------------------

def format_issue(record: dict) -> str:
    """Build the semantic blob written to `IssueCorpus.content`.

    Headers force the embedder to see the Q/A structure rather than
    melting title, body, and answers together. This is what we EMBED
    and store; query-time text should NOT use this format (the goal
    of retrieval is to match a natural query against this richer
    indexed form).
    """
    title = (record.get("title") or "").strip()
    body = clean_whitespace(record.get("body") or "")
    comments = parse_comments(record.get("maintainer_comments"))
    comment_bodies = join_comment_bodies(comments) or "(no maintainer responses)"

    return (
        f"Issue: {title}\n\n"
        f"Problem Description:\n{body}\n\n"
        f"Maintainer Solution:\n{comment_bodies}"
    ).strip()


# ---------------------------------------------------------------------------
# Doc chunking — INDEX-TIME ONLY
# ---------------------------------------------------------------------------

def chunk_doc(content: str, target_chars: int = 1500) -> list[str]:
    """Greedy paragraph chunking up to ~target_chars per chunk.

    text-embedding-001 caps at ~2048 tokens (~8KB); 1500 chars leaves
    plenty of headroom and gives the retriever finer-grained matches.
    """
    if len(content) <= target_chars:
        return [content]

    chunks: list[str] = []
    current = ""
    for paragraph in content.split("\n\n"):
        if not current:
            current = paragraph
        elif len(current) + len(paragraph) + 2 <= target_chars:
            current = f"{current}\n\n{paragraph}"
        else:
            chunks.append(current.strip())
            current = paragraph
    if current.strip():
        chunks.append(current.strip())
    return chunks

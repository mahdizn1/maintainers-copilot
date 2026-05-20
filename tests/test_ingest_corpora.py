"""Unit tests for the pure helpers in `scripts/ingest_corpora.py`.

The ingestion script lives outside `app/`, so pytest can't auto-discover
it. We import it explicitly via the project root that the script's own
shebang/bootstrap already puts on sys.path.

Only the deterministic helpers are tested here — embedding calls and DB
writes are exercised end-to-end against the live stack.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# `scripts/` isn't a Python package — import by file path.
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location(
    "ingest_corpora", _REPO_ROOT / "scripts" / "ingest_corpora.py"
)
ingest = _ilu.module_from_spec(_spec)  # type: ignore[arg-type]
assert _spec is not None and _spec.loader is not None
_spec.loader.exec_module(ingest)


# ---------------------------------------------------------------------------
# Whitespace cleanup
# ---------------------------------------------------------------------------

def test_clean_whitespace_normalizes_crlf() -> None:
    assert ingest._clean_whitespace("a\r\nb\r\nc") == "a\nb\nc"


def test_clean_whitespace_collapses_triple_blank_runs() -> None:
    out = ingest._clean_whitespace("p1\n\n\n\n\np2")
    # Triple+ newlines → double, preserving paragraph break.
    assert out == "p1\n\np2"


def test_clean_whitespace_trims_trailing_space_per_line() -> None:
    out = ingest._clean_whitespace("line1   \nline2\t \n")
    assert out == "line1\nline2"


# ---------------------------------------------------------------------------
# Sphinx artifact stripping
# ---------------------------------------------------------------------------

def test_clean_docs_strips_header_macro() -> None:
    assert "{{ header }}" not in ingest._clean_docs("{{ header }}\nbody")
    assert "{{header}}" not in ingest._clean_docs("{{header}}\nbody")


def test_clean_docs_strips_rule_lines() -> None:
    raw = "*****\nTitle\n*****\n\nbody"
    out = ingest._clean_docs(raw)
    assert "*****" not in out
    assert "Title" in out
    assert "body" in out


def test_clean_docs_strips_equals_rules_and_dash_rules() -> None:
    raw = "=====\nh1\n=====\n\n-----\nh2\n-----\n\nbody"
    out = ingest._clean_docs(raw)
    assert "===" not in out
    assert "---" not in out
    assert "h1" in out and "h2" in out and "body" in out


def test_clean_docs_strips_suppress_directive() -> None:
    raw = "intro\n   :suppress:\n   ignored\n\nbody"
    out = ingest._clean_docs(raw)
    assert ":suppress:" not in out


def test_clean_docs_strips_rst_directives() -> None:
    raw = ".. ipython:: python\n   code\n\nprose"
    out = ingest._clean_docs(raw)
    assert ".. ipython" not in out
    assert "prose" in out


# ---------------------------------------------------------------------------
# Issue formatting — semantic Q/A blocks
# ---------------------------------------------------------------------------

def test_format_issue_has_semantic_headers() -> None:
    record = {
        "title": "BUG: read_csv crashes",
        "body": "Repro:\n\n    pd.read_csv(missing.csv)",
        "maintainer_comments": str(
            [
                {"author": "jreback", "body": "Use the engine='python' arg."},
                {"author": "phofl", "body": "Closing as duplicate."},
            ]
        ),
    }
    out = ingest.format_issue(record)
    assert out.startswith("Issue: BUG: read_csv crashes")
    assert "Problem Description:" in out
    assert "Maintainer Solution:" in out
    assert "engine='python'" in out
    assert "Closing as duplicate." in out


def test_format_issue_handles_missing_comments() -> None:
    record = {"title": "T", "body": "B", "maintainer_comments": ""}
    out = ingest.format_issue(record)
    assert "Maintainer Solution:" in out
    assert "(no maintainer responses)" in out


def test_format_issue_handles_already_parsed_list() -> None:
    record = {
        "title": "T",
        "body": "B",
        "maintainer_comments": [{"author": "x", "body": "answer"}],
    }
    out = ingest.format_issue(record)
    assert "answer" in out


def test_format_issue_handles_malformed_comment_string() -> None:
    """A non-Python-repr garbage string must not crash the ingestor."""
    record = {
        "title": "T",
        "body": "B",
        "maintainer_comments": "this is not python repr [{",
    }
    out = ingest.format_issue(record)
    assert "(no maintainer responses)" in out


# ---------------------------------------------------------------------------
# Doc chunking
# ---------------------------------------------------------------------------

def test_chunk_doc_returns_single_chunk_when_short() -> None:
    out = ingest.chunk_doc("short content", target_chars=1500)
    assert out == ["short content"]


def test_chunk_doc_splits_on_paragraph_boundaries() -> None:
    para = "X" * 500
    raw = "\n\n".join([para, para, para, para])  # 4 * 500 = 2000 chars
    chunks = ingest.chunk_doc(raw, target_chars=1100)
    # Three paragraphs fit if we're greedy, but each chunk is bounded.
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= 1100 + 1  # +1 for the trailing newline trim slack
    assert all(c.strip() == c for c in chunks)


def test_chunk_doc_preserves_full_content() -> None:
    raw = "\n\n".join(f"para-{i}" for i in range(10))
    chunks = ingest.chunk_doc(raw, target_chars=20)
    # Concatenating back should recover every paragraph.
    flat = " ".join(chunks)
    for i in range(10):
        assert f"para-{i}" in flat


# ---------------------------------------------------------------------------
# Comment parsing
# ---------------------------------------------------------------------------

def test_parse_comments_handles_python_repr_list() -> None:
    raw = str([{"author": "a", "body": "ok"}, {"author": "b", "body": "fine"}])
    out = ingest._parse_comments(raw)
    assert len(out) == 2
    assert out[0]["body"] == "ok"


def test_parse_comments_handles_garbage() -> None:
    assert ingest._parse_comments("nonsense") == []
    assert ingest._parse_comments("") == []
    assert ingest._parse_comments(None) == []
    assert ingest._parse_comments(42) == []


def test_parse_comments_filters_non_dict_entries() -> None:
    out = ingest._parse_comments(str([{"body": "ok"}, "not a dict", 42]))
    assert out == [{"body": "ok"}]

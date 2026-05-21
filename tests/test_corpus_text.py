"""Direct tests for `app.services.corpus_text` — the shared text-
preprocessing helpers used by ingestion, the golden-set generator, AND
the eval harness. If these drift, query-time and index-time text stop
matching and embedding-based retrieval silently degrades.
"""
from __future__ import annotations

from app.services import corpus_text


# ---------------------------------------------------------------------------
# clean_whitespace — the function the bug was about
# ---------------------------------------------------------------------------

def test_clean_whitespace_normalizes_crlf_to_lf() -> None:
    """The original golden-set bug: raw GitHub bodies have \\r\\n."""
    raw = "line one\r\nline two\r\nline three"
    assert "\r" not in corpus_text.clean_whitespace(raw)
    assert corpus_text.clean_whitespace(raw) == "line one\nline two\nline three"


def test_clean_whitespace_collapses_blank_runs() -> None:
    raw = "p1\n\n\n\n\np2"
    assert corpus_text.clean_whitespace(raw) == "p1\n\np2"


def test_clean_whitespace_strips_trailing_space_per_line() -> None:
    raw = "line   \nline\t \n"
    assert corpus_text.clean_whitespace(raw) == "line\nline"


def test_clean_whitespace_handles_lone_carriage_returns() -> None:
    raw = "old mac\rline\rendings"
    assert "\r" not in corpus_text.clean_whitespace(raw)


def test_clean_whitespace_collapses_blank_lines_that_hold_only_spaces() -> None:
    """Regression — order-of-operations bug found in the DB audit:
    blank lines containing only spaces would survive the
    triple-newline collapse, then `_TRAILING_WS_RE` would strip the
    spaces and produce a fresh `\\n\\n\\n+` run with nothing to
    re-collapse it. ~1% of 988 ingested rows hit this."""
    raw = "foo\n   \n   \n   \nbar"
    out = corpus_text.clean_whitespace(raw)
    assert out == "foo\n\nbar"
    # Generalize: no 3+ blank-line runs of any kind should survive.
    import re
    assert not re.search(r"\n{3,}", out)


# ---------------------------------------------------------------------------
# clean_docs — Sphinx artifact stripping
# ---------------------------------------------------------------------------

def test_clean_docs_strips_header_macro() -> None:
    assert "{{ header }}" not in corpus_text.clean_docs("{{ header }}\nbody")


def test_clean_docs_strips_rule_lines() -> None:
    raw = "*****\nTitle\n*****\n\nbody"
    out = corpus_text.clean_docs(raw)
    assert "*****" not in out and "Title" in out and "body" in out


def test_clean_docs_strips_suppress_and_directives() -> None:
    raw = ".. ipython:: python\n   :suppress:\n   code\n\nprose"
    out = corpus_text.clean_docs(raw)
    assert ".. ipython" not in out
    assert ":suppress:" not in out
    assert "prose" in out


# ---------------------------------------------------------------------------
# parse_comments — corpus stores list-of-dict as a Python-repr string
# ---------------------------------------------------------------------------

def test_parse_comments_accepts_list_input() -> None:
    out = corpus_text.parse_comments([{"body": "ok"}, {"body": "fine"}])
    assert len(out) == 2


def test_parse_comments_parses_python_repr_string() -> None:
    raw = str([{"author": "a", "body": "ok"}])
    assert corpus_text.parse_comments(raw) == [{"author": "a", "body": "ok"}]


def test_parse_comments_degrades_on_garbage() -> None:
    assert corpus_text.parse_comments("nonsense") == []
    assert corpus_text.parse_comments("") == []
    assert corpus_text.parse_comments(None) == []
    assert corpus_text.parse_comments(42) == []


def test_parse_comments_filters_non_dict_entries() -> None:
    assert corpus_text.parse_comments(str([{"body": "ok"}, "x", 42])) == [{"body": "ok"}]


# ---------------------------------------------------------------------------
# format_issue — INDEX-TIME formatter, includes whitespace cleaning
# ---------------------------------------------------------------------------

def test_format_issue_uses_semantic_headers() -> None:
    record = {
        "title": "BUG: read_csv crashes",
        "body": "Repro:\n\n    pd.read_csv(missing.csv)",
        "maintainer_comments": str([{"body": "use engine='python'"}]),
    }
    out = corpus_text.format_issue(record)
    assert "Issue: BUG: read_csv crashes" in out
    assert "Problem Description:" in out
    assert "Maintainer Solution:" in out
    assert "engine='python'" in out


def test_format_issue_strips_crlf_from_body() -> None:
    """The behavior the bug fix turns on: indexed content has no \\r\\n."""
    record = {
        "title": "T",
        "body": "step 1\r\nstep 2\r\nstep 3",
        "maintainer_comments": "",
    }
    out = corpus_text.format_issue(record)
    assert "\r" not in out
    assert "step 1\nstep 2\nstep 3" in out


def test_format_issue_missing_comments_uses_placeholder() -> None:
    record = {"title": "T", "body": "B", "maintainer_comments": ""}
    out = corpus_text.format_issue(record)
    assert "(no maintainer responses)" in out


# ---------------------------------------------------------------------------
# chunk_doc — INDEX-TIME chunking
# ---------------------------------------------------------------------------

def test_chunk_doc_short_input_stays_single_chunk() -> None:
    assert corpus_text.chunk_doc("short", target_chars=1500) == ["short"]


def test_chunk_doc_splits_on_paragraph_boundaries() -> None:
    para = "X" * 500
    raw = "\n\n".join([para] * 4)
    chunks = corpus_text.chunk_doc(raw, target_chars=1100)
    assert len(chunks) >= 2
    for c in chunks:
        assert len(c) <= 1101  # +1 slack
        assert c.strip() == c

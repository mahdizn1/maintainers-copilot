#!/usr/bin/env python
"""Phase 1 of automated golden-set curation: judge every corpus row.

Walks `data_ml/data/raw/rag_corpus.json`, sends each issue to a
**fresh Claude Code subagent** via `claude-agent-sdk` (zero project
context — the agent only sees the rubric + the one row), and writes
the JSON verdict to `data_ml/data/golden_sets/_judgments.jsonl`.

JSONL append-per-row so a crash doesn't lose progress. Re-runs SKIP
issues already in the output file, so this script is resumable.

Phase 2 is `scripts/select_goldens.py` — it consumes the judgments,
picks top-25 per category by score, and writes the goldens.

## Auth note (subscription vs API)

`claude-agent-sdk` uses OAuth (Claude Code subscription tokens) when
`ANTHROPIC_API_KEY` is **not** set in the environment and your
`claude` CLI has valid login state. To force subscription usage,
unset the env var:
    unset ANTHROPIC_API_KEY
    python scripts/judge_golden_candidates.py --limit 3

Run a `--limit 3` first and confirm usage moved on the subscription
dashboard before the full run.

## Usage

    .venv/bin/python scripts/judge_golden_candidates.py [--limit N] [--model claude-sonnet-4-5]
"""
from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

# claude-agent-sdk is in [curate] extras — fail gracefully if missing.
try:
    from claude_agent_sdk import ClaudeAgentOptions, query
    from claude_agent_sdk import AssistantMessage, TextBlock
except ImportError as exc:
    print(
        "claude-agent-sdk not installed. Run: "
        "uv pip install --python .venv/bin/python -e '.[curate]'",
        file=sys.stderr,
    )
    raise SystemExit(2) from exc

_REPO_ROOT = Path(__file__).resolve().parent.parent
RUBRIC_PATH = _REPO_ROOT / "prompts" / "golden_judge_rubric.md"

# Two targets, two sources, two judgments files. Per the curation
# spec: the classifier golden MUST come from the held-out test split
# (no leakage from training data), while the RAG golden comes from
# the same corpus the chatbot recalls against.
TARGETS = {
    "rag": {
        "source": _REPO_ROOT / "data_ml" / "data" / "raw" / "rag_corpus.json",
        "output": _REPO_ROOT
        / "data_ml" / "data" / "golden_sets" / "_rag_judgments.jsonl",
    },
    "classifier": {
        "source": _REPO_ROOT / "data_ml" / "data" / "raw" / "test_fixed.json",
        "output": _REPO_ROOT
        / "data_ml" / "data" / "golden_sets" / "_classifier_judgments.jsonl",
    },
}


def load_judgments_index(output_path: Path) -> set[str]:
    """Set of issue_urls we've already judged (for resume)."""
    if not output_path.exists():
        return set()
    seen: set[str] = set()
    with output_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                seen.add(json.loads(line)["issue_url"])
            except (json.JSONDecodeError, KeyError):
                continue
    return seen


def build_row_prompt(record: dict) -> str:
    """One-row payload — the rubric is the system prompt; this is the message."""
    return json.dumps(
        {
            "issue_url": record.get("issue_url"),
            "title": record.get("title"),
            "body": record.get("body"),
            "target_label": record.get("target_label"),
            "maintainer_comments": record.get("maintainer_comments"),
        },
        ensure_ascii=False,
    )


_JSON_OBJECT_RE = re.compile(r"\{.*\}", re.DOTALL)


def parse_judgment(raw: str) -> dict[str, Any]:
    """Pull the JSON object out of the agent's reply.

    The rubric says "JSON only", but agents sometimes add a stray
    sentence. Regex-extract the first balanced-looking object.
    """
    stripped = raw.strip()
    # Strip a code fence if present.
    if stripped.startswith("```"):
        # ```json\n{...}\n```
        inner = stripped.split("\n", 1)[1].rsplit("```", 1)[0]
        stripped = inner.strip()
    m = _JSON_OBJECT_RE.search(stripped)
    if not m:
        raise ValueError(f"no JSON object in reply: {raw!r}")
    return json.loads(m.group(0))


async def collect_agent_text(prompt: str, options: ClaudeAgentOptions) -> str:
    """Run one SDK query, concatenate all assistant text blocks."""
    chunks: list[str] = []
    async for message in query(prompt=prompt, options=options):
        if isinstance(message, AssistantMessage):
            for block in message.content:
                if isinstance(block, TextBlock):
                    chunks.append(block.text)
    return "".join(chunks)


async def judge_one(
    record: dict,
    options: ClaudeAgentOptions,
) -> dict[str, Any]:
    """Judge one record. Returns the verdict dict (issue_url + result)."""
    raw_reply = await collect_agent_text(build_row_prompt(record), options)
    try:
        verdict = parse_judgment(raw_reply)
    except (ValueError, json.JSONDecodeError) as exc:
        # Save the raw reply for debugging but don't crash the whole run.
        return {
            "issue_url": record["issue_url"],
            "qualifies": False,
            "classifier": {"score": 0, "reason": f"parse_failed: {exc}"},
            "rag": {"score": 0, "reason": f"parse_failed: {exc}"},
            "_raw_reply_truncated": raw_reply[:500],
        }
    verdict["issue_url"] = record["issue_url"]
    verdict["target_label"] = record.get("target_label")
    return verdict


def append_judgment(verdict: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("a") as f:
        f.write(json.dumps(verdict, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--target",
        required=True,
        choices=list(TARGETS.keys()),
        help=(
            "Which golden to judge for. `rag` reads from rag_corpus.json "
            "and writes to _rag_judgments.jsonl. `classifier` reads from "
            "test_fixed.json (the held-out test split — never the training "
            "data) and writes to _classifier_judgments.jsonl."
        ),
    )
    p.add_argument(
        "--model",
        default="claude-haiku-4-5",
        help="Model for the subagent. haiku-4-5 is ~5x cheaper than sonnet-4-5.",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Stop after judging N NEW rows (skipping resumed). For dry-runs.",
    )
    p.add_argument(
        "--restart",
        action="store_true",
        help="Delete the existing judgments file before starting. Burns tokens.",
    )
    return p.parse_args()


async def main() -> int:
    args = parse_args()

    target = TARGETS[args.target]
    source_path = target["source"]
    output_path = target["output"]

    if not source_path.exists():
        print(f"source not found: {source_path}", file=sys.stderr)
        return 1
    if not RUBRIC_PATH.exists():
        print(f"rubric not found: {RUBRIC_PATH}", file=sys.stderr)
        return 1

    rubric = RUBRIC_PATH.read_text()
    with source_path.open() as f:
        corpus = json.load(f)

    if args.restart and output_path.exists():
        output_path.unlink()
    already_judged = load_judgments_index(output_path)

    options = ClaudeAgentOptions(
        model=args.model,
        system_prompt=rubric,
        # No tools — pure judgment. Saves tokens AND prevents the agent
        # from poking at the filesystem.
        allowed_tools=[],
        # Single response per row; no multi-turn back-and-forth.
        max_turns=1,
    )

    pending = [r for r in corpus if r.get("issue_url") not in already_judged]
    print(
        f"target={args.target}  source={source_path.name}  "
        f"size={len(corpus)}  already_judged={len(already_judged)}  "
        f"pending={len(pending)}  model={args.model}",
        file=sys.stderr,
    )

    judged = 0
    for record in pending:
        if args.limit is not None and judged >= args.limit:
            print(
                f"hit --limit {args.limit}, stopping (run again to continue)",
                file=sys.stderr,
            )
            break
        verdict = await judge_one(record, options)
        append_judgment(verdict, output_path)
        judged += 1
        print(
            f"  [{judged:>4}] {verdict['issue_url'][-40:]:<40}  "
            f"q={verdict.get('qualifies')}  "
            f"cls={verdict.get('classifier', {}).get('score')}  "
            f"rag={verdict.get('rag', {}).get('score')}",
            file=sys.stderr,
        )

    print(
        f"done. judged {judged} new rows. total on disk: "
        f"{len(load_judgments_index(output_path))}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

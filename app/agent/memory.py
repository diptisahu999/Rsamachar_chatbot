"""Sliding-window conversation memory: keep last N exchanges verbatim and summarize older ones."""

from __future__ import annotations

import re
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")


def _compact_snippet(text: str, max_len: int) -> str:
    """Strip URLs/markdown noise and trim text to a single concise line."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text or "")
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = cleaned.replace("**", "").replace("*", "")
    cleaned = _SPACE_RE.sub(" ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[: max_len - 3].rsplit(" ", 1)[0].rstrip(" ,;:-") + "..."
    return cleaned


def _summarize_older_turns(
    older: list[dict[str, str]],
    *,
    max_summary_chars: int = 700,
) -> str:
    """Deterministically condense older conversation turns without extra LLM calls."""
    if not older:
        return ""

    lines: list[str] = []
    idx = 0
    while idx < len(older):
        turn = older[idx]
        if turn["role"] == "user":
            q = _compact_snippet(turn["content"], 100)
            if idx + 1 < len(older) and older[idx + 1]["role"] == "assistant":
                a = _compact_snippet(older[idx + 1]["content"], 140)
                lines.append(f"- User asked: {q} | Covered: {a}")
                idx += 2
                continue
            lines.append(f"- User asked: {q}")
        else:
            a = _compact_snippet(turn["content"], 140)
            lines.append(f"- Earlier assistant note: {a}")
        idx += 1

    # Keep the most recent summarized items when older history grows long
    summary_lines: list[str] = []
    total = 0
    for line in reversed(lines):
        if total + len(line) + 1 > max_summary_chars and summary_lines:
            break
        summary_lines.append(line)
        total += len(line) + 1

    summary_lines.reverse()
    return "\n".join(summary_lines)


def build_conversation_context(
    history: list[dict[str, Any]] | None,
    *,
    max_recent_pairs: int = 2,
    max_chars_per_turn: int = 1500,
    max_summary_chars: int = 700,
) -> tuple[str, list[dict[str, str]]]:
    """Split history into (older_summary, last_n_verbatim_exchanges).

    With `max_recent_pairs=2`, up to the last 4 messages (2 user + 2 assistant)
    are kept verbatim; all earlier messages are condensed into `older_summary`.
    """
    cleaned: list[dict[str, str]] = []
    for raw in history or []:
        if not isinstance(raw, dict):
            continue
        role = str(raw.get("role") or "").strip().lower()
        content = str(raw.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            cleaned.append({"role": role, "content": content})

    if not cleaned:
        return "", []

    keep_count = max_recent_pairs * 2
    if len(cleaned) <= keep_count:
        older: list[dict[str, str]] = []
        recent_raw = cleaned
    else:
        older = cleaned[:-keep_count]
        recent_raw = cleaned[-keep_count:]

    recent = [
        {"role": t["role"], "content": t["content"][:max_chars_per_turn]}
        for t in recent_raw
    ]
    summary = _summarize_older_turns(older, max_summary_chars=max_summary_chars)
    return summary, recent


def to_langchain_messages(turns: list[dict[str, str]]) -> list[Any]:
    """Convert normalized `{role, content}` dicts into LangChain message objects."""
    messages: list[Any] = []
    for turn in turns:
        if turn["role"] == "user":
            messages.append(HumanMessage(content=turn["content"]))
        elif turn["role"] == "assistant":
            messages.append(AIMessage(content=turn["content"]))
    return messages

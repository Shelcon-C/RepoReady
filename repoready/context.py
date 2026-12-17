"""Fit model-visible evidence to an estimated request budget without changing the audit."""

from __future__ import annotations

import copy
import json

from corecoder.context import estimate_tokens

PROTOCOL_RESERVE = 512


class ContextBudgetExceeded(ValueError):
    pass


def _shorten(content: str) -> str:
    """Keep real head/tail evidence and a visible omission marker, including compact JSON."""
    try:
        value = json.loads(content)
    except ValueError:
        value = None
    wrapped = isinstance(value, dict) and isinstance(value.get("stdout"), str)
    text = value["stdout"] if wrapped else content
    if len(text) <= 128:
        return content
    keep = max(128, len(text) // 2)
    shortened = text[: keep * 3 // 4] + "\n[truncated for model context]\n" + text[-keep // 4 :]
    if wrapped:
        value["stdout"] = shortened
        return json.dumps(value, ensure_ascii=False)
    return shortened


def fit_messages(
    messages: list[dict], tools: list[dict], *, context_tokens: int, output_tokens: int
) -> list[dict]:
    """Reserve generation/protocol space, shrink tool text, then evict complete old turns.

    Uses CoreCoder's token estimator over serialized messages AND tool schemas. This is
    deliberately conservative for escaped JSON, but remains an estimate, not a tokenizer.
    """
    budget = context_tokens - output_tokens - PROTOCOL_RESERVE
    fitted = copy.deepcopy(messages)

    def fits():
        wire = json.dumps({"messages": fitted, "tools": tools}, ensure_ascii=False)
        return estimate_tokens([{"role": "user", "content": wire}]) <= budget

    while not fits():
        candidates = sorted(
            (m for m in fitted if m["role"] == "tool" and len(m.get("content", "")) > 128),
            key=lambda m: len(m["content"]),
            reverse=True,
        )
        changed = False
        for message in candidates:
            shortened = _shorten(message["content"])
            if len(shortened) < len(message["content"]):
                message["content"] = shortened
                changed = True
                break
        if changed:
            continue
        # Preserve the trusted system and original repository data. Evict old read rounds first.
        start = 2 if len(fitted) > 1 and fitted[1]["role"] == "user" else 1
        end = start + 1
        if start < len(fitted) and fitted[start].get("tool_calls"):
            while end < len(fitted) and fitted[end]["role"] == "tool":
                end += 1
        if end >= len(fitted):
            raise ContextBudgetExceeded("Model context budget cannot fit fixed instructions and latest turn")
        del fitted[start:end]
    return fitted

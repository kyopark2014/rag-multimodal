"""Per-request token breakdown: where do the input tokens go?

Splits one model request into system / tool definitions / human / AI text /
AI tool calls / tool results, using the same bytes/4 estimate as
``langgraph_agent.approx_tokens_from_text``. Logging only; never raises.
"""

from __future__ import annotations

import json
import logging
from collections import defaultdict

logger = logging.getLogger("token_breakdown")

_BYTES_PER_TOKEN = 4
_TOP_N = 3


def _approx(text: str) -> int:
    if not text:
        return 0
    return (len(text.encode("utf-8")) + _BYTES_PER_TOKEN - 1) // _BYTES_PER_TOKEN


def _content_text(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                if "text" in item:
                    parts.append(str(item["text"]))
                elif item.get("type") in ("image", "image_url"):
                    parts.append("")  # image cost is not text-estimable
                else:
                    parts.append(json.dumps(item, ensure_ascii=False, default=str))
            else:
                parts.append(str(item))
        return "\n".join(parts)
    return str(content)


def _tool_def_tokens(tools) -> dict[str, int]:
    """Estimated tokens per tool definition (name + description + schema)."""
    from langchain_core.utils.function_calling import convert_to_openai_tool

    out: dict[str, int] = {}
    for t in tools or []:
        try:
            spec = convert_to_openai_tool(t)
            name = spec.get("function", {}).get("name") or getattr(t, "name", "?")
            out[name] = _approx(json.dumps(spec, ensure_ascii=False, default=str))
        except Exception:
            out[getattr(t, "name", "?")] = 0
    return out


def compute_breakdown(system_text: str, messages: list, tools: list | None) -> dict:
    """Return {'total', 'parts': {...}, 'top_tool_results', 'top_tool_defs'}."""
    parts: dict[str, int] = defaultdict(int)
    parts["system"] = _approx(system_text)

    tool_defs = _tool_def_tokens(tools)
    parts["tool_defs"] = sum(tool_defs.values())

    call_names: dict[str, str] = {}
    result_by_tool: dict[str, int] = defaultdict(int)

    for m in messages:
        kind = getattr(m, "type", "")
        text_tokens = _approx(_content_text(getattr(m, "content", "")))
        if kind == "human":
            parts["human"] += text_tokens
        elif kind == "ai":
            parts["ai_text"] += text_tokens
            for tc in getattr(m, "tool_calls", None) or []:
                call_names[tc.get("id", "")] = tc.get("name", "?")
                parts["ai_tool_calls"] += _approx(
                    json.dumps(tc.get("args", {}), ensure_ascii=False, default=str)
                ) + _approx(tc.get("name", ""))
        elif kind == "tool":
            parts["tool_results"] += text_tokens
            name = call_names.get(getattr(m, "tool_call_id", ""), "?")
            result_by_tool[name] += text_tokens
        elif kind == "system":
            parts["system"] += text_tokens
        else:
            parts["other"] += text_tokens

    return {
        "total": sum(parts.values()),
        "parts": dict(parts),
        "top_tool_results": sorted(result_by_tool.items(), key=lambda kv: -kv[1])[:_TOP_N],
        "top_tool_defs": sorted(tool_defs.items(), key=lambda kv: -kv[1])[:_TOP_N],
    }


def log_breakdown(system_text: str, messages: list, tools: list | None, response=None) -> dict | None:
    """Log the breakdown (estimate) next to the provider-reported usage."""
    try:
        bd = compute_breakdown(system_text, messages, tools)
        total = max(bd["total"], 1)
        pct = " ".join(
            f"{k}={v}({v * 100 // total}%)"
            for k, v in sorted(bd["parts"].items(), key=lambda kv: -kv[1])
            if v
        )
        usage = getattr(response, "usage_metadata", None) or {}
        details = usage.get("input_token_details") or {}
        reported = (
            f" | reported: input={usage.get('input_tokens')} output={usage.get('output_tokens')}"
            f" cache_read={details.get('cache_read', 0)} cache_creation={details.get('cache_creation', 0)}"
            if usage
            else ""
        )
        logger.info(
            "token breakdown: est_total=%s tools=%d | %s | top_results=%s | top_defs=%s%s",
            bd["total"],
            len(tools or []),
            pct,
            bd["top_tool_results"],
            bd["top_tool_defs"],
            reported,
        )
        return bd
    except Exception:
        logger.debug("token breakdown failed", exc_info=True)
        return None

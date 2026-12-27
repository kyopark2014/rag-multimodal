"""Tests for size-based summary trigger and old tool-result clearing."""

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

import langgraph_agent as lg


def _call(i: int, body: str, name: str = "bash"):
    return [
        AIMessage(
            content="",
            tool_calls=[{"name": name, "args": {}, "id": f"t{i}", "type": "tool_call"}],
        ),
        ToolMessage(content=body, tool_call_id=f"t{i}", name=name),
    ]


def _history(n: int, body: str = "line one\n" + "X" * 4000, name: str = "bash"):
    msgs = [HumanMessage(content="q")]
    for i in range(n):
        msgs.extend(_call(i, body, name))
    msgs.append(AIMessage(content="done"))
    return msgs


def _tool_msgs(msgs):
    return [m for m in msgs if isinstance(m, ToolMessage)]


def test_trigger_fraction_by_window(monkeypatch):
    monkeypatch.delenv("COMPACTION_TRIGGER_PCT", raising=False)
    assert lg.compaction_trigger_fraction(1_000_000) == 0.60
    assert lg.compaction_trigger_fraction(300_000) == 0.70
    assert lg.compaction_trigger_fraction(272_000) == 0.70
    assert lg.compaction_trigger_fraction(200_000) == 0.75


def test_trigger_fraction_env_override(monkeypatch):
    monkeypatch.setenv("COMPACTION_TRIGGER_PCT", "55")
    assert lg.compaction_trigger_fraction(1_000_000) == 0.55


def test_clear_keeps_recent_and_pairs():
    msgs = _history(20)
    out, n = lg.clear_old_tool_results(msgs, threshold_tokens=1, keep_recent=5, batch=5)
    assert len(out) == len(msgs)
    assert n == 15
    tools = _tool_msgs(out)
    assert all(t.content.startswith(lg._TOOL_CLEARED_PREFIX) for t in tools[:15])
    assert all(not t.content.startswith(lg._TOOL_CLEARED_PREFIX) for t in tools[15:])
    # tool_call_ids preserved, AI tool_calls untouched
    assert [t.tool_call_id for t in tools] == [t.tool_call_id for t in _tool_msgs(msgs)]
    assert [getattr(m, "tool_calls", None) for m in out] == [
        getattr(m, "tool_calls", None) for m in msgs
    ]
    assert "bash" in tools[0].content and "line one" in tools[0].content


def test_clear_is_batched_for_cache_stability():
    # 5..9 tool results all clear the same prefix -> identical view prefix.
    a, _ = lg.clear_old_tool_results(_history(10), threshold_tokens=1, keep_recent=5, batch=5)
    b, _ = lg.clear_old_tool_results(_history(13), threshold_tokens=1, keep_recent=5, batch=5)
    ca = [t.content for t in _tool_msgs(a) if t.content.startswith(lg._TOOL_CLEARED_PREFIX)]
    cb = [t.content for t in _tool_msgs(b) if t.content.startswith(lg._TOOL_CLEARED_PREFIX)]
    assert ca == cb and len(ca) == 5


def test_clear_noop_below_threshold_and_small_results():
    msgs = _history(10)
    out, n = lg.clear_old_tool_results(msgs, threshold_tokens=10_000_000)
    assert n == 0 and out is msgs
    small = _history(20, body="tiny")
    out, n = lg.clear_old_tool_results(small, threshold_tokens=1, batch=1)
    assert n == 0


def test_clear_skips_protected_and_is_idempotent():
    skill = _history(12, name="get_skill_instructions")
    _, n = lg.clear_old_tool_results(skill, threshold_tokens=1, keep_recent=2, batch=1)
    assert n == 0
    msgs = _history(12)
    once, n1 = lg.clear_old_tool_results(msgs, threshold_tokens=1, keep_recent=2, batch=1)
    twice, n2 = lg.clear_old_tool_results(once, threshold_tokens=1, keep_recent=2, batch=1)
    assert n1 == 10 and n2 == 0


def test_compact_clears_before_summarizing(monkeypatch):
    monkeypatch.setattr(lg, "summarize_conversation_segment", lambda *a, **k: "SUMMARY")
    msgs = _history(20)  # ~20k tokens
    # window 100k, 75% trigger = 75k; clear threshold = 45k -> below, no clearing
    out, summary, through = lg.compact_messages_for_model(msgs, context_window=100_000)
    assert summary == "" and through == 0
    assert not any(t.content.startswith(lg._TOOL_CLEARED_PREFIX) for t in _tool_msgs(out))
    # window 30k: clear threshold = 13.5k -> clears, summary trigger 22.5k not reached
    out, summary, through = lg.compact_messages_for_model(msgs, context_window=30_000)
    assert summary == "" and through == 0
    assert any(t.content.startswith(lg._TOOL_CLEARED_PREFIX) for t in _tool_msgs(out))
    assert lg.approx_tokens_for_messages(out) < lg.approx_tokens_for_messages(msgs)


def test_clear_disabled_by_env(monkeypatch):
    monkeypatch.setenv("TOOL_RESULT_CLEAR", "0")
    out, _, _ = lg.compact_messages_for_model(_history(20), context_window=30_000)
    assert not any(t.content.startswith(lg._TOOL_CLEARED_PREFIX) for t in _tool_msgs(out))


def test_force_through_clears_without_threshold_or_keep_recent():
    msgs = _history(3, body="line one\n" + "X" * 4000)
    out, n = lg.clear_old_tool_results(
        msgs, threshold_tokens=0, force_through=len(msgs)
    )
    assert n == 3
    assert len(out) == len(msgs)
    assert all(
        lg._tool_content_to_text(m.content).startswith(lg._TOOL_CLEARED_PREFIX)
        for m in _tool_msgs(out)
    )
    assert [m.tool_call_id for m in _tool_msgs(out)] == ["t0", "t1", "t2"]


def test_force_through_only_before_index():
    msgs = _history(3)
    first_two_end = 5  # [H, A0, T0, A1, T1, A2, T2, ...]: T0=2, T1=4
    out, n = lg.clear_old_tool_results(
        msgs, threshold_tokens=0, force_through=first_two_end
    )
    assert n == 2
    tools = _tool_msgs(out)
    assert lg._tool_content_to_text(tools[2].content).startswith("line one")


def test_force_through_respects_protected_and_min_tokens():
    msgs = _history(1, body="tiny")
    out, n = lg.clear_old_tool_results(
        msgs, threshold_tokens=0, force_through=len(msgs)
    )
    assert n == 0
    msgs = _history(1, name="get_skill_instructions")
    out, n = lg.clear_old_tool_results(
        msgs, threshold_tokens=0, force_through=len(msgs)
    )
    assert n == 0


def test_compact_messages_honours_tool_clear_through(monkeypatch):
    monkeypatch.setenv("TOOL_RESULT_CLEAR", "0")
    msgs = _history(3)
    out, _, _ = lg.compact_messages_for_model(
        msgs, context_window=1_000_000, summarize=False,
        tool_clear_through=len(msgs),
    )
    assert all(
        lg._tool_content_to_text(m.content).startswith(lg._TOOL_CLEARED_PREFIX)
        for m in _tool_msgs(out)
    )

import copy

from repoready.context import fit_messages


def test_evicts_old_tool_group_without_orphaning_latest_calls_or_mutating_history():
    messages = [
        {"role": "system", "content": "trusted task"},
        {"role": "user", "content": "repository facts"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "old", "type": "function", "function": {"name": "read", "arguments": "x" * 30_000}}
            ],
        },
        {"role": "tool", "tool_call_id": "old", "content": "old evidence"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "latest", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "latest", "content": "latest evidence"},
    ]
    original = copy.deepcopy(messages)
    fitted = fit_messages(messages, [], context_tokens=8192, output_tokens=4096)
    assert messages == original
    assert fitted[0] == {"role": "system", "content": "trusted task"}
    assert fitted[1] == {"role": "user", "content": "repository facts"}
    assert [m["tool_call_id"] for m in fitted if m["role"] == "tool"] == ["latest"]
    assert [c["id"] for m in fitted for c in m.get("tool_calls", [])] == ["latest"]
    assert fitted[-1]["content"] == "latest evidence"


def test_medium_tool_replies_can_shrink_before_rejecting_a_small_window():
    messages = [
        {"role": "system", "content": "x" * 8500},
        {"role": "user", "content": "repository facts"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": f"call-{i}", "type": "function", "function": {"name": "read", "arguments": "{}"}}
                for i in range(10)
            ],
        },
    ]
    messages.extend(
        {
            "role": "tool",
            "tool_call_id": f"call-{i}",
            "content": '{"status":"ok","stdout":"' + "data" * 110 + '"}',
        }
        for i in range(10)
    )
    fitted = fit_messages(messages, [], context_tokens=8192, output_tokens=4096)
    assert fitted[1]["content"] == "repository facts"
    assert len([m for m in fitted if m["role"] == "tool"]) == 10
    assert any("truncated for model context" in (m.get("content") or "") for m in fitted)

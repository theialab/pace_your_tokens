"""Native tool calls that name no function."""

from __future__ import annotations

import a11
from a11.sdk import llm

from agent.actions import turn


def test_the_feed_drops_a_call_that_names_no_function_with_its_result() -> None:
    def call(number: int, name: str) -> dict:
        return {"id": f"c{number}", "type": "function",
                "function": {"name": name, "arguments": '{"to": "F1", "reason": "a"}'}}

    reply = llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk(
        {"role": "assistant", "tool_calls": [call(1, "move"), call(2, ""), call(3, "reveal")]})])
    results = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({"messages": [
        {"role": "tool", "tool_call_id": f"c{number}", "content": "ok"} for number in range(1, 4)
    ]})])

    fed = turn._without_nameless([reply, results])

    assert [one["id"] for one in a11.from_chunk(fed[0].content[0])["tool_calls"]] == ["c1", "c3"]
    assert [one["tool_call_id"] for one in a11.from_chunk(fed[1].content[0])["messages"]] == [
        "c1", "c3"]
    alone = llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk(
        {"role": "assistant", "content": "", "tool_calls": [call(4, "")]})])
    assert "tool_calls" not in a11.from_chunk(turn._without_nameless([alone])[0].content[0])
    plain = llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk(
        {"role": "assistant", "tool_calls": [call(5, "move")]})])
    assert turn._without_nameless([plain])[0] is plain

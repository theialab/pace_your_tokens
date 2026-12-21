"""Target forms a model copies from the prompt or a listing, and replies that repeat a call."""

from __future__ import annotations

import a11
from a11.sdk import llm

from agent import engine, types
from agent.episode import text_map
from agent.actions import turn
from agent.actions.skills import path as path_action
from agent.actions.skills import reveal as reveal_action
from agent.episode import points
from test_graph_queries import observed  # noqa: F401 -- the fixture
from test_hypotheses import four_frontiers  # noqa: F401 -- the fixture


def test_a_frontier_line_copied_with_its_point_names_its_frontier(four_frontiers) -> None:
    state = four_frontiers
    line = next(line for _owner, line in text_map.frontier_entries(state, types.RoundView())
                if line.startswith("F1@")).split()[0]

    assert points.resolve(state, line).kind == "frontier"
    assert points.resolve(state, line).ref == points.resolve(state, "A0:F1").ref


def test_the_placeholder_word_names_the_object_nearest_its_point(observed) -> None:
    state = engine.load_state("query-test")
    token = points.token(state, points.floor_grid(state), state.live.instances["a"])

    assert points.resolve(state, f"object@{token.split('@')[1]}").node_id == "a"


def test_a_lone_target_reads_as_the_list_reveal_and_path_take() -> None:
    reveal = reveal_action.RevealRequest.model_validate(
        {"episode_id": "e", "target": "F1", "reason": "see"})
    path = path_action.PathRequest.model_validate(
        {"episode_id": "e", "target": "F1", "reason": "route"})

    assert reveal.targets == ["F1"] and path.to == ["F1"]
    assert "target" not in reveal_action.RevealRequest.model_json_schema()["properties"]


def test_the_feed_cuts_a_reply_at_its_first_repeated_call() -> None:
    def call(number: int, target: str, reason: str) -> dict:
        arguments = f'{{"targets": ["{target}"], "reason": "{reason}"}}'
        return {"id": f"c{number}", "type": "function",
                "function": {"name": "reveal", "arguments": arguments}}

    calls = [call(1, "F1", "a"), call(2, "F2", "b"), call(3, "F1", "again"), call(4, "F3", "c")]
    reply = llm.Interaction(role=llm.Role.ASSISTANT,
                            content=[a11.to_chunk({"role": "assistant", "tool_calls": calls})])
    results = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({"messages": [
        {"role": "tool", "tool_call_id": f"c{number}", "content": "ok"} for number in range(1, 5)
    ]})])

    fed = turn._without_repeats([reply, results])

    assert [one["id"] for one in a11.from_chunk(fed[0].content[0])["tool_calls"]] == ["c1", "c2"]
    assert [one["tool_call_id"] for one in a11.from_chunk(fed[1].content[0])["messages"]] == [
        "c1", "c2"]
    plain = llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk(
        {"role": "assistant", "tool_calls": [calls[0], calls[1], calls[3]]})])
    assert turn._without_repeats([plain])[0] is plain

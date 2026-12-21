"""Replay an episode and read the house it was played in."""

from __future__ import annotations

import json
from types import SimpleNamespace

import a11
import pytest
from a11.sdk import llm

from agent import types
from agent.records import replay
from agent.records import store
from agent.state import (
    EpisodeState,
    GraphState,
    LiveArea,
    LiveState,
    StepRecord,
)
from agent.mapping import visual_memory as visual_memory
from agent.sim import session as live_session


def test_live_cell_state_keeps_floor_layers_separate() -> None:
    before = EpisodeState.model_validate(
        {
            "dataset": "HM3D-Live",
            "house": "house",
            "seed": 0,
            "graph": {"location": "region_0"},
            "live": {"evidence": {
                "semantic": {0: {"7": 2}},
                "wall_cells": {0: [8]},
                "nav_wall_cells": {0: [8]},
                "floor_cells": {0: [7]},
            }},
        }
    )
    assert before.live.evidence.semantic == {0: {7: 2}}
    assert before.live.evidence.wall_cells == {0: {8}}

    from agent.mapping import wire

    after = before.model_copy(deep=True)
    after.live.evidence.semantic[1] = {7: 4}
    after.live.evidence.floor_cells[1] = {7}
    delta = wire.map_delta("episode", before, after, 10, 11)
    assert [(layer.floor_index, layer.cells, layer.classes) for layer in delta.layers] == [
        (1, [7], [4])
    ]


def test_a_map_delta_carries_new_contact_cells() -> None:
    from agent.mapping import wire

    before = EpisodeState.model_validate(
        {"dataset": "HM3D-Live", "house": "house", "seed": 0,
         "graph": {"location": "region_0"}, "live": {"evidence": {"floor_cells": {0: [7]}}}}
    )
    before.live.evidence.contact_cells[0] = {3}
    after = before.model_copy(deep=True)
    after.live.evidence.contact_cells[0] = {3, 4}

    delta = wire.map_delta("episode", before, after, 10, 11)

    assert [(layer.floor_index, layer.contact_cells) for layer in delta.layers] == [(0, [4])]


def test_live_floor_selection_survives_serialization() -> None:
    state = EpisodeState.model_validate(
        {
            "dataset": "HM3D-Live",
            "house": "house",
            "seed": 0,
            "graph": {"location": "region_0"},
            "live": {"floor_index": 2, "position": [1.0, 6.0, 2.0]},
        }
    )

    restored = EpisodeState.model_validate(state.to_dict())

    assert restored.live.floor_index == 2


def test_a_live_replay_folds_its_archive_into_the_step_it_belongs_to(monkeypatch) -> None:
    """Growth reads captures through the step's own count; the cone reads only that step's.

    A live step's recorded ``in_view`` names ``<room>:<category>`` ids the survey has since
    re-segmented, so both sets come from the archived instance ids instead.
    """
    from agent.records import replay
    from agent.mapping import visual_memory
    from agent.sim import session

    monkeypatch.setattr(
        visual_memory,
        "deltas",
        lambda path: [
            {"sequence": 1, "visible": ["a"]},
            {"sequence": 2, "visible": ["b"]},
            {"sequence": 3, "visible": ["c"]},
        ],
    )
    monkeypatch.setattr(session, "nodes_for", lambda state, seen: sorted(seen))

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1, graph=GraphState(location="area_0")
    )
    sight = replay._LiveSight("episode", state)

    assert sight.through(0) == []
    assert sight.through(2) == ["a", "b"]
    assert sight.through(3) == ["a", "b", "c"]
    # The step that took capture 3 was looking only at what capture 3 rendered.
    assert sight.between(2, 3) == ["c"]
    # A step that took no capture of its own has an empty cone and loses nothing it knew.
    assert sight.between(3, 3) == []
    assert sight.through(3) == ["a", "b", "c"]


def test_a_resegmented_capture_archives_its_floor_partition(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        visual_memory.wire, "capture_delta",
        lambda capture, *_: visual_memory.wire.CaptureDelta(floor_index=capture.floor_index),
    )
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1, graph=GraphState(location="area_0"),
        live=LiveState(areas={
            0: [LiveArea(id="area_0", cells=[1, 2], floor_index=0)],
            1: [LiveArea(id="area_9", cells=[9], floor_index=1)],
        }),
    )
    capture = SimpleNamespace(floor_index=0)

    visual_memory.keep(tmp_path, 1, capture, state, {})
    visual_memory.keep(tmp_path, 2, capture, state, {}, resegmented=True)

    first, second = visual_memory.deltas(tmp_path)
    assert "areas" not in first
    assert second["areas"] == [{"id": "area_0", "cells": [1, 2], "floor_index": 0}]


def test_a_capture_view_is_not_read_as_a_delta(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(
        visual_memory.wire, "capture_delta",
        lambda capture, *_: visual_memory.wire.CaptureDelta(floor_index=capture.floor_index),
    )
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1, graph=GraphState(location="area_0")
    )
    capture = SimpleNamespace(
        floor_index=0, eye=[0.0, 1.0, 0.0], rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
        instances=[],
    )

    visual_memory.keep(tmp_path, 3, capture, state, {}, {"colour": b"jpg"})

    assert (visual_memory.captures_dir(tmp_path) / "3.view.json").is_file()
    assert [one["sequence"] for one in visual_memory.deltas(tmp_path)] == [3]


def test_a_live_replay_reads_through_a_frame_only_capture(monkeypatch, scratch_episodes) -> None:
    """A frame-only capture keeps a frame and a view and no cells: a fold skips its sequence,
    and a step ending on it replays."""
    from agent import state as episode_state

    monkeypatch.setattr(
        visual_memory.wire, "capture_delta",
        lambda capture, *_: visual_memory.wire.CaptureDelta(
            floor_index=0, position=list(capture.position), heading=0.0, floor_cells=[4],
        ),
    )
    monkeypatch.setattr(live_session, "nodes_for", lambda _state, seen: sorted(seen))
    graph = GraphState(location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"])
    graph.spend("look", "seen", pose=[1.0, 0.0, 1.0], heading=0.0, capture=1, trail=1)
    graph.spend("move", "walked", pose=[1.0, 0.0, 2.0], heading=0.0, capture=2, trail=2)
    graph.spend("move", "walked", pose=[1.0, 0.0, 3.0], heading=0.0, capture=3, trail=3)
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1, graph=graph,
        live=LiveState(captures=3, pose_history=[[1.0, 0.0, 1.0], [1.0, 0.0, 2.0],
                                                 [1.0, 0.0, 3.0]]),
    )
    where = episode_state.episode_dir("episode")
    capture = SimpleNamespace(
        floor_index=0, position=[1.0, 0.0, 1.0], eye=[], rotation=[], instances=[],
    )
    visual_memory.keep(where, 1, capture, state, {})
    (visual_memory.captures_dir(where) / "2.view.json").write_text(visual_memory.CaptureView(
        eye=[1.0, 0.9, 2.0], rotation=[[1, 0, 0], [0, 1, 0], [0, 0, 1]], hfov_deg=79.0,
        frame_only=True, floor_index=0,
    ).model_dump_json())
    visual_memory.keep(where, 3, capture, state, {})

    assert [one["sequence"] for one in visual_memory.deltas(where)] == [1, 3]
    assert visual_memory.delta(where, 2) is None and visual_memory.view(where, 2).frame_only
    assert visual_memory.view_cells(where, 2, 0, 0.0) == {4}
    steps = replay.build("episode", state).steps
    assert [step.capture for step in steps] == [0, 1, 2, 3]
    assert steps[2].in_view == []


def test_a_live_replay_step_zero_has_a_pose_but_no_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from agent.mapping import visual_memory
    from agent.sim import session

    monkeypatch.setattr(visual_memory, "deltas", lambda *_: [{
        "sequence": 1,
        "position": [1.0, 2.0, 3.0],
        "heading": 0.75,
        "visible": ["spawn-object"],
    }])
    monkeypatch.setattr(session, "nodes_for", lambda _state, seen: sorted(seen))
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(
            location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"]
        ),
        live=LiveState(pose_history=[[1.0, 2.0, 3.0]]),
    )

    first_step = replay.build("episode", state).steps[0]

    assert first_step.capture == 0
    assert first_step.pose == [1.0, 2.0, 3.0]
    assert first_step.poses == [[1.0, 2.0, 3.0]]
    assert first_step.heading is None
    assert first_step.in_view == []
    assert "spawn-object" not in first_step.new_ids


def test_a_live_replay_assigns_the_first_capture_pair_to_look(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(visual_memory, "deltas", lambda *_: [
        {
            "sequence": 1,
            "position": [1.0, 2.0, 3.0],
            "heading": 0.75,
            "visible": [],
        },
        {
            "sequence": 2,
            "position": [1.2, 2.0, 3.0],
            "heading": 0.75,
            "visible": ["confirmed-object"],
        },
    ])
    monkeypatch.setattr(
        live_session, "nodes_for", lambda _state, seen: sorted(seen)
    )
    graph = GraphState(
        location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"]
    )
    graph.spend(
        "look", "seen", pose=[1.2, 2.0, 3.0], heading=0.75,
        in_view=["confirmed-object"], capture=2, trail=2,
    )
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=graph,
        live=LiveState(
            captures=2,
            pose_history=[[1.0, 2.0, 3.0], [1.2, 2.0, 3.0]],
        ),
    )

    steps = replay.build("episode", state).steps

    assert steps[0].capture == 0
    assert steps[1].action == "look"
    assert steps[1].capture == 2
    assert steps[1].poses == [[1.2, 2.0, 3.0]]
    assert steps[1].in_view == ["confirmed-object"]

def test_each_tool_call_is_a_step_holding_the_last_capture(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(visual_memory, "deltas", lambda *_: [
        {"sequence": 1, "position": [1.0, 2.0, 3.0], "heading": 0.75, "visible": []},
    ])
    monkeypatch.setattr(live_session, "nodes_for", lambda _state, seen: sorted(seen))
    graph = GraphState(location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"])
    graph.spend("look", "seen", pose=[1.0, 2.0, 3.0], heading=0.75, capture=1, trail=1)
    graph.spend("walk", "walked", pose=[2.0, 2.0, 3.0], heading=0.5, capture=1, trail=2)
    graph.spend("walk", "walked", pose=[3.0, 2.0, 3.0], heading=0.5, capture=1, trail=3)
    graph.log[0].at, graph.log[1].at, graph.log[2].at = 10.0, 30.0, 32.0
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1, graph=graph,
        live=LiveState(
            captures=1, pose_history=[[1.0, 2.0, 3.0], [2.0, 2.0, 3.0], [3.0, 2.0, 3.0]],
        ),
    )
    calls = [
        types.ToolCallRecord(id="look", name="look", started_at=9.0, ended_at=11.0),
        types.ToolCallRecord(
            id="query", name="query", reason="check", result="no matches",
            started_at=20.0, ended_at=21.0,
        ),
        types.ToolCallRecord(id="finish", name="finish", started_at=29.0, ended_at=33.0),
    ]

    steps = replay.build("episode", state, calls=calls).steps

    assert [(step.action, step.call_id) for step in steps[1:]] == [
        ("look", "look"), ("query", "query"), ("walk", "finish"), ("walk", "finish"),
    ]
    query = steps[2]
    assert (query.result, query.reason, query.kind) == ("no matches", "check", "query")
    assert query.capture == 1
    assert query.pose == [1.0, 2.0, 3.0]
    assert query.heading == 0.75
    assert query.poses == []


def test_a_live_step_carries_the_route_it_walked(monkeypatch: pytest.MonkeyPatch) -> None:
    """Each step takes the pose-history slice its own ``trail`` length names.

    A record written before the field carries ``trail`` 0, and the step falls back to the one
    pose it recorded, which is what a reader appends to the map's trail.
    """
    from agent.mapping import visual_memory
    from agent.sim import session

    monkeypatch.setattr(visual_memory, "deltas", lambda *_: [])
    monkeypatch.setattr(session, "nodes_for", lambda _state, seen: sorted(seen))
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(
            location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"]
        ),
        live=LiveState(
            pose_history=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
        ),
    )
    state.graph.log = [
        StepRecord(action="walk", result="walked", trail=2, pose=[1.0, 0.0, 0.0], heading=1.5),
        StepRecord(
            action="look", result="noticed", trail=2, pose=[1.0, 0.0, 0.0], heading=1.5,
            progress={"action": "look", "new_instances": 3, "new_surveyed_cells": 160},
        ),
        StepRecord(action="walk", result="walked", trail=3, pose=[2.0, 0.0, 0.0], heading=-0.5),
        StepRecord(action="guess", result="predicted"),
    ]

    steps = replay.build("episode", state).steps

    assert steps[0].pose == [0.0, 0.0, 0.0]
    assert steps[1].poses == [[1.0, 0.0, 0.0]]
    # A step that walked nothing adds no point, and does not rewind the trail.
    assert steps[2].poses == []
    assert steps[3].poses == [[2.0, 0.0, 0.0]]
    # A call that moved no body records no length, so it takes no slice.
    assert steps[4].poses == []
    # The heading rides with the pose, and a call that does not move leaves both where they stood.
    assert steps[4].pose == [2.0, 0.0, 0.0]
    assert [step.heading for step in steps] == [None, 1.5, 1.5, -0.5, -0.5]
    assert state.graph.log[1].progress.new_instances == 3
    assert state.graph.log[1].progress.new_surveyed_cells == 160


@pytest.mark.parametrize(("mode", "action"), [("agent-graph", "move")])
def test_saved_decision_reasons_survive_replay(mode, action, monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(replay.nav, "known_ids", lambda *_: [])
    monkeypatch.setattr(replay.nav, "room_display_id", lambda _state, room: room)
    monkeypatch.setattr(replay, "_LiveSight", lambda *_: SimpleNamespace(
        through=lambda _: [], between=lambda *_: [], observation=lambda *_: None,
    ))
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house", seed=1,
        graph=GraphState(location="area_0"),
        live=LiveState(),
    )
    reason = "I will enter the kitchen area because the mug is likely to be there."
    state.graph.spend(action, "moved", because=reason)
    state.graph.spend("look", "observed")
    path = tmp_path / "state.json"
    path.write_text(state.model_dump_json())
    restored = EpisodeState.model_validate_json(path.read_text())
    restored.graph.spend(action, "moved again", because="The cabinet is still out of view.")
    path.write_text(restored.model_dump_json())

    saved = EpisodeState.model_validate_json(path.read_text())
    tape = replay.Replay.model_validate_json(replay.build("episode", saved).model_dump_json())

    assert [step.reason for step in tape.steps] == [
        "", reason, "", "The cabinet is still out of view.",
    ]


def _codex_round(call_id: str, request: dict, text: str, at: int, failure: str = "") -> list:
    """A Codex call and the user interaction holding its outputs beside the text it read."""
    codex = {llm.BACKEND_METADATA_KEY: b"codex"}
    statuses = {} if not failure else {
        llm.TOOL_STATUSES_METADATA_KEY: json.dumps(
            {call_id: {"code": a11.StatusCode.INVALID_ARGUMENT.value, "message": failure}},
        ).encode(),
    }
    return [
        llm.Interaction(
            role=llm.Role.ASSISTANT, created_at_millis=at, backend_specific_metadata=codex,
            action_calls=[a11.ActionMessage(id=call_id, name="move")],
            content=[a11.to_chunk({"role": "assistant", "content": "", "tool_calls": [{
                "id": call_id, "type": "function",
                "function": {"name": "move", "arguments": json.dumps({"request": request})},
            }]})],
        ),
        llm.Interaction(
            role=llm.Role.USER, created_at_millis=at + 2000,
            backend_specific_metadata={**codex, **statuses},
            action_outputs={call_id: []},
            content=[a11.to_chunk({"role": "user", "content": text})],
        ),
    ]


def _claude_code_round(
    call_id: str, request: dict, text: str, at: int, failure: str = "",
) -> list:
    """A Claude Code call and the user interaction whose native block holds its result."""
    claude = {llm.BACKEND_METADATA_KEY: b"claude_code"}
    result = {"type": "tool_result", "tool_use_id": call_id, "content": text}
    if failure:
        result["is_error"] = True
    return [
        llm.Interaction(
            role=llm.Role.ASSISTANT, created_at_millis=at, backend_specific_metadata=claude,
            action_calls=[a11.ActionMessage(id=call_id, name="move")],
            content=[a11.to_chunk({"role": "assistant", "content": [
                {"type": "tool_use", "id": call_id, "name": "move", "input": {"request": request}},
            ]})],
        ),
        llm.Interaction(
            role=llm.Role.USER, created_at_millis=at + 2000, backend_specific_metadata=claude,
            content=[a11.to_chunk({"role": "user", "content": [result]})],
        ),
    ]


@pytest.mark.parametrize("round_of", [_codex_round, _claude_code_round])
async def test_each_call_holds_the_steps_it_logged_and_the_result_it_returned(
    monkeypatch: pytest.MonkeyPatch, round_of,
) -> None:
    """A call runs from the interaction naming it to the one holding its output, so the record
    a `move` wrote belongs to it, and its result is the text the model read."""
    moved = "move F2 arrived walked=2.1m @(0.4,2.0) facing=-110\nnew blanket@(-0.5,1.5)"
    refused = "INVALID_ARGUMENT: no frontier F9"
    history = [
        *round_of("call-1", {"to": "F2", "reason": "explore"}, moved, 10_000),
        *round_of("call-2", {"to": "F9"}, refused, 20_000, failure=refused),
    ]
    saved = store.EpisodeStore.__new__(store.EpisodeStore)

    async def conversation(_episode_id):
        return history

    monkeypatch.setattr(saved, "conversation", conversation)

    calls = await saved.tool_calls("episode")

    assert [(call.id, call.reason, call.result, call.failed) for call in calls] == [
        ("call-1", "explore", moved, False), ("call-2", "", refused, True),
    ]
    assert [(call.started_at, call.ended_at) for call in calls] == [(10.0, 12.0), (20.0, 22.0)]
    assert not [
        block for turn in store._present(history) for block in turn.blocks
        if block.kind == store.presentation.BlockKind.TEXT
    ]

    monkeypatch.setattr(visual_memory, "deltas", lambda *_: [])
    monkeypatch.setattr(live_session, "nodes_for", lambda _state, seen: sorted(seen))
    graph = GraphState(location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"])
    with graph.calling("move"):
        graph.spend("walk", "walked", pose=[1.0, 2.0, 3.0], heading=0.5, trail=1)
        graph.log[0].at = 10.5
        graph.spend("look", "seen", pose=[1.0, 2.0, 3.0], heading=0.5, trail=1)
    graph.log[0].at = 11.5
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1, graph=graph,
        live=LiveState(pose_history=[[1.0, 2.0, 3.0]]),
    )

    steps = replay.build("episode", state, calls=calls).steps

    assert [(step.action, step.call_id) for step in steps[1:]] == [
        ("move", "call-1"), ("move", "call-2"),
    ]
    assert steps[2].result == refused


def test_a_call_that_walked_and_turned_is_one_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """A `move` record folds its walk and its sweep: one step drawing the map through its last
    capture, the whole trail it walked and every node its captures rendered."""
    monkeypatch.setattr(visual_memory, "deltas", lambda *_: [
        {"sequence": sequence, "visible": [f"node-{sequence}"]} for sequence in range(1, 7)
    ])
    monkeypatch.setattr(live_session, "nodes_for", lambda _state, seen: sorted(seen))
    graph = GraphState(location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"])
    with graph.calling("move"):
        graph.spend("walk", "walked", pose=[2.0, 0.0, 0.0], heading=0.5, capture=2, trail=3)
        graph.spend("look", "swept", steps=0, pose=[2.0, 0.0, 0.0], heading=1.5, capture=5,
                    trail=3)
        graph.refuse("look", "already faced")
    with graph.calling("move"):
        graph.spend("look", "turned", pose=[2.0, 0.0, 0.0], heading=2.5, capture=6, trail=3)
    graph.log[0].report = "move F1 arrived walked=2.0m"
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1, graph=graph,
        live=LiveState(
            captures=6, pose_history=[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]],
        ),
    )

    steps = replay.build("episode", state).steps

    assert [step.action for step in steps[1:]] == ["move", "move"]
    walked = steps[1]
    assert walked.capture == 5 and walked.heading == 1.5
    assert walked.poses == [[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]
    assert walked.in_view == [f"node-{sequence}" for sequence in range(1, 6)]
    # A step reads the model's report alone; the engine's line never stands in for it.
    assert (walked.result, steps[2].result) == ("move F1 arrived walked=2.0m", "")
    assert (steps[2].capture, steps[2].in_view, steps[2].poses) == (6, ["node-6"], [])
    assert [(phase.verb, phase.line, phase.steps, phase.capture, phase.refused)
            for phase in walked.phases] == [
        ("move", "walked", 1, 2, ""), ("move", "swept", 0, 5, ""), ("move", "", 0, 0, "already faced"),
    ]
    assert [phase.verb for phase in steps[2].phases] == ["move"]
    record = graph.log[0]
    assert StepRecord.model_validate_json(record.model_dump_json()).phases == record.phases
    assert "phases" not in StepRecord(action="move").model_dump()

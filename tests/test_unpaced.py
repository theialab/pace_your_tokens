"""agent-unpaced: primitive steps, the current frame, one conversation and no map."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent import types
from agent.runs import batch
from agent.actions.skills import step as step_action
from agent.benchmarks import metrics
from agent.state import EpisodeState, GraphState, LiveState
from agent.actions import play_episode
from agent.state import Mission, Subtask


def _prompt(setting: types.AgentSettings) -> str:
    return play_episode.system_instructions(EpisodeState(
        dataset="HM3D-Live", house="h", seed=0, graph=GraphState(location=""),
        live=LiveState(perception=setting.perception or "detector", reveal=True), settings=setting,
        subtasks=[Subtask(episode=0, mission=Mission(instruction="bed"))],
    ))


def test_agent_graph_is_the_default_setting() -> None:
    plain = types.AgentSettings.of("agent-graph")

    assert plain == types.AgentSettings() and plain.name == "agent-graph"
    assert plain.conversation == "per_task" and plain.withheld() == []
    assert types.AgentSettings.model_validate_json(plain.model_dump_json()) == plain


def test_the_preset_steers_on_depth_in_one_conversation_with_nothing_but_the_pose() -> None:
    setting = types.AgentSettings.of("agent-unpaced")

    assert setting.steps and setting.tools == [] and setting.targets == []
    assert setting.perception == "no detector" and setting.view.frame and not setting.view.pose
    assert setting.conversation == "episode"
    assert not any((setting.view.map, setting.view.lines, setting.view.areas, setting.view.frontiers))
    assert setting.withheld() == ["reveal", "recall", "path", "notes", "detect"]


def test_its_prompt_names_step_and_the_current_frame_and_no_route_or_map() -> None:
    prompt = _prompt(types.AgentSettings.of("agent-unpaced"))

    assert "`step`" in prompt and "is the camera frame the robot took" in prompt
    assert "`move`" not in prompt and "`reveal`" not in prompt and "`path`" not in prompt
    assert "no text" in prompt and "@" not in prompt and "facing" not in prompt
    assert "at most 1 m" in prompt and "rounds to the nearest 30°" in prompt
    assert "`finish`** stops the robot where it stands and closes the task. It takes no answer" in prompt


def test_a_step_without_a_turn_or_a_walk_is_refused_by_its_schema_bounds() -> None:
    step_action.StepRequest.model_validate({"episode_id": "e", "angle": 30, "reason": "r"})
    with pytest.raises(ValidationError):
        step_action.StepRequest.model_validate(
            {"episode_id": "e", "distance": step_action.MAX_DISTANCE_M + 1, "reason": "r"})
    with pytest.raises(ValidationError):
        step_action.StepRequest.model_validate({"episode_id": "e", "angle": 181, "reason": "r"})


def test_a_task_spends_robot_actions_before_rounds() -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="h", seed=0, graph=GraphState(location=""), live=LiveState(),
        settings=types.AgentSettings.of("agent-unpaced"), max_tool_calls=None,
    )

    assert metrics.round_limit(state) == metrics.STEP_ROUNDS > metrics.MAX_ACTIONS


def test_a_batch_plays_the_preset_through_its_entry_action_on_depth() -> None:
    spec = types.BatchJobSpec(
        index=0, type="agent-unpaced",
        house=types.NewEpisode(dataset="HM3D-Live", house="h", perception="no detector"),
    )

    assert spec.type == "agent-unpaced" and spec.max_tool_calls is None
    assert batch.ENTRIES["agent-unpaced"] == "play_agent_unpaced"
    with pytest.raises(ValidationError):
        types.BatchJobSpec(
            index=0, type="agent-unpaced",
            house=types.NewEpisode(dataset="HM3D-Live", house="h", perception="detector"),
        )

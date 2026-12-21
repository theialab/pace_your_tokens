"""agent-geometric: agent-graph's map and the frames its walks take, on depth perception,
with no object, area or note."""

import numpy as np
import pytest
from a11 import status as a11_status

from agent import engine, types
from agent.runs import batch
from agent.episode import text_map
from agent.runs import planning
from agent.records import repository
from agent.actions import play_episode
from agent.actions.skills import finish as finish_action
from agent.episode import outcomes, queries, results
from agent.mapping import projection
from agent.episode.session import EpisodeSession
from agent.sim import session as live_session
from agent.state import EpisodeState, GraphState, LiveState, Mission, Subtask
from test_move import driven  # noqa: F401 -- the fixture
from test_reveal import EPISODE, detected  # noqa: F401 -- the fixture


def test_agent_geometric_reveals_archived_frames_on_depth_perception() -> None:
    setting = types.AgentSettings.of("agent-geometric")

    assert setting.perception == "no detector"
    assert setting.tools == ["reveal", "path"]
    assert setting.withheld() == ["recall", "notes", "detect"]
    assert setting.targets == ["point", "frontier"] and not setting.view.areas
    assert not setting.accepts("object") and not setting.accepts("category")
    assert types.AgentSettings.model_validate_json(setting.model_dump_json()) == setting


def test_depth_perception_detects_nothing_and_keeps_frames() -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=0, graph=GraphState(location=""),
        live=LiveState(perception="no detector", reveal=True),
    )
    detect = live_session.detector("episode", state)
    found = detect(None, np.ones((4, 6), dtype=np.float32), None, [0.0, 0.0, 0.0])

    assert detect is live_session.no_objects and queries.verifies(state)
    assert found.ids.shape == (4, 6) and not found.ids.any() and found.categories == {}
    points = np.zeros((found.ids.size, 3), dtype=np.float32)
    assert projection.instances_seen(found.ids.ravel(), points, {}, found.categories) == []


def _free_state(tasks: int = 1) -> EpisodeState:
    return EpisodeState(
        dataset="HM3D-Live", house="house", seed=0, graph=GraphState(location=""),
        live=LiveState(perception="no detector", reveal=True),
        settings=types.AgentSettings.of("agent-geometric"),
        subtasks=[Subtask(episode=0, mission=Mission(instruction="bed")) for _ in range(tasks)],
    )


@pytest.mark.parametrize("tasks", [1, 2])
def test_the_agent_geometric_prompt_names_no_object_detector_or_note(tasks) -> None:
    prompt = play_episode.system_instructions(_free_state(tasks))

    for word in ("detector", "`detect`", "object@", "object token", "`new`", "recall",
                 "A1:A2", "objects seen", "notes", "queue"):
        assert word not in prompt, word
    assert "Occupancy map" in prompt and '{"answer": ["@(-1.6,3.2)"]}' in prompt
    assert "brings back archived frames of up to four targets or camera poses" in prompt
    assert "camera pose `@(x,y) facing=θ` on your walked path" in prompt
    assert "The map and frontiers carry over" in prompt


def test_a_report_and_task_note_under_agent_geometric_list_no_objects() -> None:
    value = types.MoveResult(to="F1", kind="frontier", point="@(1.0,2.0)", facing=90)

    assert results.move(value, objects=False) == "move F1 @(1.0,2.0) facing=90"
    assert "new none" in results.move(value)

    assert text_map.with_objects("searched the hall", _free_state()) == "searched the hall"


@pytest.fixture
def geometric(driven, monkeypatch):  # noqa: F811 -- the imported fixture
    """The fixture episode on depth perception under agent-geometric."""
    def change(saved: EpisodeState) -> None:
        saved.live.perception = "no detector"
        saved.live.reveal = True
        saved.settings = types.AgentSettings.of("agent-geometric")

    repository.episodes.update(EPISODE, change)
    return driven


async def test_agent_geometric_moves_to_a_frontier_and_finishes_on_a_point(
    geometric, monkeypatch,
) -> None:
    session = EpisodeSession(EPISODE, model_views=True)

    ports = await session.call_ports("move", request={"to": "F1", "reason": "go"})
    walked = ports["report"].split("\n\n")[0]
    assert walked.startswith("move ") and "new " not in walked and "stop " not in walked

    with pytest.raises(a11_status.StatusException):
        await session.call_ports("move", request={"to": "chair", "reason": "go"})

    answered = []

    def finish(episode_id, because, answers, **_kwargs):
        answered.append(answers)
        return outcomes.FinishOutcome(episode_id=episode_id)

    monkeypatch.setattr(engine, "finish", finish)
    await session.call_ports("finish", request={"answer": ["@(1.0,-2.0)"], "reason": "there"})
    assert answered == [["@(1.0,-2.0)"]]



async def test_agent_geometric_offers_each_verb_and_finishes_on_a_point(
    geometric,
) -> None:
    session = EpisodeSession(EPISODE, model_views=True)
    definitions = {item["name"]: item for item in session.tool_definitions()}

    assert sorted(session.offered) == ["finish", "move", "path", "reveal"]
    answer = definitions["finish"]["input_schema"]["properties"]["answer"]
    assert answer["description"] == finish_action.ANSWER_POINT
    prompt = play_episode.system_instructions(engine.load_state(EPISODE))
    for word in ("detector", "`detect`", "object@", "object token", "recall", "A1:A2",
                 "notes", "`step`", "`stop`"):
        assert word not in prompt, word


def test_a_sweep_plans_agent_geometric_on_depth(monkeypatch) -> None:
    """A batch sweep launches agent-graph, agent-geometric and agent-unpaced; its
    agent-geometric runs play on depth whatever the sweep's perception, and read no
    perception service."""
    with pytest.raises(ValueError):
        types.BatchSweep(types=["agent-map"])
    planned = types.BatchSweep(types=["agent-geometric"], perception="detector")
    monkeypatch.setattr(planning, "sweep", lambda *_args: iter([
        planning.PlannedEpisode(
            dataset="HM3D-Live", house="house", dataset_seed=1, instruction="bed",
        ),
    ]))

    specs = list(batch._sweep("tag", planned, set()))

    assert [spec.house.perception for spec in specs] == ["no detector"]
    assert not batch._reads_perception(types.BatchLaunch(tag="tag", sweep=planned))
    assert batch._reads_perception(types.BatchLaunch(
        tag="tag", sweep=planned.model_copy(update={"types": ["agent-geometric", "agent-graph"]}),
    ))

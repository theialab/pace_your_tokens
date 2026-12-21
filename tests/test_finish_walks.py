"""`finish` walks to an answer naming an observed object before the task closes; a point, a
camera pose, an area answer and none close where the body stands, and `stop` never walks."""

import a11
import pytest

from agent import engine, types
from agent.records import repository
from agent.actions import play_episode
from agent.actions.skills import finish as finish_action
from agent.actions.skills import move as move_action
from agent.episode import outcomes, points
from agent.episode.session import EpisodeSession
from agent.state import GraphState
from test_move import driven  # noqa: F401 -- the fixture
from test_reveal import EPISODE, _visual_memory, _view, detected  # noqa: F401 -- the fixture

def _set(settings: types.AgentSettings) -> None:
    repository.episodes.update(EPISODE, lambda saved: setattr(saved, "settings", settings))


@pytest.fixture
def answered(driven, monkeypatch):  # noqa: F811 -- the imported fixture
    """The answers `engine.finish` received, closing nothing."""
    answers: list[list[str]] = []

    def finish(episode_id, because, answers_, **_kwargs):
        answers.append(answers_)
        return outcomes.FinishOutcome(episode_id=episode_id)

    monkeypatch.setattr(engine, "finish", finish)
    return answers


def _far_chair() -> str:
    """The token of the chair 3 m from the body, beyond the success radius."""
    state = engine.load_state(EPISODE)
    return points.resolve(state, "chair" + points.point_text(state, [1.5, 0.0, 4.5])).ref


def _point(world: list[float]) -> str:
    return points.point_text(engine.load_state(EPISODE), world)


async def test_a_finish_on_an_object_walks_to_it_first(driven, answered) -> None:  # noqa: F811
    _set(types.AgentSettings.of("agent-graph"))
    target = points.resolve(engine.load_state(EPISODE), _far_chair())

    ports = await EpisodeSession(EPISODE).call_ports("finish", request={
        "answer": [target.ref], "reason": "there",
    })

    assert driven[0][0] == "walk" and driven[0][2] == "object"
    assert answered == [[target.node_id]]
    walked, closed = ports["report"].split("\n\n")
    assert walked.startswith(f"move {target.ref} arrived") and closed == "episode finished"
    assert ports["walk"].to == target.ref
    record = engine.load_state(EPISODE).graph.log[-1]
    assert record.action == "finish" and isinstance(record.value, types.MoveResult)


async def test_a_finish_on_an_object_the_body_stands_by_walks_nowhere(
    driven, answered,  # noqa: F811
) -> None:
    """The chair beside the body, whose approach cells hold it, closes as already reached,
    spending no robot action."""
    _set(types.AgentSettings.of("agent-graph"))
    state = engine.load_state(EPISODE)
    target = points.resolve(state, "chair")

    ports = await EpisodeSession(EPISODE).call_ports("finish", request={
        "answer": ["chair"], "reason": "here",
    })

    assert driven == [] and answered == [[target.node_id]]
    assert ports["report"] == f"already at {target.ref}; nothing walked.\n\nepisode finished"
    assert ports.get("walk") is None
    after = engine.load_state(EPISODE)
    assert after.live.actions == state.live.actions and after.live.position == state.live.position


@pytest.mark.parametrize("method", ["agent-graph", "agent-geometric"])
@pytest.mark.parametrize("answer", ["@(1.0,-2.0)", "{point}", "{point} facing=90"])
async def test_a_finish_on_a_point_or_a_camera_pose_stays(
    driven, answered, monkeypatch, method, answer,  # noqa: F811
) -> None:
    """An estimated point, a frame's camera point and a camera pose, which answers as its
    point, close where the body stands."""
    _set(types.AgentSettings.of(method))
    eye = [3.52, 0.9, 1.47]
    _visual_memory(monkeypatch, {2: _view(eye, 0.0)}, {2: {"floor_index": 0}})
    point = points.point_text(engine.load_state(EPISODE), eye)
    text = answer.format(point=point)

    ports = await EpisodeSession(EPISODE).call_ports("finish", request={
        "answer": [text], "reason": "the frame showed it",
    })

    written = text.split(" ")[0]
    assert driven == [] and answered == [[points.resolve(engine.load_state(EPISODE), written).ref]]
    assert ports["report"] == "episode finished" and ports.get("walk") is None


@pytest.mark.parametrize("answer", ["A0", None])
async def test_a_finish_on_an_area_or_none_stays(driven, answered, answer) -> None:  # noqa: F811
    _set(types.AgentSettings.of("agent-graph"))

    ports = await EpisodeSession(EPISODE).call_ports("finish", request={
        "answer": [answer] if answer else [], "reason": "there",
    })

    assert driven == [] and len(answered) == 1
    assert ports["report"] == "episode finished" and ports.get("walk") is None


async def test_a_refused_walk_closes_where_the_body_stands(
    driven, answered, monkeypatch,  # noqa: F811
) -> None:
    _set(types.AgentSettings.of("agent-graph"))

    async def refused(*_args, **_kwargs):
        raise a11.Status(code=a11.StatusCode.FAILED_PRECONDITION, message="no route").to_exception()

    monkeypatch.setattr(move_action, "_walk_live", refused)

    ports = await EpisodeSession(EPISODE).call_ports("finish", request={
        "answer": [_far_chair()], "reason": "the chair",
    })

    assert len(answered) == 1
    refusal, closed = ports["report"].split("\n\n")
    assert refusal.startswith(f"walk to {_far_chair()} refused") and refusal.endswith("no route")
    assert closed == "episode finished"
    record = engine.load_state(EPISODE).graph.log[-1]
    assert record.action == "finish" and record.phases[-1].verb == "move"
    assert record.phases[-1].refused


def test_a_verb_after_a_refused_one_lands_the_call() -> None:
    graph = GraphState(location="")
    with graph.calling("finish"):
        graph.refuse("move", "no route")
        graph.spend("finish", "finish", steps=0)
    record = graph.log[-1]
    assert len(graph.log) == 1 and not record.refused
    assert [(phase.verb, phase.refused) for phase in record.phases] == [
        ("move", "no route"), ("finish", ""),
    ]


def test_finish_says_an_object_answer_walks(detected) -> None:  # noqa: F811
    settings = types.AgentSettings.of("agent-graph")
    _set(settings)

    finish = next(item for item in EpisodeSession(EPISODE).tool_definitions()
                  if item["name"] == "finish")
    prompt = play_episode.system_instructions(engine.load_state(EPISODE))

    assert finish["description"] == finish_action.walks_text(settings)
    assert "An object answer first walks the body to the object" in finish["description"]
    assert "does not move" not in finish["description"]
    assert "finish does not move the robot" not in prompt
    assert "An object answer first walks the robot up to the object" in prompt


def test_a_setting_taking_no_object_describes_finish_as_staying(detected) -> None:  # noqa: F811
    _set(types.AgentSettings.of("agent-geometric"))

    offered = next(item for item in EpisodeSession(EPISODE).tool_definitions()
                   if item["name"] == "finish")

    assert offered["description"] == finish_action.STAYS

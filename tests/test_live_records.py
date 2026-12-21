"""Episode records a runner leaves: the actions pane cards, unplaced objects."""

from __future__ import annotations

import asyncio

import a11
import pytest

from agent import engine
from agent.mapping import nav
from agent.records import repository
from agent import state as episode_state
from agent.actions import turn as model_turn
from agent.episode import outcomes, steps
from agent.sim import session
from agent.state import (
    EpisodeState, GraphState, LiveInstance, LiveState, Mission, NavStateDoc,
)


@pytest.fixture
def scratch(tmp_path, monkeypatch):
    """Point episode storage at an isolated directory."""
    from agent.sim import world

    episodes = tmp_path / "episodes"
    episodes.mkdir()
    monkeypatch.setattr(world, "EPISODES_DIR", episodes)
    monkeypatch.setattr(episode_state, "EPISODES_DIR", episodes)
    return episodes


def live_state(**live: object) -> EpisodeState:
    """Return one live state with no graph-derived navigation facts."""
    return EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=0,
        mission=Mission(instruction="find a television"),
        live=LiveState(floor_index=0, position=[0.0, 0.0, 0.0], **live),
        graph=GraphState(location=""),
    )


def create(episode_id: str, state: EpisodeState) -> None:
    """Write one test episode without projecting navigation prose."""
    repository.episodes.create(episode_id, state)


def instances() -> dict[str, LiveInstance]:
    """Two repeated objects and one target under stable instance ids."""
    return {
        "n1": LiveInstance(
            node_id="n1", category="sofa", position=[1.0, 0.0, 1.0], pixels=9,
        ),
        "n2": LiveInstance(
            node_id="n2", category="sofa", position=[3.0, 0.0, 2.0], pixels=9,
        ),
        "n3": LiveInstance(
            node_id="n3", category="television", position=[4.0, 0.0, 0.0], pixels=9,
        ),
    }


def test_a_collision_records_the_cells_ahead_of_the_body() -> None:
    state = live_state()
    grid = {"gw": 10, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.04}

    added = session.record_contact(
        state, grid, 0, [0.05, 0.0, 0.02], [0.13, 0.0, 0.02],
    )

    assert added == 2
    assert state.live.evidence.contact_cells[0] == {2, 3}
    assert session.record_contact(
        state, grid, 0, [0.05, 0.0, 0.02], [0.06, 0.0, 0.02],
    ) == 0


def test_direct_instance_id_is_a_valid_finish_answer() -> None:
    state = live_state(instances=instances())
    answer = steps._resolve_answers(state, ["n3"])
    assert [(item.kind, item.node_id, item.label) for item in answer] == [
        ("object", "n3", "television"),
    ]


def test_unplaced_objects_are_those_no_named_area_holds() -> None:
    state = live_state(instances={
        **instances(),
        "structure_wall": LiveInstance(
            node_id="structure_wall", category="wall", position=[1.0, 0.0, 1.0], pixels=9,
        ),
    }, revealed_ids={"area_1": ["n1"], "": ["n2", "n3", "structure_wall"]})

    assert nav.unplaced_objects(state) == ["sofa_2", "television_1"]


def test_nav_state_renders_unplaced_objects() -> None:
    view = NavStateDoc(
        dataset="HM3D-Live", house="house", location="", unplaced=["sofa", "television"],
    )

    text = view.render()

    assert "## seen, in no area yet\n    sofa\n    television\n" in text
    assert "## seen, in no area yet\n    sofa" in view.render(for_model=True)


async def test_report_records_gives_a_runner_look_its_own_card() -> None:
    state = live_state()
    state.graph.spend("look", "observed", because="capture the starting view")
    state.graph.spend("walk", "walked")

    async def report(parent: a11.Action) -> None:
        names = await model_turn.report_records(parent, state.graph.log, 0, ["walk"])
        assert names == ["look"]

    parent = a11.Action(a11.ActionSchema(name="parent"), handler=report)
    log = parent.get_log_node()
    chunks = []

    async def read_log() -> None:
        async for chunk in log.iter_chunks():
            chunks.append(chunk)

    parent.run()
    await asyncio.gather(parent.wait(), read_log())

    cards = {
        (chunk.metadata.get_attribute("a11-child-action"),
         chunk.metadata.get_attribute("a11-child-call-id"))
        for chunk in chunks if chunk.metadata.get_attribute("a11-child-action")
    }
    assert cards == {(b"look", b"look-1")}


async def test_a_card_reads_the_text_the_model_was_given() -> None:
    state = live_state()
    state.graph.spend("look", "noticed 1 new thing in area_13", because="look ahead")
    state.graph.log[-1].report = "rev=2 step=1 here=A13"

    async def report(parent: a11.Action) -> None:
        await model_turn.report_records(parent, state.graph.log, 0)

    parent = a11.Action(a11.ActionSchema(name="parent"), handler=report)
    log = parent.get_log_node()
    texts = []

    async def read_log() -> None:
        async for chunk in log.iter_chunks():
            value = a11.from_chunk(chunk)
            if isinstance(value, str):
                texts.append(value)

    parent.run()
    await asyncio.gather(parent.wait(), read_log())

    assert "rev=2 step=1 here=A13" in texts
    assert not any("area_13" in text for text in texts)


def test_an_episode_keeps_the_commit_it_opened_on() -> None:
    state = EpisodeState(dataset="HM3D-Live", house="h", seed=0, graph=GraphState(location=""),
                         code_commit="abc123")

    assert EpisodeState.from_json_text(state.to_json_text()).code_commit == "abc123"

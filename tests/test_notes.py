"""Notes `note` writes on areas, objects, points and frontiers, and where the
model reads them."""

import pytest
from a11 import status as a11_status

from agent import engine, types
from agent.episode import text_map
from agent.records import repository
from agent import state as models
from agent.episode import outcomes, points, recall, results
from agent.mapping import frontier
from agent.episode.session import EpisodeSession
from test_graph_queries import observed
from test_move import driven  # noqa: F401 -- the fixture
from test_reveal import EPISODE, detected  # noqa: F401 -- the fixture


def _refs(state):
    grid = points.floor_grid(state)
    chair = points.token(state, grid, state.live.instances["a"])
    spot = points.point_text(state, frontier.world_of(grid, 22))
    return chair, spot


def test_notes_set_and_clear_an_object_a_point_and_a_frontier(observed):
    chair, spot = _refs(engine.load_state("query-test"))
    logged = len(engine.load_state("query-test").graph.log)

    lines = engine.note("query-test", {
        chair: "wooden, \"not\" the goal", spot: "come back", "F1": "a bathroom",
    }, "looked")

    assert lines == [f"{chair} \"wooden, 'not' the goal\"", f'{spot} "come back"',
                     'F1 "a bathroom"']
    graph = engine.load_state("query-test").graph
    assert graph.object_notes["a"].note == "wooden, 'not' the goal"
    assert graph.frontier_notes["raw/1"].reason == "looked"
    assert [(mark.floor_index, mark.note) for mark in graph.point_notes] == [(0, "come back")]
    assert graph.steps == 0 and len(graph.log) == logged

    engine.note("query-test", {spot: "checked"}, "again")
    assert [mark.note for mark in engine.load_state("query-test").graph.point_notes] == [
        "checked",
    ]
    assert engine.note("query-test", {chair: "", spot: "", "F1": "", "F9": "x"}, "done") == [
        f"cleared note for {chair}", f"cleared note for {spot}", "cleared note for F1",
        "note skipped: F9 names no open frontier",
    ]
    graph = engine.load_state("query-test").graph
    assert not graph.object_notes and not graph.point_notes and not graph.frontier_notes


def test_a_note_lands_on_a_finished_episode(observed):
    chair, _ = _refs(engine.load_state("query-test"))
    repository.episodes.update(
        "query-test", lambda state: setattr(state, "finished", True), revise=False,
    )

    lines = engine.note("query-test", {chair: "the goal"}, "after finish")

    assert lines == [f'{chair} "the goal"']
    assert engine.load_state("query-test").graph.object_notes["a"].note == "the goal"


def test_a_note_refuses_a_kind_the_setting_does_not_accept(observed):
    repository.episodes.update("query-test", lambda saved: setattr(
        saved, "settings", models.AgentSettings(targets=["object", "area"])))
    _chair, spot = _refs(engine.load_state("query-test"))

    lines = engine.note("query-test", {spot: "come back", "F1": "hall"}, "looked")

    assert lines == [
        f"note refused: {spot} names a point @(x,y); agent-graph takes an object, an area A<n>",
        "note refused: F1 names a frontier F<n>; agent-graph takes an object, an area A<n>",
    ]
    graph = engine.load_state("query-test").graph
    assert not graph.point_notes and not graph.frontier_notes


async def test_a_setting_without_notes_withholds_the_field_and_refuses_notes(observed):
    repository.episodes.update("query-test", lambda saved: setattr(
        saved, "settings", models.AgentSettings(tools=["reveal", "recall", "path", "detect"])))
    session = EpisodeSession("query-test", model_views=True)

    assert "note" not in session.offered
    for definition in session.tool_definitions():
        assert "notes" not in definition["input_schema"].get("properties", {})
    with pytest.raises(a11_status.StatusException, match="agent-graph takes no notes"):
        engine.note("query-test", {"F1": "x"}, "done")
    assert not engine.load_state("query-test").graph.frontier_notes


async def test_a_note_writes_its_notes_and_one_zero_step_record(observed):
    chair, _spot = _refs(engine.load_state("query-test"))
    session = EpisodeSession("query-test", model_views=True)
    steps = engine.load_state("query-test").graph.steps

    ports = await session.call_ports("note", request={
        "notes": {chair: "too small", "A9": "hall"}, "reason": "look again",
    })

    assert ports["report"].splitlines() == [
        f'{chair} "too small"', "note skipped: 'A9' is not an observed area",
    ]
    graph = engine.load_state("query-test").graph
    assert [note.note for note in graph.object_notes.values()] == ["too small"]
    assert graph.log[-1].action == "note" and graph.log[-1].report == ports["report"]
    assert graph.steps == steps


async def test_only_separate_tools_offer_note_and_move_and_finish_take_no_notes(observed):
    def offered(settings):
        repository.episodes.update("query-test", lambda saved: setattr(saved, "settings", settings))
        session = EpisodeSession("query-test", model_views=True)
        return {definition["name"]: definition["input_schema"].get("properties", {})
                for definition in session.tool_definitions()}

    tools = offered(models.AgentSettings.of("agent-graph"))
    assert "notes" in tools["note"]
    assert "notes" not in tools["move"] and "notes" not in tools["finish"]
    assert "note" not in offered(models.AgentSettings.of("agent-unpaced"))


async def test_a_note_before_finish_is_in_the_task_note_object_list(observed, monkeypatch):
    chair, spot = _refs(engine.load_state("query-test"))
    session = EpisodeSession("query-test", model_views=True)
    task_notes = []

    def finish(episode_id, because, answers, **_kwargs):
        task_notes.append(text_map.with_objects("searched A0", engine.load_state(episode_id)))
        return outcomes.FinishOutcome(episode_id=episode_id)

    monkeypatch.setattr(engine, "finish", finish)

    await session.call_ports("note", request={
        "notes": {chair: "ruled out", spot: "come back"}, "reason": "not here",
    })
    await session.call_ports("finish", request={"reason": "not here"})

    (task_note,) = task_notes
    assert f'{chair} "ruled out"' in task_note and f'notes:\n{spot} "come back"' in task_note


def test_notes_render_where_objects_marks_and_frontiers_are_listed(observed):
    chair, spot = _refs(engine.load_state("query-test"))
    engine.note("query-test", {chair: "ruled out", spot: "come back", "F1": "a bathroom"}, "x")
    state = engine.load_state("query-test")

    assert f'{chair} "ruled out"' in text_map.object_lines(state)[0]
    task_note = text_map.with_objects("note", state)
    assert task_note.endswith(f'notes:\n{spot} "come back"')
    text, shown = text_map.round_text(state, types.RoundView())
    frontiers = shown.frontiers
    assert spot not in text
    assert frontiers[0].startswith("F1@") and '"a bathroom"' in frontiers[0]

    stop = [chair, points.token(state, points.floor_grid(state), state.live.instances["b"])]
    value = types.MoveResult(point=spot, facing=0, stop=stop,
                             object_notes=results.object_notes(state, stop))
    assert value.object_notes == {chair: "ruled out"}
    assert f'stop {chair} "ruled out", {stop[1]}' in results.move(value)

    area = recall.recall(state, ["A0"], 1.0).entries[0].lines
    assert f' {chair} "ruled out"' in area
    assert any(line.startswith("frontiers F1@") and '"a bathroom"' in line for line in area)
    assert area[-1] == f'notes {spot} "come back"'


def test_notes_survive_a_json_round_trip(observed):
    chair, spot = _refs(engine.load_state("query-test"))
    engine.note("query-test", {chair: "ruled out", spot: "come back", "F1": "hall"}, "seen")
    saved = engine.load_state("query-test")

    restored = models.EpisodeState.from_json_text(saved.to_json_text())
    assert restored.graph.object_notes == saved.graph.object_notes
    assert restored.graph.point_notes == saved.graph.point_notes
    assert restored.graph.frontier_notes == saved.graph.frontier_notes
    assert restored.to_json_text() == saved.to_json_text()



def test_a_call_records_its_notes_as_a_phase_of_its_record() -> None:
    graph = models.GraphState(location="room")
    with graph.calling("step"):
        graph.mark("note")
        graph.spend("walk", "walked")
        graph.mark("note")

    assert [phase.verb for phase in graph.log[-1].phases] == ["note", "move", "note"]
    assert graph.call is None


def test_a_note_call_takes_at_most_eight_notes():
    from agent.actions.skills.note import NoteRequest

    NoteRequest(episode_id="e", notes={str(index): "x" for index in range(8)})
    with pytest.raises(ValueError):
        NoteRequest(episode_id="e", notes={str(index): "x" for index in range(9)})

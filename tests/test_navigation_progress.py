"""Verify route feedback across observations, turns, and archived state."""

import pytest

from agent.mapping import nav
from agent.state import (
    EpisodeState, GraphState, Frontier, LiveState, NavigationProgress,
)


@pytest.fixture
def searching(monkeypatch):
    return EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(
            location="start", visited_rooms={"start", "remote"},
            visit_order=["start", "remote"], traversed_edges={("start", "remote")},
        ),
        live=LiveState(openings={"remote": [Frontier(id="remote/2")]}),
    )


def spend(state, action, **fields):
    state.graph.spend(action, "", progress=NavigationProgress(action=action, **fields))


@pytest.mark.parametrize("status", ["observation_required", "floor_boundary", "blocked", "arrived"])
def test_look_retains_distant_route_and_fresh_observation(searching, status):
    spend(searching, "walk", destination="A1/2", status=status,
          remaining_metres=12.5, observation_required=True)
    spend(searching, "look", new_instances=2, new_surveyed_cells=30)
    before = searching.to_json_text()

    view = nav.project(searching)

    assert view.progress.destination == "A1/2"
    assert view.progress.status == status
    assert view.progress.remaining_metres == 12.5
    assert view.progress.action == "look"
    assert view.progress.new_instances == 2
    assert not view.progress.observation_required
    assert searching.to_json_text() == before
    restored = EpisodeState.from_json_text(before)
    assert nav.project(restored) == view
    restored.graph.log = restored.graph.log[:1]
    assert nav.project(restored).progress.observation_required


def test_guesses_and_refusals_retain_route(searching):
    spend(searching, "walk", destination="A1/2", status="observation_required",
          observation_required=True, remaining_metres=8)
    searching.graph.refuse("walk", "look required", "continue")
    searching.graph.spend("guess", "")
    assert nav.project(searching).progress.destination == "A1/2"
    assert nav.project(searching).progress.status == "observation_required"
    assert nav.project(searching).progress.observation_required
    spend(searching, "look", new_instances=0)
    assert nav.project(searching).progress.remaining_metres == 8


def test_new_translation_replaces_old_route(searching):
    spend(searching, "walk", destination="A1/2", status="observation_required", remaining_metres=8)
    spend(searching, "walk", destination="A0", status="arrived", remaining_metres=0)
    spend(searching, "look", new_instances=0)
    progress = nav.project(searching).progress
    assert progress.destination == "A0"
    assert progress.remaining_metres == 0


@pytest.mark.parametrize("change", ["removed", "walked"])
def test_unavailable_frontier_clears_remaining_distance(searching, change):
    spend(searching, "walk", destination="A1/2", status="observation_required", remaining_metres=8)
    spend(searching, "look", new_instances=1)
    if change == "removed":
        searching.live.openings.clear()
    else:
        searching.live.openings["remote"][0].walked = True
    progress = nav.project(searching).progress
    assert progress.destination == "A1/2"
    assert progress.status == "destination_unavailable"
    assert progress.remaining_metres is None


def test_first_look_has_no_route(searching):
    spend(searching, "look", new_instances=1)
    assert nav.project(searching).progress.destination is None


def test_reroutes_survive_a_round_trip_and_stay_out_of_a_plain_walk():
    progress = NavigationProgress(action="walk", destination="A0:F1", status="arrived", reroutes=2)

    assert NavigationProgress.model_validate_json(progress.model_dump_json()) == progress
    assert "reroutes" not in NavigationProgress(action="walk").model_dump()

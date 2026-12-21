"""Routes across a surveyed floor with a frontier at each corner."""

import pytest

from agent import engine
from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent.episode import queries
from agent import state as models
from agent.records.repository import EpisodeRepository


@pytest.fixture
def four_frontiers(monkeypatch, tmp_path):
    """A 7 by 5 m surveyed floor with a frontier at each corner and the body at its centre."""
    grid = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)
    cells = set(range(35))
    corners = {1: 0, 2: 6, 3: 28, 4: 34}
    state = models.EpisodeState(
        dataset="HM3D-Live", house="reserve-test", seed=1,
        graph=models.GraphState(location="raw", visited_rooms={"raw"}, visit_order=["raw"]),
        live=models.LiveState(
            floor_index=0, position=[3.5, 0.0, 2.5], rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=models.SurveyEvidence(floor_cells={0: cells}),
            areas={0: [models.LiveArea(
                id="raw", core=[17], cells=sorted(cells), position=[3.5, 0.0, 2.5],
            )]},
            openings={"raw": [
                models.Frontier(
                    id=f"raw/{number}", cells=[cell],
                    position=[cell % 7 + 0.5, 0.0, cell // 7 + 0.5],
                )
                for number, cell in corners.items()
            ]},
        ),
    )
    monkeypatch.setattr(world, "house_index", lambda *_: {
        "live": True, "rooms": {}, "nodes": {}, "edges": [], "live_map_grids": [grid],
    })
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create("reserve-test", state)
    return state


def test_a_boundary_under_furniture_mid_seam_stops_at_the_nearest_standable_seam_cell(
    four_frontiers,
) -> None:
    def split(state):
        state.live.areas[0] = [
            models.LiveArea(id="raw", core=[16], cells=[c for c in range(35) if c % 7 < 4]),
            models.LiveArea(id="east", core=[19], cells=[c for c in range(35) if c % 7 >= 4]),
        ]
        state.live.evidence.nav_wall_cells = {0: {17}}
        state.graph.visit_order.append("east")
    repository.episodes.update("reserve-test", split)
    state = engine.load_state("reserve-test")
    near, far = nav.room_display_id(state, "raw"), nav.room_display_id(state, "east")

    route = queries.VisiblePaths(state).route(f"{near}:{far}")

    assert route.status == "reachable"
    assert route.points[-1][0] == 3.5 and route.points[-1][2] in {1.5, 3.5}


def test_a_boundary_reference_stops_mid_seam_facing_the_far_area(four_frontiers) -> None:
    import math
    from agent.mapping import nav
    from agent.episode import queries

    def split(state):
        state.live.areas[0] = [
            models.LiveArea(id="raw", core=[16], cells=[c for c in range(35) if c % 7 < 4]),
            models.LiveArea(id="east", core=[19], cells=[c for c in range(35) if c % 7 >= 4]),
        ]
        state.graph.visit_order.append("east")
    repository.episodes.update("reserve-test", split)
    state = engine.load_state("reserve-test")
    near, far = nav.room_display_id(state, "raw"), nav.room_display_id(state, "east")

    route = queries.VisiblePaths(state).route(f"{near}:{far}")

    assert route.status == "reachable"
    assert route.points[-1][0] == 3.5 and route.points[-1][2] == 2.5
    assert math.isclose(route.heading, math.pi / 2)
    assert queries.VisiblePaths(state).route(f"{near}~{far}").points == route.points
    token = nav.reference_token(f"{near}:{far}")
    assert queries.VisiblePaths(state).route(token).points == route.points

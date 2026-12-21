"""A live episode's areas: the spawn area's display id and the frontiers a look reaches."""

from __future__ import annotations

import pytest

from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent import state as models
from agent.records.repository import EpisodeRepository

GRID = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)


@pytest.fixture
def area(monkeypatch, tmp_path):
    cells = list(range(35))
    state = models.EpisodeState(
        dataset="HM3D-Live", house="area-test", seed=1,
        graph=models.GraphState(location="raw", visited_rooms={"raw"}, visit_order=["raw"]),
        live=models.LiveState(
            floor_index=0, position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=models.SurveyEvidence(floor_cells={0: set(cells)}),
            areas={0: [models.LiveArea(id="raw", core=[8], cells=cells)]},
        ),
    )
    monkeypatch.setattr(world, "house_index", lambda *_: {
        "live": True, "rooms": {}, "nodes": {}, "edges": [], "live_map_grids": [GRID],
    })
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create("area-test", state)
    return state


BIG = dict(gw=140, gh=60, min_x=0.0, min_z=0.0, voxel_m=0.04, floor_y=0.0)


def _block(row0: int, row1: int, col0: int, col1: int) -> set[int]:
    return {row * 140 + col for row in range(row0, row1) for col in range(col0, col1)}


def _ring(cells: set[int]) -> set[int]:
    ring = set()
    for cell in cells:
        row, col = divmod(cell, 140)
        for d_row in (-1, 0, 1):
            for d_col in (-1, 0, 1):
                near = (row + d_row) * 140 + col + d_col
                if 0 <= row + d_row < 60 and 0 <= col + d_col < 140 and near not in cells:
                    ring.add(near)
    return ring


def _survey(monkeypatch, start_on_floor: bool):
    from agent.episode import moves
    from agent.mapping import projection
    from agent.sim import session

    monkeypatch.setattr(world, "live_map_grids", lambda *_: [BIG])
    body = [1.2, 0.0, 1.2]
    state = models.EpisodeState(
        dataset="HM3D-Live", house="spawn-test", seed=1,
        graph=models.GraphState(location=""),
        live=models.LiveState(floor_index=0, position=body, rotation=[0.0, 0.0, 0.0, 1.0]),
    )
    room_floor = _block(5, 55, 5, 135)
    divider = _block(5, 25, 69, 71) | _block(45, 55, 69, 71)
    glimpse = _block(5, 55, 5, 55) if start_on_floor else _block(5, 55, 85, 135)
    surveys = [
        (glimpse, set()),
        (room_floor - divider, _ring(room_floor) | divider),
    ]
    shown = []
    for floor, walls in surveys:
        capture = projection.Capture(
            position=body, heading=0.0, floor_index=0,
            floor_cells=sorted(floor), wall_cells=sorted(walls),
        )
        state = session.absorb("spawn-test", state, capture, BIG)
        moves.settle(state, session.area_at(state, 0, body))
        view = nav.project(state)
        shown.append((view.location, [room.display_id for room in view.rooms]))
    return state, shown


@pytest.mark.parametrize("start_on_floor", [True, False])
def test_the_body_spawns_in_area_0_and_area_0_stays_its_area(monkeypatch, start_on_floor):
    state, shown = _survey(monkeypatch, start_on_floor)

    assert [location for location, _areas in shown] == ["A0", "A0"]
    assert all(areas[0] == "A0" for _location, areas in shown)
    assert nav.room_display_id(state, state.graph.location) == "A0"
    assert nav.project(state).location == "A0"


STEP = dict(gw=40, gh=30, min_x=0.0, min_z=0.0, voxel_m=0.04, floor_y=0.0)


@pytest.mark.parametrize("seen", [True, False])
def test_a_walked_pocket_is_passable_only_where_every_cell_was_seen_across(monkeypatch, seen):
    from agent.sim import session

    strip = {row * 40 + col for row in range(13, 16) for col in range(10, 30)}
    walls = {row * 40 + col for row in range(13, 16) for col in (*range(10), *range(30, 40))}
    floor = set(range(40 * 30)) - strip - walls
    sight = strip if seen else strip - {13 * 40 + 10}
    state = models.EpisodeState(
        dataset="HM3D-Live", house="step-test", seed=1,
        graph=models.GraphState(location="raw", visited_rooms={"raw"}, visit_order=["raw"]),
        live=models.LiveState(
            floor_index=0,
            evidence=models.SurveyEvidence(
                floor_cells={0: floor}, wall_cells={0: walls}, sight_cells={0: sight},
            ),
            pose_history=[[0.82, 0.0, 0.22], [0.82, 0.0, 1.02]],
        ),
    )
    monkeypatch.setattr(world, "live_map_grids", lambda *_: [STEP])
    assert session.walked_sight_cells(state, STEP, 0) == (strip if seen else set())

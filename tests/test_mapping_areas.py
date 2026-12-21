"""Segment a floor into areas, and keep the model's corrections across re-segmentation."""

from __future__ import annotations

import numpy as np
import pytest
import a11

from agent.mapping import nav, areas, projection
from agent.sim import session
from agent.state import (
    EpisodeState,
    GraphState,
    LiveArea,
    LiveInstance,
    LiveState,
    SurveyEvidence,
)

VOXEL = 0.04
GW, GH = 140, 60
GRID = {"gw": GW, "gh": GH, "min_x": 0.0, "min_z": 0.0, "voxel_m": VOXEL, "floor_y": 0.0}


def _cells(row0: int, row1: int, col0: int, col1: int) -> set[int]:
    return {row * GW + col for row in range(row0, row1) for col in range(col0, col1)}


#: Two 2 m rooms joined by a 0.8 m doorway, at the raster a live grid is baked at.
LEFT = _cells(5, 55, 5, 55)
RIGHT = _cells(5, 55, 85, 135)
DOORWAY = _cells(25, 45, 55, 85)
FLOOR = LEFT | RIGHT | DOORWAY


def _wall_ring(cells: set[int]) -> set[int]:
    """One observed wall cell around every exposed side of ``cells``."""
    wall = set()
    for cell in cells:
        row, col = divmod(cell, GW)
        for d_row in (-1, 0, 1):
            for d_col in (-1, 0, 1):
                if d_row == d_col == 0:
                    continue
                near_row, near_col = row + d_row, col + d_col
                near = near_row * GW + near_col
                if 0 <= near_row < GH and 0 <= near_col < GW and near not in cells:
                    wall.add(near)
    return wall


def _depth_points(cells: set[int], height: float) -> np.ndarray:
    return np.array([
        [(cell % GW + 0.5) * VOXEL, height, (cell // GW + 0.5) * VOXEL]
        for cell in cells
    ], dtype=np.float32)


def test_sensor_floor_merges_and_sensor_walls_split() -> None:
    room_floor = _cells(5, 55, 5, 135)
    divider = _cells(5, 25, 69, 71) | _cells(45, 55, 69, 71)
    floor_points = _depth_points(room_floor - divider, 0.0)
    wall_points = _depth_points(divider, 0.5)

    observed_floor = set(projection.floor_cells(GRID, floor_points))
    drawn, _obstructing = projection.blocked_cells(
        GRID, wall_points, np.ones(len(wall_points), dtype=bool),
    )
    split = areas.segment(GRID, 0, observed_floor, set(drawn))
    merged = areas.segment(
        GRID, 0, set(projection.floor_cells(GRID, _depth_points(room_floor, 0.0))), set(),
    )

    assert len(split) == 2
    assert len(merged) == 1


def test_floor_split_by_unsurveyed_cells_forms_two_areas() -> None:
    floor = LEFT | RIGHT

    assert len(areas.segment(GRID, 0, floor, set())) == 2


def test_resegmentation_rehomes_a_window_with_its_wall(monkeypatch) -> None:
    left = areas.segment(GRID, 0, LEFT, set())[0]
    right = areas.segment(GRID, 0, RIGHT, set())[0]
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(
            location=left.id, visited_rooms={left.id, right.id},
            visit_order=[left.id, right.id],
        ),
        live=LiveState(
            floor_index=0, position=[1.0, 0.0, 1.0],
            areas={0: [left, right]},
            evidence=SurveyEvidence(
                floor_cells={0: FLOOR}, wall_cells={0: set(right.core)},
            ),
            instances={
                "wall": LiveInstance(
                    node_id="wall", category="wall", surface_kind="wall", room=right.id,
                    pixels=100,
                ),
                "window": LiveInstance(
                    node_id="window", category="window", room=right.id, pixels=100,
                    supporter="wall",
                ),
            },
            revealed_ids={right.id: ["wall", "window"]},
        ),
    )

    found = session.resegment(state, GRID, 0)

    assert len(found) == 1
    survivor = found[0].id
    assert state.live.instances["wall"].room == survivor
    assert state.live.instances["window"].room == survivor
    assert state.live.instances["window"].supporter == "wall"
    assert state.live.revealed_ids == {survivor: ["wall", "window"]}
    assert state.graph.visited_rooms == {survivor}

    roots = nav._live_nodes(state, survivor)
    assert [(root.label, [child.label for child in root.children]) for root in roots] == [
        ("wall_1", ["window_1"]),
    ]


def test_unknown_bottleneck_does_not_cut_a_connected_survey() -> None:
    found = areas.segment(GRID, 0, FLOOR, set())

    assert len(found) == 1
    assert set(found[0].cells) == FLOOR


def test_enclosed_areas_cover_the_floor_inside_the_outer_walls() -> None:
    found = areas.segment(GRID, 0, FLOOR, _wall_ring(FLOOR))

    assert len(found) == 2
    assert set().union(*(area.cells for area in found)) == FLOOR


def test_an_observed_doorway_keeps_enclosed_rooms_separate() -> None:
    room_floor = _cells(5, 55, 5, 135)
    divider = _cells(5, 25, 69, 71) | _cells(45, 55, 69, 71)
    floor = room_floor - divider
    walls = _wall_ring(room_floor) | divider

    found = areas.segment(GRID, 0, floor, walls)

    assert len(found) == 2
    holding = areas.index(found)
    assert holding[30 * GW + 30] != holding[30 * GW + 110]


def test_one_observed_jamb_does_not_force_a_voronoi_split() -> None:
    room_floor = _cells(5, 55, 5, 135)
    jamb = _cells(5, 25, 69, 71)
    floor = room_floor - jamb

    found = areas.segment(GRID, 0, floor, jamb)

    assert len(found) == 1
    assert set(found[0].cells) == floor


def test_an_area_keeps_its_id_as_the_survey_grows_around_it() -> None:
    before = areas.segment(GRID, 0, FLOOR, set())

    after = areas.segment(GRID, 0, FLOOR | _cells(5, 55, 135, 139), set(), known=before)

    assert sorted(area.id for area in after) == sorted(area.id for area in before)


def test_an_area_keeps_the_id_with_the_greatest_core_overlap() -> None:
    core = sorted(LEFT)[:200]
    before = [
        LiveArea(id="sliver", core=core[:1]),
        LiveArea(id="room", core=core[1:]),
    ]

    found = areas._identify(GRID, 0, [core], [core], before, set(core), "area_")

    assert [area.id for area in found] == ["room"]


def _regions(*parts: set[int]) -> tuple[list[list[int]], list[list[int]]]:
    """``_identify``'s cores and held cells for regions ``parts``, in segment's order."""
    held = sorted((sorted(cells) for cells in parts), key=lambda cells: cells[0])
    return [[cells[len(cells) // 2]] for cells in held], held


def _ids(found: list[LiveArea | None], cells: set[int]) -> str:
    return next(area.id for area in found if area and set(area.cells) == cells)


def test_a_split_keeps_the_id_on_the_part_holding_most_of_the_area() -> None:
    room = LiveArea(id="room", core=[sorted(LEFT)[0]], cells=sorted(LEFT))
    big, small = _cells(5, 40, 5, 55), _cells(40, 55, 5, 55)

    cores, held = _regions(small, big)
    found = areas._identify(GRID, 0, cores, held, [room], big | small, "area_")

    assert _ids(found, big) == "room"
    assert _ids(found, small) not in {"room", ""}


def test_a_merge_keeps_the_id_of_the_larger_overlap() -> None:
    left = LiveArea(id="left", core=[sorted(LEFT)[0]], cells=sorted(_cells(5, 55, 5, 25)))
    right = LiveArea(id="right", core=[sorted(RIGHT)[0]], cells=sorted(_cells(5, 55, 25, 55)))

    cores, held = _regions(LEFT)
    found = areas._identify(GRID, 0, cores, held, [left, right], LEFT, "area_")

    assert [area.id for area in found] == ["right"]


def test_an_area_merged_into_a_larger_one_passes_no_id_to_its_remnant() -> None:
    room = LiveArea(id="room", core=[sorted(LEFT)[0]], cells=sorted(LEFT))
    nook = LiveArea(id="nook", core=[sorted(RIGHT)[0]], cells=sorted(_cells(5, 55, 85, 105)))
    merged, remnant = LEFT | _cells(5, 55, 85, 100), _cells(5, 55, 100, 105)

    cores, held = _regions(merged, remnant)
    found = areas._identify(GRID, 0, cores, held, [room, nook], merged | remnant, "area_")

    assert _ids(found, merged) == "room"
    assert _ids(found, remnant) not in {"room", "nook"}


def test_a_new_region_under_the_body_leaves_the_old_room_its_id() -> None:
    before = areas.segment(GRID, 0, LEFT, _wall_ring(LEFT) - DOORWAY)
    room = before[0].id
    right = areas._centroid(GRID, sorted(RIGHT))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location=room, visited_rooms={room}, visit_order=[room]),
        live=LiveState(
            floor_index=0, position=right, areas={0: before},
            evidence=SurveyEvidence(floor_cells={0: FLOOR}, wall_cells={0: _wall_ring(FLOOR)}),
        ),
    )

    found = session.resegment(state, GRID, 0)

    assert len(found) == 2
    assert next(area for area in found if LEFT & set(area.cells)).id == room
    assert next(area for area in found if RIGHT & set(area.cells)).id != room


def test_a_retained_core_keeps_its_id_beside_a_new_area() -> None:
    before = areas.segment(GRID, 0, LEFT, set())
    floor = _cells(5, 55, 5, 135)

    after = areas.segment(GRID, 0, floor, set(), known=before)

    assert before[0].id in {area.id for area in after}
    assert set().union(*(area.cells for area in after)) == floor


def test_prior_cores_do_not_force_a_voronoi_split() -> None:
    floor = _cells(5, 55, 5, 135)
    halves = [
        LiveArea(id="area_left", core=sorted(_cells(20, 40, 20, 40)), cells=[]),
        LiveArea(id="area_right", core=sorted(_cells(20, 40, 100, 120)), cells=[]),
    ]
    assert len(areas.segment(GRID, 0, floor, set(), known=halves)) == 1

    merged = areas.segment(GRID, 0, floor, set(), known=halves)

    assert len(merged) == 1
    assert merged[0].id in {"area_left", "area_right"}
    assert set(merged[0].cells) == floor
    assert len(areas.segment(GRID, 0, floor, set(), known=merged)) == 1


def test_merge_keeps_rooms_joined_by_a_doorway_apart() -> None:
    found = areas.segment(GRID, 0, FLOOR, _wall_ring(FLOOR))

    assert len(found) == 2


def test_live_expanding_room_merges_prior_areas_and_preserves_evidence() -> None:
    before = areas.segment(GRID, 0, LEFT | RIGHT, set())
    current, other = before
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(
            location=current.id, visited_rooms={current.id, other.id},
            visit_order=[current.id, other.id],
        ),
        live=LiveState(
            floor_index=0, position=current.position,
            areas={0: before},
            evidence=SurveyEvidence(floor_cells={0: _cells(5, 55, 5, 135)}),
            instances={
                "chair": LiveInstance(
                    node_id="chair", category="chair", room=other.id, pixels=100,
                ),
            },
            revealed_ids={other.id: ["chair"]},
        ),
    )

    found = session.resegment(state, GRID, 0)

    assert len(found) == 1
    assert found[0].id == current.id
    assert set(found[0].cells) == _cells(5, 55, 5, 135)
    assert state.live.instances["chair"].room == current.id
    assert state.live.revealed_ids == {current.id: ["chair"]}
    assert state.graph.visited_rooms == {current.id}
    state.live.areas[0] = found
    assert len(session.resegment(state, GRID, 0)) == 1


def test_live_bottleneck_merge_keeps_doorway_rooms_separate() -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area_0"),
        live=LiveState(evidence=SurveyEvidence(
            floor_cells={0: FLOOR}, wall_cells={0: _wall_ring(FLOOR)},
        )),
    )

    assert len(session.resegment(state, GRID, 0)) == 2


def test_a_tiny_unassigned_patch_does_not_retain_a_prior_core() -> None:
    closet = _cells(5, 15, 85, 95)
    before = areas.segment(GRID, 0, LEFT, set()) + [
        LiveArea(id="area_closet", core=sorted(closet), cells=sorted(closet)),
    ]

    found = areas.segment(
        GRID, 0, LEFT | closet, _wall_ring(LEFT) | _wall_ring(closet), known=before,
    )

    assert [area.id for area in found] == [before[0].id]
    assert not closet & set(found[0].cells)


def test_a_wall_inside_the_floor_keeps_two_areas_apart() -> None:
    # Observed wall cells are excluded from the domain, so a core cannot cross one.
    wall = _cells(25, 45, 69, 71)

    found = areas.segment(GRID, 0, FLOOR, wall)

    assert len(found) == 2


def test_non_wall_obstacles_stay_inside_the_areas() -> None:
    before = areas.segment(GRID, 0, LEFT, set()) + areas.segment(GRID, 0, RIGHT, set())
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(
            location=before[0].id,
            visited_rooms={before[0].id},
            visit_order=[area.id for area in before],
        ),
        live=LiveState(
            areas={0: before},
            evidence=SurveyEvidence(
                floor_cells={0: FLOOR}, nav_wall_cells={0: DOORWAY},
                wall_cells={0: _wall_ring(FLOOR)},
            ),
        ),
    )

    found = session.resegment(state, GRID, 0)

    assert sorted(area.id for area in found) == sorted(area.id for area in before)
    assert DOORWAY <= set().union(*(area.cells for area in found))


def test_a_corridor_too_narrow_to_erode_is_still_one_area() -> None:
    # A component is read at the round it last survived, so a strip that erodes away in one
    # round is kept whole rather than dropped.
    corridor = _cells(30, 34, 5, 135)

    found = areas.segment(GRID, 0, corridor, set())

    assert len(found) == 1
    assert set(found[0].cells) == corridor


def test_an_empty_survey_names_no_area() -> None:
    assert areas.segment(GRID, 0, set(), set()) == []


def test_an_area_carries_its_own_cells_and_a_centroid() -> None:
    found = areas.segment(GRID, 0, FLOOR, set())

    for area in found:
        assert isinstance(area, LiveArea)
        assert area.cells and area.core
        assert len(area.position) == 3
        assert area.floor_index == 0


def test_voronoi_is_deterministic_and_ignores_out_of_grid_evidence() -> None:
    first = areas.segment(GRID, 0, FLOOR, set())
    second = areas.segment(GRID, 0, FLOOR | {-1, GW * GH}, set())
    assert first == second


def test_empty_support_does_not_load_a_native_dependency(monkeypatch) -> None:
    def unavailable(_path):
        raise AssertionError("empty evidence loads no library")

    monkeypatch.setattr(areas, "_library", unavailable)
    assert areas.segment(GRID, 0, LEFT, LEFT) == []


def test_missing_native_library_reports_a_precondition(tmp_path) -> None:
    with pytest.raises(Exception, match="IPA Voronoi is unavailable") as caught:
        areas._library(str(tmp_path / "missing.so"))
    assert caught.value.status.code == a11.StatusCode.FAILED_PRECONDITION


def test_voronoi_anchors_belong_to_measured_regions() -> None:
    found = areas.segment(GRID, 3, FLOOR, _wall_ring(FLOOR))
    assert found
    assert all(len(area.core) == 1 and set(area.core) <= set(area.cells) <= FLOOR
               and area.floor_index == 3 for area in found)


def test_previous_geometry_does_not_constrain_native_regions() -> None:
    fresh = areas.segment(GRID, 0, FLOOR, set())
    prior = [LiveArea(id="prior", core=sorted(FLOOR), cells=sorted(FLOOR))]
    updated = areas.segment(GRID, 0, FLOOR, set(), known=prior)
    assert sorted(area.cells for area in fresh) == sorted(area.cells for area in updated)
    assert "prior" in {area.id for area in updated}


def test_one_wall_generator_leaves_a_frontier_cut_unconfirmed() -> None:
    walls = {cell for cell in _wall_ring(FLOOR) if cell // GW < 25}
    found = areas.segment(GRID, 0, FLOOR, walls)
    assert len(found) == 1
    assert set(found[0].cells) == FLOOR


def test_segmentation_skips_unchanged_input_after_state_roundtrip(monkeypatch) -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area_0"),
        live=LiveState(evidence=SurveyEvidence(floor_cells={0: FLOOR})),
    )
    state.live.areas[0] = session.resegment(state, GRID, 0)
    state = EpisodeState.model_validate_json(state.model_dump_json())
    original = areas.segment
    calls = []

    def segment(*args, **kwargs):
        calls.append(args)
        return original(*args, **kwargs)

    monkeypatch.setattr(areas, "segment", segment)
    assert session.resegment(state, GRID, 0) == state.live.areas[0]
    assert not calls
    state.live.evidence.wall_cells[0] = _wall_ring(FLOOR)
    state.live.areas[0] = session.resegment(state, GRID, 0)
    assert len(calls) == 1
    assert len(state.live.areas[0]) == 2
    state.live.evidence.floor_cells[0].add(0)
    session.resegment(state, GRID, 0)
    assert len(calls) == 2

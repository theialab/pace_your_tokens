"""Hold the fog-of-war projection against its own renderer and parser."""

from __future__ import annotations


import math

import pytest
import numpy as np

from agent.mapping import nav
from agent import state as episode_state
from agent.state import EpisodeState
from agent.mapping import projection
from agent.sim import sim
from agent.mapping.floor_paths import pose_connector


def test_floor_view_keeps_measured_cells_inside_the_camera_cone() -> None:
    grid = {
        "gw": 5, "gh": 5, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }
    points = np.array([
        [2.5, 0.0, 0.5],
        [4.5, 0.0, 4.5],
    ], dtype=np.float32)

    cells = projection.floor_view_cells(
        grid, points, [2.5, 0.0, 4.5], math.pi, 60.0,
    )

    assert cells == [2]


def test_floor_view_selects_the_cells_whose_bearing_is_inside_the_cone() -> None:
    grid = {
        "gw": 9, "gh": 9, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }
    centres = [(col + 0.5, 0.0, row + 0.5) for row in range(9) for col in range(9)]
    points = np.array(centres, dtype=np.float32)
    held = projection.cell_index(grid, points[:, 0], points[:, 2])

    cells = projection.floor_view_cells(grid, points, [4.5, 0.0, 4.5], 0.0, 91.0)

    assert cells == [
        row * 9 + col
        for row in range(9) for col in range(9)
        if row >= 4 and abs(col - 4) <= row - 4
    ]
    assert projection.floor_view_cells(
        grid, points, [4.5, 0.0, 4.5], 0.0, 91.0, cells=held,
    ) == cells


def test_floor_view_keeps_only_measured_floor() -> None:
    grid = {
        "gw": 7, "gh": 7, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }
    points = np.array([[3.5, 0.0, 0.5]], dtype=np.float32)

    cells = projection.floor_view_cells(
        grid, points, [3.5, 0.0, 6.5], math.pi, 100.0,
    )

    assert cells == [3]
    assert 24 not in cells


def test_floor_view_reads_the_floor_the_depth_measures_below_the_body() -> None:
    grid = {
        "gw": 50, "gh": 50, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 0.04, "floor_y": 0.15,
    }
    xs, zs = np.meshgrid(np.linspace(0.5, 1.5, 20), np.linspace(0.5, 1.5, 20))
    floor = np.stack([xs.ravel(), np.full(xs.size, 0.01), zs.ravel()], axis=1)
    table = np.array([[1.0, 0.75, 1.0]] * 50)
    points = np.concatenate([floor, table]).astype(np.float32)

    assert projection.floor_view_cells(grid, points, [1.0, 0.15, 0.0], 0.0, 120.0) == []
    level = projection.floor_level(grid, points)
    assert level == pytest.approx(-0.14, abs=0.011)
    measured = {**grid, "floor_y": grid["floor_y"] + level}
    assert len(projection.floor_view_cells(measured, points, [1.0, 0.15, 0.0], 0.0, 120.0)) > 100
    assert projection.floor_level(grid, np.empty((0, 3), dtype=np.float32)) == 0.0


def test_floor_view_does_not_fill_the_robot_footprint() -> None:
    grid = {
        "gw": 15, "gh": 15, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 0.04, "floor_y": 0.0,
    }
    points = np.empty((0, 3), dtype=np.float32)

    cells = projection.floor_view_cells(
        grid, points, [0.30, 0.0, 0.30], 0.0, 100.0,
    )

    assert cells == []


def test_floor_and_obstacles_ignore_navmesh_cells() -> None:
    grid = {
        "gw": 4, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[True, False, True, False]],
    }
    points = np.array([
        [0.5, 0.0, 0.5], [1.5, 0.5, 0.5],
        [2.5, 1.2, 0.5], [3.5, 0.05, 0.5],
    ], dtype=np.float32)

    drawn, obstructing = projection.blocked_cells(
        grid, points, np.array([False, True, False, False]),
    )

    assert projection.floor_cells(grid, points) == [0, 3]
    assert drawn == obstructing == [1]


def test_obstacle_depth_return_covers_a_wall_footprint() -> None:
    grid = {
        "gw": 7, "gh": 7, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 0.04, "floor_y": 0.0,
    }
    points = np.array([[0.14, 0.5, 0.14]], dtype=np.float32)

    drawn, obstructing = projection.blocked_cells(grid, points, np.array([True]))

    assert drawn == obstructing
    assert {10, 16, 17, 18, 24, 30, 31, 32, 38} <= set(drawn)


def test_non_wall_obstacle_does_not_draw_as_wall() -> None:
    grid = {
        "gw": 3, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }
    points = np.array([[1.5, 0.5, 0.5]], dtype=np.float32)

    drawn, obstructing = projection.blocked_cells(grid, points, np.array([False]))

    assert drawn == []
    assert obstructing == [1]


def test_invalid_depth_stays_blocked_without_becoming_a_wall() -> None:
    grid = {
        "gw": 3, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False, True, False]],
    }
    depth = np.array([[np.nan, np.inf]], dtype=np.float32)
    points, _rows, _cols = projection.unproject(
        depth, np.array([0.5, 1.0, 0.5]), np.eye(3), 90.0,
    )

    drawn, obstructing = projection.blocked_cells(
        grid, points, np.empty(0, dtype=bool),
    )

    assert points.shape == (0, 3)
    assert drawn == obstructing == []
    assert projection.floor_cells(grid, points) == []
    assert pose_connector(grid, {2}, [0.5, 0.0, 0.5]) == set()


def test_unprojection_stops_at_the_map_view_radius() -> None:
    points, rows, cols = projection.unproject(
        np.array([[5.0, 7.0]], dtype=np.float32),
        np.zeros(3),
        np.eye(3),
        90.0,
        maximum_range_m=6.0,
    )
    assert points.shape == (1, 3)
    assert rows.tolist() == [0]
    assert cols.tolist() == [0]


def _open_grid() -> dict:
    return {
        "gw": 100, "gh": 100, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 0.1, "floor_y": 0.0,
    }


def _ahead(grid: dict, metres: float) -> int:
    """The cell ``metres`` straight ahead of an eye at (5.05, _, 9.55) facing -Z."""
    return int(projection.cell_index(grid, 5.05, 9.55 - metres))


def test_a_body_height_return_ends_the_sightline_and_casts_a_shadow() -> None:
    grid = _open_grid()
    eye = np.array([5.05, 1.0, 9.55])
    depth = np.zeros((40, 40), dtype=np.float32)
    # Rows just under the horizon return a surface 2 m out at 0.35-0.95 m above the floor.
    depth[20:27] = 2.0

    sight, shadow = map(set, projection.sight_cells(
        grid, depth, eye, np.eye(3), 90.0, 5.0, stride=1,
    ))

    assert _ahead(grid, 1.5) in sight
    assert _ahead(grid, 3.0) in shadow and _ahead(grid, 3.0) not in sight
    assert _ahead(grid, 5.5) not in shadow


def test_an_open_level_ray_sees_to_the_radius_and_casts_no_shadow() -> None:
    grid = _open_grid()
    eye = np.array([5.05, 1.5, 9.55])

    sight, shadow = projection.sight_cells(
        grid, np.zeros((20, 20), dtype=np.float32), eye, np.eye(3), 90.0, 5.0, stride=1,
    )

    assert _ahead(grid, 4.5) in sight
    assert _ahead(grid, 5.5) not in sight
    assert shadow == []


def test_a_downward_look_sees_no_body_height_space() -> None:
    grid = _open_grid()
    eye = np.array([5.05, 1.5, 9.55])
    # 60 degrees down: every pixel sinks below the horizon of a 90-degree view.
    down = math.radians(60)
    rotation = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(down), math.sin(down)],
        [0.0, -math.sin(down), math.cos(down)],
    ])

    sight, shadow = projection.sight_cells(
        grid, np.zeros((20, 20), dtype=np.float32), eye, rotation, 90.0, 5.0, stride=1,
    )

    assert sight == [] and shadow == []


def test_model_instances_are_the_objects_in_bounded_map_evidence() -> None:
    depth = np.array([[2.0, 7.0]], dtype=np.float32)
    semantic = np.array([[1, 2]], dtype=np.int32)
    points, rows, cols = projection.unproject(
        depth,
        np.zeros(3),
        np.eye(3),
        90.0,
        maximum_range_m=5.0,
    )
    semantic_ids = semantic[rows, cols]
    votes = projection.voxel_votes(
        points,
        semantic_ids,
        np.array([-1, 0, 1], dtype=np.int32),
        {1: "near", 2: "far"},
    )
    mapped = {vote.node_id for vote in votes if vote.node_id is not None}

    instances = projection.instances_seen(
        semantic_ids,
        points,
        {1: "near", 2: "far"},
        {1: "chair", 2: "television"},
        minimum=1,
        mapped_node_ids=mapped,
    )

    assert mapped == {"near"}
    assert [instance.node_id for instance in instances] == ["near"]


def test_a_seen_instance_carries_every_label_its_detector_gave() -> None:
    points = np.array([[0.0, 0.0, -2.0], [1.0, 0.0, -2.0]], dtype=np.float32)
    semantic_ids = np.array([1, 2], dtype=np.int32)

    instances = projection.instances_seen(
        semantic_ids, points, {1: "dresser", 2: "chair"}, {1: "chest freezer", 2: "chair"},
        minimum=1, labels_by_id={1: ["chest freezer", "dresser"]},
    )

    assert {one.node_id: one.labels for one in instances} == {
        "dresser": ["chest freezer", "dresser"], "chair": [],
    }


def test_model_instances_exclude_rendered_objects_the_map_drops() -> None:
    points = np.array([[0.0, 0.0, -2.0], [1.0, 0.0, -2.0]], dtype=np.float32)
    semantic_ids = np.array([1, 2], dtype=np.int32)
    votes = projection.voxel_votes(
        points,
        semantic_ids,
        np.array([-1, 0, -1], dtype=np.int32),
        {1: "mapped", 2: "unmapped"},
    )

    instances = projection.instances_seen(
        semantic_ids,
        points,
        {1: "mapped", 2: "unmapped"},
        {1: "chair", 2: "ceiling"},
        minimum=1,
        mapped_node_ids={vote.node_id for vote in votes if vote.node_id is not None},
    )

    assert [instance.node_id for instance in instances] == ["mapped"]


@pytest.mark.parametrize("labels", [[], ["chair", "table", "lamp"]])
def test_live_area_reports_uncertainty_once(labels: list[str]) -> None:
    room = episode_state.RoomView(
        display_id="area_0", label="unknown area", unknown_remaining=True,
        nodes=[episode_state.KnownNode(label=label, depth=1) for label in labels],
    )
    view = episode_state.NavStateDoc(
        dataset="HM3D-Live", house="house", location="area_0", rooms=[room],
    )
    text = view.render()
    assert "???" not in text
    # A room with more to observe carries no marker of its own.
    assert "graph may be incomplete" not in text
    assert not any(line.strip().startswith("(") for line in text.splitlines())


def test_live_projection_marks_the_area_instead_of_each_instance(monkeypatch) -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=episode_state.GraphState(
            location="room", visited_rooms={"room"}, visit_order=["room"],
        ),
        live=episode_state.LiveState(
            revealed_ids={"room": ["chair", "lamp"]},
        ),
    )
    room = nav._room_view(state, "room")
    assert room.unknown_remaining
    assert not any(node.unknown_children for root in room.nodes for node in root.walk())
    assert "???" not in "\n".join(room.render())
    assert "graph may be incomplete" not in "\n".join(room.render())
    # The fact itself is structural, and the compact form saved episodes read back still says it.
    assert "observation: open" in room.render_model()


def test_a_stray_labelled_pixel_stays_outside_the_instance_bounds() -> None:
    bed = np.stack(
        [np.linspace(0.0, 2.0, 400), np.zeros(400), np.linspace(-3.0, -1.0, 400)], axis=1,
    )
    points = np.vstack([bed, [[-2.0, 0.0, 1.0]]]).astype(np.float32)
    semantic_ids = np.ones(len(points), dtype=np.int32)

    (instance,) = projection.instances_seen(
        semantic_ids, points, {1: "bed"}, {1: "bed"}, minimum=1,
    )

    assert instance.aabb_min[0] > -0.1 and instance.aabb_max[2] < -0.9
    assert instance.aabb_max[0] > 1.9 and instance.aabb_min[2] < -2.9


def test_undetected_returns_are_classed_by_height():
    grid = {"min_x": 0.0, "min_z": 0.0, "voxel_m": 0.5, "gw": 4, "gh": 1, "floor_y": 0.0}
    points = np.array([
        [0.1, 0.0, 0.1],   # floor
        [0.6, 0.5, 0.1],   # wall: its cell also returns 1.8 m up
        [0.6, 1.8, 0.1],
        [1.1, 0.5, 0.1],   # obstacle: nothing above it
        [1.6, 1.8, 0.1],   # a ledge at 1.8 m with nothing below is not wall
        [1.6, 0.5, 0.1],   # detected
    ])
    undetected = np.array([True, True, True, True, True, False])
    kinds = projection.undetected_kinds(grid, points, undetected)
    assert kinds.tolist() == [
        projection.FLOOR_KIND, projection.WALL_KIND, projection.WALL_KIND,
        projection.OBSTACLE_KIND, projection.NOT_CLASSED, projection.NOT_CLASSED,
    ]


@pytest.mark.parametrize(("name", "klass"), [
    ("couch", "seating"),
    ("mattress", "sleeping"),
    ("poster", "soft_furnishing_decor"),
    ("suitcase", "storage"),
    ("windowsill", "structural_fixture"),
    ("tv", "electronics"),
])
def test_scannet200_names_take_their_map_class(name: str, klass: str) -> None:
    assert sim.semantic_class(name) == klass


def test_undetected_floor_is_found_below_the_navmesh_height():
    grid = {"min_x": 0.0, "min_z": 0.0, "voxel_m": 0.5, "gw": 4, "gh": 1, "floor_y": 0.0}
    points = np.array([[0.1, -0.084, 0.1], [0.6, -0.085, 0.1], [1.1, -0.083, 0.1]])
    kinds = projection.undetected_kinds(grid, points, np.array([True, True, True]))
    assert kinds.tolist() == [projection.FLOOR_KIND] * 3

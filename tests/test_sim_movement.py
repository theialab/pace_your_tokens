"""Navmesh collision handling for live movement."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import numpy as np
import pytest

from agent import sim as sim_package
from agent.mapping import floor_paths
from agent.sim import sim


class PathFinder:
    """A navmesh stepper with optional collision results."""

    def __init__(self, resolved: list[list[float]] | None = None) -> None:
        self.resolved = list(resolved or [])
        self.steps: list[tuple[list[float], list[float]]] = []

    def try_step_no_sliding(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        self.steps.append((start.tolist(), end.tolist()))
        return np.array(self.resolved.pop(0) if self.resolved else end, dtype=np.float32)

    def try_step(self, start: np.ndarray, end: np.ndarray) -> np.ndarray:
        return start


def _scene(pathfinder: PathFinder) -> sim.Scene:
    scene = sim.Scene.__new__(sim.Scene)
    scene.body_name = "habitat"
    scene.rig = sim_package.CAMERA_RIGS["habitat"]
    scene.sim = SimpleNamespace(pathfinder=pathfinder)
    scene.path = lambda _start, _goal: {"found": False, "points": [], "length_m": 0.0}
    action_space = {
        name: SimpleNamespace(actuation=SimpleNamespace(amount=0.0))
        for name in ("move_forward", "turn_left", "turn_right", "look_up", "look_down")
    }
    agent = SimpleNamespace(
        position=[0.0, 0.0, 0.0], rotation=sim_package.coeffs_of(0.0),
        agent_config=SimpleNamespace(action_space=action_space), actions=[],
    )

    def act(name: str) -> bool:
        amount = action_space[name].actuation.amount
        agent.actions.append((name, amount))
        heading = sim_package.heading_of(agent.rotation) or 0.0
        if name in {"turn_left", "turn_right"}:
            signed = amount if name == "turn_left" else -amount
            agent.rotation = sim_package.coeffs_of(heading + np.deg2rad(signed))
            return False
        wanted = np.array([
            agent.position[0] + np.sin(heading) * amount,
            agent.position[1],
            agent.position[2] + np.cos(heading) * amount,
        ])
        resolved = pathfinder.try_step_no_sliding(
            np.array(agent.position), wanted,
        )
        before = list(agent.position)
        agent.position = resolved.tolist()
        if not np.isfinite(resolved).all():
            return True
        covered = np.linalg.norm(resolved[[0, 2]] - np.array(before)[[0, 2]])
        return covered + sim.NAVMESH_STEP_EPS_M < amount

    agent.act = act

    scene.sim.get_agent = lambda _index: agent

    def restore(
        _scene: sim.Scene, position: list[float], rotation: list[float] | None
    ) -> SimpleNamespace:
        agent.position = list(position)
        if rotation is not None:
            agent.rotation = list(rotation)
        return agent

    def pose(_scene: sim.Scene, _agent: SimpleNamespace) -> tuple[list[float], list[float]]:
        return list(agent.position), list(agent.rotation)

    scene._restore = MethodType(restore, scene)
    scene._pose = MethodType(pose, scene)
    return scene


def test_rotate_uses_habitat_turn_action() -> None:
    scene = _scene(PathFinder())

    turned = scene.rotate([0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), 30.0)

    agent = scene.sim.get_agent(0)
    assert agent.actions == [("turn_left", 30.0)]
    assert turned["heading"] == pytest.approx(np.pi / 6)


def test_walk_forward_stops_at_partial_collision() -> None:
    pathfinder = PathFinder([[0.0, 0.0, 0.04]])
    scene = _scene(pathfinder)

    poses = list(
        scene.walk_forward(
            [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), 1.0, speed_m_s=1.0, tick_ms=100
        )
    )

    assert len(poses) == 1
    assert poses[0]["stopped_by"] == "blocked"
    assert poses[0]["position"] == pytest.approx([0.0, 0.0, 0.04])
    assert poses[0]["distance_m"] == pytest.approx(0.04)
    assert poses[0]["remaining_m"] == pytest.approx(0.96)
    assert pathfinder.steps[0][1] == pytest.approx([0.0, 0.0, 0.1])


def test_a_supplied_survey_route_takes_no_navmesh_leg_off_its_floor():
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    asked = []

    def through_cell_1(start, goal):
        asked.append((start, goal))
        return {"found": True, "points": [start, [1.5, 0, 0.5], goal], "length_m": 0.0}

    scene.path = through_cell_1
    grid = dict(gw=3, gh=2, min_x=0, min_z=0, voxel_m=1, floor_y=0)
    route = [[0.5, 0, 0.5], [0.5, 0, 1.5], [1.5, 0, 1.5],
             [2.5, 0, 1.5], [2.5, 0, 0.5]]
    poses = list(scene.walk_route(route[0], sim_package.coeffs_of(0), route[-1], [grid],
                                  allowed_cells={0, 2, 3, 4, 5}, route_points=route))
    assert poses[-1]["stopped_by"] == "arrived"
    assert poses[-1]["distance_m"] == pytest.approx(4, abs=1e-4)
    assert all(not (1 <= pose["position"][0] < 2 and pose["position"][2] < 1)
               for pose in poses)
    assert asked


def test_a_route_leg_follows_the_navmesh_path_on_observed_floor():
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    grid = dict(gw=3, gh=2, min_x=0, min_z=0, voxel_m=1, floor_y=0)
    bend = [1.5, 0, 1.5]

    def around(start, goal):
        return {"found": True, "points": [start, bend, goal], "length_m": 0.0}

    scene.path = around
    poses = list(scene.walk_route(
        [0.5, 0, 0.5], sim_package.coeffs_of(0), [2.5, 0, 0.5], [grid],
        allowed_cells={0, 2}, route_points=[[0.5, 0, 0.5], [2.5, 0, 0.5]],
        observed_cells={0, 2, 3, 4, 5},
    ))

    assert poses[-1]["stopped_by"] == "arrived"
    assert any(pose["position"][2] > 1 for pose in poses)


def test_a_route_leg_off_observed_floor_stays_straight_through_unknown_cells():
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    grid = dict(gw=3, gh=2, min_x=0, min_z=0, voxel_m=1, floor_y=0)

    def around(start, goal):
        return {"found": True, "points": [start, [1.5, 0, 1.5], goal], "length_m": 0.0}

    scene.path = around
    poses = list(scene.walk_route(
        [0.5, 0, 0.5], sim_package.coeffs_of(0), [2.5, 0, 0.5], [grid],
        allowed_cells={0, 1, 2, 3, 4, 5}, route_points=[[0.5, 0, 0.5], [2.5, 0, 0.5]],
        observed_cells={0, 2},
    ))

    assert poses[-1]["stopped_by"] == "arrived"
    assert all(pose["position"][2] < 1 for pose in poses)


def test_supplied_route_lets_habitat_stop_a_physical_final_leg():
    pathfinder = PathFinder([[0.5, 0.0, 0.5]])
    scene = _scene(pathfinder)
    grid = dict(gw=2, gh=1, min_x=0, min_z=0, voxel_m=1, floor_y=0)
    route = [[0.5, 0.0, 0.5], [1.5, 0.0, 0.5]]

    poses = list(scene.walk_route(
        route[0], sim_package.coeffs_of(0.0), route[-1], [grid],
        allowed_cells={0}, route_points=route, physical_final_leg=True,
    ))

    assert poses[-1]["stopped_by"] == "blocked"
    assert pathfinder.steps


def test_a_cut_short_step_names_the_point_it_aimed_at():
    pathfinder = PathFinder([[0.5, 0.0, 0.5]])
    scene = _scene(pathfinder)
    grid = dict(gw=2, gh=1, min_x=0, min_z=0, voxel_m=1, floor_y=0)
    route = [[0.5, 0.0, 0.5], [1.5, 0.0, 0.5]]

    poses = list(scene.walk_route(
        route[0], sim_package.coeffs_of(0.0), route[-1], [grid],
        allowed_cells={0}, route_points=route, physical_final_leg=True,
    ))

    assert poses[-1]["stopped_by"] == "blocked"
    assert poses[-1]["contact"][0] > 0.5


def test_a_step_from_the_navmesh_edge_stands_where_sliding_reaches_its_target():
    pathfinder = PathFinder([[0.5, 0.0, 0.5]])
    pathfinder.try_step = lambda _start, end: end
    scene = _scene(pathfinder)

    moved, covered, blocked = scene._navmesh_step([0.5, 0.0, 0.5], [0.6, 0.0, 0.5])

    assert not blocked
    assert moved == pytest.approx([0.6, 0.0, 0.5])
    assert covered == pytest.approx(0.1)


def test_a_step_sliding_off_its_target_stays_blocked():
    pathfinder = PathFinder([[0.5, 0.0, 0.5]])
    pathfinder.try_step = lambda _start, _end: np.array([0.6, 0.0, 0.55], dtype=np.float32)
    scene = _scene(pathfinder)

    moved, _covered, blocked = scene._navmesh_step([0.5, 0.0, 0.5], [0.6, 0.0, 0.5])

    assert blocked
    assert moved == pytest.approx([0.5, 0.0, 0.5])


def test_supplied_stationary_route_arrives_without_moving():
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    poses = list(scene.walk_route([0, 0, 0], sim_package.coeffs_of(0), [0, 0, 0],
                                  route_points=[[0, 0, 0]]))
    assert poses[-1]["stopped_by"] == "arrived"
    assert pathfinder.steps == []


def test_walk_route_turns_in_place_before_moving():
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    route = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]

    poses = list(scene.walk_route(
        route[0], sim_package.coeffs_of(0.0), route[-1], speed_m_s=1.0, tick_ms=100,
        route_points=route,
    ))

    turning = [pose for pose in poses if pose["distance_m"] == 0.0]
    assert turning
    assert all(pose["position"] == route[0] for pose in turning)
    assert sum(pose["turned_rad"] for pose in turning) == pytest.approx(
        3.141592653589793 / 2
    )
    assert pathfinder.steps[0][0] == route[0]
    assert poses[-1]["position"] == pytest.approx(route[-1])
    assert poses[-1]["heading"] == pytest.approx(3.141592653589793 / 2)


def test_survey_route_removes_grid_scale_turns():
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    route = [[0.02, 0.0, 0.02]]
    for index in range(1, 26):
        previous = route[-1]
        route.append([
            previous[0] + (0.04 if index % 2 else 0.0),
            0.0,
            previous[2] + (0.0 if index % 2 else 0.04),
        ])
    grid = dict(gw=20, gh=20, min_x=0.0, min_z=0.0, voxel_m=0.04, floor_y=0.0)

    poses = list(scene.walk_route(
        route[0], sim_package.coeffs_of(0.0), route[-1], [grid], speed_m_s=1.0,
        tick_ms=40, allowed_cells=set(range(400)), route_points=route,
    ))

    assert poses[-1]["stopped_by"] == "arrived"
    assert poses[-1]["position"] == pytest.approx(route[-1])
    assert poses[-1]["elapsed_ms"] < 1_500


def test_survey_route_shortcut_keeps_every_tick_on_allowed_cells():
    # The pose and first grid route points sit beside a counter, where two cells fail wall
    # clearance.
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    grid = dict(
        gw=556, gh=572, min_x=-2.066309928894043, min_z=-12.368948936462402,
        voxel_m=0.04, floor_y=0.0,
    )
    route = [
        [11.868412017822266, 0.0, -5.9663987159729],
        [11.873690071105957, 0.0, -5.948948936462402],
        [11.833690071105957, 0.0, -5.948948936462402],
        [11.793690071105956, 0.0, -5.948948936462402],
        [11.753690071105957, 0.0, -5.908948936462402],
        [11.713690071105958, 0.0, -5.868948936462402],
        [11.673690071105957, 0.0, -5.828948936462402],
        [11.633690071105958, 0.0, -5.788948936462402],
        [11.593690071105957, 0.0, -5.748948936462402],
    ]
    allowed = set(range(556 * 572)) - {89863, 89864}

    poses = list(scene.walk_route(
        route[0], sim_package.coeffs_of(0.0), route[-1], [grid],
        allowed_cells=allowed, route_points=route,
    ))

    assert poses[-1]["stopped_by"] == "arrived"
    assert poses[-1]["position"] == pytest.approx(route[-1])


def test_segment_cells_step_diagonally_through_a_shared_corner():
    grid = dict(gw=4, gh=4, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)

    cells = list(floor_paths.segment_cells([0.5, 0.0, 0.5], [2.5, 0.0, 2.5], grid))

    assert cells == [(0, 0), (1, 1), (2, 2)]


def test_segment_cells_from_a_float32_pose_on_a_diagonal_keep_the_corner_step():
    grid = dict(gw=4, gh=4, min_x=0.0, min_z=0.0, voxel_m=0.04, floor_y=0.0)
    here = [0.05 + 3e-9, 0.0, 0.05 - 3e-9]

    cells = list(floor_paths.segment_cells(here, [0.1, 0.0, 0.1], grid))

    assert cells == [(1, 1), (2, 2)]


def test_stationary_route_turns_to_its_final_heading_over_time():
    pathfinder = PathFinder()
    scene = _scene(pathfinder)

    poses = list(scene.walk_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [0.0, 0.0, 0.0],
        tick_ms=100, route_points=[[0.0, 0.0, 0.0]],
        final_heading=3.141592653589793,
    ))

    assert len(poses) > 1
    assert all(pose["position"] == [0.0, 0.0, 0.0] for pose in poses)
    assert poses[-1]["stopped_by"] == "arrived"
    assert abs(abs(poses[-1]["heading"]) - 3.141592653589793) < 1e-6
    assert pathfinder.steps == []


def test_walk_forward_keeps_the_last_pose_when_navmesh_returns_nan() -> None:
    pathfinder = PathFinder([[float("nan"), float("nan"), float("nan")]])
    scene = _scene(pathfinder)

    poses = list(
        scene.walk_forward(
            [2.0, 1.0, 3.0], sim_package.coeffs_of(0.0), 1.0, speed_m_s=1.0, tick_ms=100
        )
    )

    assert poses[0]["stopped_by"] == "blocked"
    assert poses[0]["position"] == [2.0, 1.0, 3.0]
    assert poses[0]["distance_m"] == 0.0


def test_walk_route_stops_at_partial_collision() -> None:
    pathfinder = PathFinder([[0.25, 0.0, 0.25]])
    scene = _scene(pathfinder)
    scene.path = lambda start, _target: {
        "found": True,
        "points": [start, [1.0, 0.0, 1.0]],
        "length_m": 2**0.5,
    }

    poses = list(
        scene.walk_route(
            [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [1.0, 0.0, 1.0],
            speed_m_s=1.0, tick_ms=1000,
        )
    )

    assert poses[-1]["stopped_by"] == "blocked"
    assert poses[-1]["position"] == pytest.approx([0.25, 0.0, 0.25])
    assert poses[-1]["distance_m"] == pytest.approx(2**0.5 / 4, abs=1e-4)
    assert poses[-1]["remaining_m"] == pytest.approx(3 * 2**0.5 / 4, abs=1e-4)
    assert pathfinder.steps[0][1] == pytest.approx([2**-0.5, 0.0, 2**-0.5])


def test_walk_route_uses_no_sliding_for_each_polyline_leg() -> None:
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    scene.path = lambda start, _target: {
        "found": True,
        "points": [start, [0.05, 0.0, 0.0], [0.05, 0.0, 0.05]],
        "length_m": 0.1,
    }

    poses = list(
        scene.walk_route(
            [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [0.05, 0.0, 0.05],
            speed_m_s=1.0, tick_ms=100,
        )
    )

    assert poses[-1]["stopped_by"] == "arrived"
    assert poses[-1]["distance_m"] == pytest.approx(0.1)
    assert len(pathfinder.steps) == 2
    assert pathfinder.steps[0][1] == pytest.approx([0.05, 0.0, 0.0])
    assert pathfinder.steps[1][1] == pytest.approx([0.05, 0.0, 0.05])


def test_walk_route_stops_before_an_unsurveyed_cell() -> None:
    pathfinder = PathFinder()
    scene = _scene(pathfinder)
    scene.path = lambda start, _target: {
        "found": True,
        "points": [start, [2.5, 0.0, 0.5]],
        "length_m": 2.0,
    }
    grid = {
        "gw": 3, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }

    poses = list(scene.walk_route(
        [0.5, 0.0, 0.5], sim_package.coeffs_of(0.0), [2.5, 0.0, 0.5], [grid],
        speed_m_s=1.0, tick_ms=1000, allowed_cells={0, 2},
    ))

    assert poses[-1]["stopped_by"] == "survey_boundary"
    assert poses[-1]["position"] == [0.5, 0.0, 0.5]
    assert pathfinder.steps == []


@pytest.mark.parametrize("failure", [None, "off_mesh", "other_floor", "too_far", "no_route"])
def test_object_approach_stays_on_reachable_floor(failure: str | None) -> None:
    start = [0.0, 0.0, 0.0]
    goal = [4.0, 1.5, 0.0]
    destination = [3.0, 0.0, 0.0]
    if failure == "other_floor":
        destination[1] = 4.0
    elif failure == "too_far":
        destination[0] = 20.0

    class ApproachFinder:
        def snap_point(self, point, island_index=None):
            if island_index is None:
                return np.array(start)
            assert island_index == 7
            if failure == "off_mesh" or point[0] > 3.0:
                return np.full(3, np.nan)
            return np.array(destination)

        def get_island(self, point):
            assert list(point) == start
            return 7

    scene = _scene(ApproachFinder())
    scene.path = lambda origin, target: {
        "found": failure != "no_route",
        "points": [origin, target] if failure != "no_route" else [],
    }
    result = scene.approach(start, goal, [{"floor_y": 0.0}, {"floor_y": 4.0}])
    assert result == (destination if failure is None else None)


def test_object_approach_prefers_ground_nearest_observation() -> None:
    class ApproachFinder:
        def snap_point(self, point, island_index=None):
            if island_index is None:
                return np.zeros(3)
            return np.array([min(3.0, max(0.0, point[0])), 0.0, 0.0])

        def get_island(self, _point):
            return 0

    scene = _scene(ApproachFinder())
    scene.path = lambda origin, target: {"found": True, "points": [origin, target]}
    assert scene.approach([0.0, 0.0, 0.0], [4.0, 1.5, 0.0], []) == [3.0, 0.0, 0.0]
    assert scene.approach(
        [0.0, 0.0, 0.0], [4.0, 1.5, 0.0], [],
        bounds=([2.0, 0.0, -1.0], [6.0, 2.0, 1.0]),
    ) == [2.0, 0.0, 0.0]


def test_object_path_routes_to_the_reachable_approach_point() -> None:
    scene = _scene(PathFinder())
    scene.approach = lambda _start, _goal, _grids, bounds=None: [3.0, 0.0, 0.0]
    scene.path = lambda start, goal: {
        "found": True,
        "points": [start, goal],
        "length_m": 3.0,
    }

    route = scene.object_path([0.0, 0.0, 0.0], [4.0, 1.0, 0.0], [])

    assert route == {
        "found": True,
        "points": [[0.0, 0.0, 0.0], [3.0, 0.0, 0.0]],
        "length_m": 3.0,
    }


def test_navmesh_step_uses_pathfinder_without_a_body_action():
    start = [0.0, 0.0, 0.0]
    wanted = [0.0, 0.0, 0.1]
    pathfinder = PathFinder()
    scene = _scene(pathfinder)

    moved, distance, blocked = scene._navmesh_step(start, wanted)

    agent = scene.sim.get_agent(0)
    assert agent.actions == []
    assert pathfinder.steps[0][0] == pytest.approx(start)
    assert pathfinder.steps[0][1] == pytest.approx(wanted)
    assert moved == pytest.approx(wanted)
    assert distance == pytest.approx(0.1)
    assert not blocked


class IslandPathfinder:
    """Navmesh islands of the given areas, each standing at one height."""

    def __init__(self, islands: list[tuple[float, float]]) -> None:
        self.islands = islands
        self.num_islands = len(islands)

    def seed(self, _seed: int) -> None:
        pass

    def island_area(self, island: int) -> float:
        return self.islands[island][0]

    def get_random_navigable_point(self, *, island_index: int, **_kwargs: object) -> list[float]:
        return [0.0, self.islands[island_index][1], 0.0]


def test_a_single_storey_with_one_sampled_height_reads_one_floor() -> None:
    navmesh = object.__new__(sim.Navmesh)
    navmesh.pathfinder = IslandPathfinder([(40.0, 0.1)])

    assert navmesh.floor_heights() == pytest.approx([0.1])


def test_a_storey_on_an_island_of_its_own_reads_as_a_floor() -> None:
    navmesh = object.__new__(sim.Navmesh)
    navmesh.pathfinder = IslandPathfinder([(8.0, 1.39), (14.0, -1.41), (0.1, 5.0)])

    assert navmesh.floor_heights() == pytest.approx([-1.41, 1.39])

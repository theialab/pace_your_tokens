"""Verify discrete robot-action execution and the executed action count."""

from __future__ import annotations

import math

import pytest

from agent import engine, sim as sim_package, types
from agent.benchmarks import metrics
from agent.episode import verbs
from agent.mapping import projection
from agent.sim import sim, walker
from agent.state import EpisodeState, GraphState, LiveState


class _Agent:
    def __init__(self, position: list[float], heading: float) -> None:
        self.position = list(position)
        self.heading = heading


class _ActScene:
    """`sim.Scene`'s discrete follower over a flat floor with a wall at ``wall_z`` spanning
    ``|x| <= wall_x``; a step into it stops where it meets the wall, without sliding."""

    act_route = sim.Scene.act_route
    _route_legs = sim.Scene._route_legs
    _route_pose = sim.Scene._route_pose

    def __init__(self, wall_z: float = math.inf, wall_x: float = math.inf) -> None:
        self.wall_z, self.wall_x = wall_z, wall_x
        self.agent = _Agent([0.0, 0.0, 0.0], 0.0)
        self.actions: list[str] = []
        self.captures = 0

    def _restore(self, position, rotation):
        self.agent = _Agent(position, sim_package.heading_of(rotation) or 0.0)
        return self.agent

    def _pose(self, agent):
        return list(agent.position), sim_package.coeffs_of(agent.heading)

    def _act(self, agent, name, amount):
        self.actions.append(name)
        if name != "move_forward":
            sign = 1.0 if name == "turn_left" else -1.0
            agent.heading += sign * math.radians(amount)
            return False
        x, y, z = agent.position
        dx, dz = math.sin(agent.heading) * amount, math.cos(agent.heading) * amount
        share = max(0.0, (self.wall_z - z) / dz) if dz > 1e-9 and z < self.wall_z + 1e-9 else 1.0
        collided = share < 1.0 and abs(x + share * dx) <= self.wall_x
        share = share if collided else 1.0
        agent.position = [x + share * dx, y, z + share * dz]
        return collided

    def path(self, *_args):
        return {"found": False}

    def _path_points(self, *_args):
        return []

    def capture(self, position, _rotation, _grid, floor_index, _detect, **_kwargs):
        self.captures += 1
        return (
            projection.Capture(position=list(position), heading=0.0, floor_index=floor_index),
            None,
        )


def _actions(poses: list[dict]) -> list[str]:
    return [pose["action"] for pose in poses if pose["action"]]


def test_act_route_turns_and_steps_along_the_route() -> None:
    """Forward steps reach each point within half a step, and 30° turns aim at the next."""
    scene = _ActScene()
    poses = list(scene.act_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [1.0, 0.0, 1.0],
        route_points=[[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0]],
        final_heading=math.pi,
    ))

    assert _actions(poses) == (
        ["move_forward"] * 4 + ["turn_left"] * 3 + ["move_forward"] * 4 + ["turn_left"] * 3
    )
    assert poses[-1]["stopped_by"] == "arrived"
    assert poses[-1]["position"] == pytest.approx([1.0, 0.0, 1.0])
    assert poses[-1]["distance_m"] == pytest.approx(2.0)
    turn_ms = round(math.radians(30.0) / sim.ROUTE_TURN_RATE_RAD_S * 1000)
    step_ms = round(0.25 / sim.WALK_SPEED_MS * 1000)
    assert poses[-1]["elapsed_ms"] == 8 * step_ms + 6 * turn_ms


def test_act_route_ends_within_half_a_turn_of_its_final_heading() -> None:
    """A final heading under half a turn away takes no turn."""
    scene = _ActScene()
    poses = list(scene.act_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [0.0, 0.0, 0.0],
        route_points=[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], final_heading=math.radians(14.0),
    ))

    assert _actions(poses) == [] and poses[-1]["stopped_by"] == "arrived"


def test_act_route_takes_the_other_heading_where_the_first_leaves_the_mask(monkeypatch) -> None:
    """The nearer heading's step leaving the allowed cells turns the body onto the other."""
    monkeypatch.setattr(sim.floor_paths, "shortcut_route", lambda points, *_args: points)
    monkeypatch.setattr(sim.floor_paths, "navmesh_legs", lambda points, *_args: points)
    monkeypatch.setattr(
        sim.floor_paths, "segment_is_allowed", lambda _start, end, _grid, _mask: end[0] > 0.01,
    )
    scene = _ActScene()
    poses = scene.act_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [0.5, 0.0, 2.0], [{"floor_y": 0.0}],
        allowed_cells=set(), route_points=[[0.0, 0.0, 0.0], [0.5, 0.0, 2.0]],
    )

    assert [next(poses)["action"] for _ in range(2)] == ["turn_left", "move_forward"]


@pytest.mark.parametrize(("after_x", "first"), [(2.0, "move_forward"), (-1.0, "turn_left")])
def test_act_route_passes_a_bend_on_its_outside(after_x: float, first: str) -> None:
    """Of the two headings either side of the next point, the body takes the one outside
    the route's bend there."""
    scene = _ActScene()
    poses = scene.act_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [after_x, 0.0, 3.0],
        route_points=[[0.0, 0.0, 0.0], [0.5, 0.0, 2.0], [after_x, 0.0, 3.0]],
    )

    assert next(poses)["action"] == first


def test_a_short_step_turns_onto_a_heading_that_frees_the_body() -> None:
    """A step a table edge shortens partway tries 30° turns either side; the fifth heading,
    90° left, moves the body along the edge, and the walk goes on past it to the route's end."""
    scene = _ActScene(wall_z=0.6, wall_x=0.2)
    poses = list(scene.act_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [0.0, 0.0, 2.0],
        route_points=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
    ))

    assert _actions(poses) == scene.actions
    assert scene.actions[:16] == ["move_forward"] * 3 + [
        "turn_left", "move_forward", "turn_right", "turn_right", "move_forward",
        "turn_left", "turn_left", "turn_left", "move_forward",
        "turn_right", "turn_right", "turn_right", "turn_right",
    ]
    assert scene.actions[16:19] == ["move_forward", "turn_left", "turn_left"]
    assert poses[-1]["stopped_by"] == "arrived"
    assert math.dist(poses[-1]["position"][::2], [0.0, 2.0]) <= 0.125
    step_ms = round(0.25 / sim.WALK_SPEED_MS * 1000)
    turn_ms = round(math.radians(30.0) / sim.ROUTE_TURN_RATE_RAD_S * 1000)
    steps = scene.actions.count("move_forward")
    assert poses[-1]["elapsed_ms"] == steps * step_ms + (len(scene.actions) - steps) * turn_ms


def test_collisions_past_the_recovery_limit_end_the_walk_blocked() -> None:
    """A wall across the route frees the body sideways after each collision, until the
    collision past `sim.ROUTE_RECOVERIES` ends the walk as blocked at its contact."""
    scene = _ActScene(wall_z=0.6)
    poses = list(scene.act_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [0.0, 0.0, 2.0],
        route_points=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
    ))

    assert _actions(poses) == scene.actions
    assert poses[-1]["stopped_by"] == "blocked"
    assert poses[-1]["action"] == "move_forward"
    assert sim.ROUTE_RECOVERIES == 3 and scene.actions.count("move_forward") == 21
    assert poses[-1]["position"] == pytest.approx([0.25, 0.0, 0.6])
    assert poses[-1]["contact"] == pytest.approx([0.25, 0.0, 0.85])


class _HeldScene(_ActScene):
    """A body whose steps from ``start`` move it only on headings within 1° of ``free``."""

    def __init__(self, start: list[float], free: float | None) -> None:
        super().__init__()
        self.start, self.free = start, free

    def _act(self, agent, name, amount):
        if name == "move_forward" and agent.position == self.start and (
            self.free is None or abs(agent.heading - self.free) > math.radians(1.0)
        ):
            self.actions.append(name)
            return True
        return super()._act(agent, name, amount)


def test_a_held_body_turns_onto_the_first_heading_that_moves_it(monkeypatch) -> None:
    """A step that does not move tries 30° turns either side, and the third heading,
    60° left, frees the body, which then walks on to its route's end."""
    monkeypatch.setattr(walker.session, "absorb", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(walker.visual_memory, "keep", lambda *_args, **_kwargs: None)
    state = _state(actions=5)
    scene = _HeldScene([0.5, 0.0, 0.5], math.radians(60.0))
    grid = {
        "gw": 4, "gh": 4, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False] * 4 for _ in range(4)],
    }
    walk = walker.Walk(
        state, scene, [0.5, 0.0, 2.5], [grid],
        route_points=[[0.5, 0.0, 0.5], [0.5, 0.0, 2.5]],
    )
    while not walk.done:
        walk.step()

    assert scene.actions[:10] == [
        "move_forward", "turn_left", "move_forward", "turn_right", "turn_right",
        "move_forward", "turn_left", "turn_left", "turn_left", "move_forward",
    ]
    assert walk.stopped_by == "arrived"
    assert math.dist(state.live.position[::2], [0.5, 2.5]) <= 0.25
    assert state.live.actions == 5 + len(scene.actions)


def test_a_body_no_heading_moves_ends_blocked() -> None:
    """Where no heading within 90° of the route point moves the body, the walk ends blocked
    after trying each of them once."""
    scene = _HeldScene([0.0, 0.0, 0.0], None)
    poses = list(scene.act_route(
        [0.0, 0.0, 0.0], sim_package.coeffs_of(0.0), [0.0, 0.0, 2.0],
        route_points=[[0.0, 0.0, 0.0], [0.0, 0.0, 2.0]],
    ))

    assert _actions(poses) == scene.actions
    assert scene.actions.count("move_forward") == 7
    assert len(scene.actions) == 7 + sum(range(1, 7))
    assert poses[-1]["stopped_by"] == "blocked"
    assert poses[-1]["action"] == "move_forward"
    assert poses[-1]["contact"] == pytest.approx([0.0, 0.0, 0.25])
    assert poses[-1]["position"] == [0.0, 0.0, 0.0]


def _state(actions: int | None) -> EpisodeState:
    return EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            floor_index=0, position=[0.5, 0.0, 0.5], rotation=sim_package.coeffs_of(0.0),
            actions=actions,
        ),
    )


def test_a_counted_walk_counts_each_action_it_executes(monkeypatch) -> None:
    """A record counting its actions walks `act_route`, and the count is the actions run."""
    monkeypatch.setattr(walker.session, "absorb", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(walker.visual_memory, "keep", lambda *_args, **_kwargs: None)
    state = _state(actions=5)
    scene = _ActScene()
    grid = {
        "gw": 4, "gh": 4, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False] * 4 for _ in range(4)],
    }
    walk = walker.Walk(
        state, scene, [1.5, 0.0, 1.5], [grid],
        route_points=[[0.5, 0.0, 0.5], [0.5, 0.0, 1.5], [1.5, 0.0, 1.5]],
    )
    while not walk.done:
        walk.step()

    assert walk.stopped_by == "arrived"
    assert scene.actions == ["move_forward"] * 4 + ["turn_left"] * 3 + ["move_forward"] * 4
    assert state.live.actions == 5 + len(scene.actions)
    assert metrics.actions_taken(state) == 5 + len(scene.actions)
    assert state.graph.metres == pytest.approx(2.0)


def test_a_record_without_a_count_reads_the_estimate() -> None:
    """A record naming no count converts its motion, and serializes without the field."""
    state = _state(actions=None)
    state.graph.walked(1.1)
    state.live.turned(45.0)
    state.live.pitched(30.0)

    assert state.live.actions is None
    assert metrics.actions_taken(state) == 5 + 2 + 2
    assert "actions" not in state.live.model_dump()
    counted = _state(actions=7)
    assert LiveState.model_validate(counted.live.model_dump()).actions == 7


def test_a_pitch_counts_a_tilt_down_and_back_up() -> None:
    live = LiveState(actions=0)
    live.pitched(-30.0)
    live.pitched(0.0)
    assert live.actions == 2
    live.pitched(45.0)
    assert live.actions == 6


def test_a_counted_turn_look_turns_whole_actions(monkeypatch) -> None:
    """A counted record turns the nearest multiple of 30°; an uncounted one turns as asked."""
    swept = []
    monkeypatch.setattr(engine, "sweep_look", lambda _id, turns, *_args, **_kwargs: swept.append(
        list(turns)))
    for actions in (0, None):
        monkeypatch.setattr(engine, "load_state", lambda _id, a=actions: _state(a))
        engine.turn_look("episode", 50.0, "face")
        engine.turn_look("episode", -10.0, "face")

    assert swept == [[30.0, 30.0], [0.0], [25.0, 25.0], [-10.0]]


def test_set_settings_starts_the_count_from_the_estimate(monkeypatch) -> None:
    """A fresh record starts at 0, a resumed older record at what its motion amounts to,
    and a counted record keeps its count."""
    class Episodes:
        def __init__(self, state: EpisodeState) -> None:
            self.state = state

        def update(self, _episode_id, change, revise=True):
            change(self.state)

    settings = types.AgentSettings.of("agent-graph")
    fresh, older, counted = _state(None), _state(None), _state(12)
    older.graph.walked(1.0)
    for state in (fresh, older, counted):
        monkeypatch.setattr(engine.repository, "episodes", Episodes(state))
        engine.set_settings("episode", settings)

    assert (fresh.live.actions, older.live.actions, counted.live.actions) == (0, 4, 12)


def test_a_counted_rotation_counts_its_turns(monkeypatch) -> None:
    class Turning:
        def rotate(self, position, rotation, degrees):
            heading = (sim_package.heading_of(rotation) or 0.0) + math.radians(degrees)
            return {"position": position, "rotation": sim_package.coeffs_of(heading)}

    monkeypatch.setattr(walker.session, "scene_for", lambda *_args: Turning())
    state = _state(actions=0)
    verbs.rotate(state, 90.0)
    verbs.rotate(state, -30.0)

    assert state.live.actions == 4

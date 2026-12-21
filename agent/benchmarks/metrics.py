"""Count a live episode's robot actions and score its trajectory against full-navmesh routes.

The robot actions are the Habitat discrete actions GOAT-Bench and HM3D open-vocabulary
object search share: forward `FORWARD_STEP_M`, turns of `TURN_ANGLE_DEG`, look up or down by
`TILT_ANGLE_DEG`, and stop. A task ends after `MAX_ACTIONS` of them. `actions_taken` reads
the count, executed or converted from the body's walked metres, turned yaw and pitch travel,
so a stop past the limit scores as a failure.

The playing model never calls this module. Episode creation has already bound a
supported instruction to materialized node ids before `score` reads their
ground-truth positions. The same `agent.sim.sim.Scene.path` used by
live walking supplies the shortest reference route and final geodesic distance.
"""

from __future__ import annotations

import math
import sys
from typing import Any

import a11

from agent import benchmarks, sim
from agent.sim import world
from agent.episode import goals
from agent.state import EpisodeState, NavigationMetrics, SearchGoal, SubtaskStart

PATH_SAMPLE_M = 0.25

#: Each task's action limit, the stop included.
MAX_ACTIONS = 500

#: The discrete action sizes, as `agent.sim` holds them.
FORWARD_STEP_M = sim.FORWARD_STEP_M
TURN_ANGLE_DEG = sim.TURN_ANGLE_DEG
TILT_ANGLE_DEG = sim.LOOK_PITCH_DEGREES

#: The `agent.sim.BODIES` entry a benchmark episode moves with: GOAT-Bench's Stretch body.
BODY = "stretch"

MAX_STEPS = 500
#: Rounds a `steps` setting's task may spend. Each step spends a robot action, so the action limit
#: ends a task first; this bound only stops a loop of read-only calls.
STEP_ROUNDS = 2000

#: Model rounds each task may spend under no run limit of its own.
MAX_ROUNDS = 100
TargetGeometry = tuple[list[float], tuple[list[float], list[float]]]


def actions_taken(state: EpisodeState) -> int:
    """The robot actions the body's motion so far amounts to, the stop excluded.

    A record counting its executed actions, `LiveState.actions`, answers with that count.
    Any other converts its walked metres, turned yaw and pitch travel, each rounded up to
    whole actions: 1.1 m walked is 5 forward steps.
    """
    if state.live.actions is not None:
        return state.live.actions
    return sum(
        math.ceil(round(amount / size, 6))
        for amount, size in (
            (state.graph.metres, FORWARD_STEP_M),
            (state.live.turned_deg, TURN_ANGLE_DEG),
            (state.live.pitched_deg, TILT_ANGLE_DEG),
        )
    )


def action_limit(state: EpisodeState) -> int:
    """The robot actions ``state``, or each subtask of a chained ``state``, may spend: the
    benchmark's `MAX_ACTIONS`, or no bound on an episode with `EpisodeState.actions_unlimited`."""
    return sys.maxsize if state.actions_unlimited else MAX_ACTIONS


def actions_in_task(state: EpisodeState) -> int:
    """The motion actions of the task in play: the episode's, or its active subtask's."""
    taken = actions_taken(state)
    start = state.subtasks[state.active_subtask].start if state.subtasks else None
    if start is None:
        return taken
    closed = sum(subtask.end is not None for subtask in state.subtasks)
    return taken + closed - start.actions


def actions_left(state: EpisodeState) -> int:
    """The motion actions the task in play may still spend, its stop held back: a stop
    scores only within `action_limit` actions, the stop included."""
    return action_limit(state) - 1 - actions_in_task(state)


def steps(state: EpisodeState) -> int:
    """The robot actions a live episode has spent, its stop included once finished."""
    return actions_taken(state) + int(state.finished)


def require_actions_left(state: EpisodeState) -> None:
    """Refuse further motion once a live episode, or its active subtask, has used its actions.

    Every live episode carries the `MAX_ACTIONS` limit, whether or not it was opened from a
    benchmark episode.

    Raises:
        StatusException: ``RESOURCE_EXHAUSTED`` once no `actions_left` remain, leaving
            ``finish`` as the only call that changes the task.
    """
    if actions_left(state) <= 0:
        raise a11.Status(
            code=a11.StatusCode.RESOURCE_EXHAUSTED,
            message="the task's robot actions are spent; call finish",
        ).to_exception()


def require_within_limit(state: EpisodeState) -> None:
    """Refuse a change that leaves the task in play past its `actions_left`.

    Raises:
        StatusException: ``RESOURCE_EXHAUSTED``, so a transaction raising it writes nothing.
    """
    if actions_left(state) < 0:
        raise a11.Status(
            code=a11.StatusCode.RESOURCE_EXHAUSTED,
            message=(
                "this needs more robot actions than the task has left; call finish"
            ),
        ).to_exception()


def round_limit(state: EpisodeState) -> int:
    """The model rounds each task may spend, each subtask of a chained episode its own: the
    run's `EpisodeState.max_tool_calls`, else `MAX_ROUNDS`. A round is one reply, whatever it
    calls."""
    if state.setting.steps:
        return STEP_ROUNDS
    return state.max_tool_calls or MAX_ROUNDS


def rounds_spent(state: EpisodeState) -> bool:
    """Whether the task in play has spent its `round_limit`."""
    return rounds_in_task(state) >= round_limit(state)


def rounds_used(state: EpisodeState) -> int:
    """The tool-call rounds the episode has spent, every subtask's of a chained one."""
    return state.model_tool_call_rounds or 0


def rounds_in_task(state: EpisodeState) -> int:
    """The rounds the task in play has spent: the episode's, or its active subtask's since its
    `Subtask.start`."""
    start = state.subtasks[state.active_subtask].start if state.subtasks else None
    return rounds_used(state) - (start.rounds if start is not None else 0)


def budget_reached(state: EpisodeState) -> bool:
    """Whether an episode, or a chained episode's active subtask, has reached its step limit.

    A controller enforces its own round limit, closing the task with `Mission.closed_by`
    ``budget``; MSGNav and 3D-Mem count their prompts as rounds under no limit.
    """
    start = state.subtasks[state.active_subtask].start if state.subtasks else None
    steps = state.graph.steps - start.steps if start is not None else state.graph.steps
    return steps >= MAX_STEPS


def within_budget(state: EpisodeState, value: NavigationMetrics) -> NavigationMetrics:
    """Zero success scores when a finished trajectory reaches the step limit, or when its
    controller rather than the player stopped it, as the challenge fails an agent that never
    calls stop.

    A chained episode's scores keep their value: `chains.score` applies each subtask's own
    limits through `subtask_over_budget`, and its own closer.
    """
    stopped = state.mission is None or state.mission.closed_by == "model"
    if state.subtasks or (stopped and not budget_reached(state)):
        return value
    return value.model_copy(update={"sr": 0.0, "spl": 0.0})


def subtask_over_budget(start: SubtaskStart, end: SubtaskStart) -> bool:
    """Whether a subtask spent its step limit between ``start`` and ``end``, as
    `budget_reached` measures a single-task episode."""
    return end.steps - start.steps >= MAX_STEPS


def target_geometries(
    state: EpisodeState, goal: SearchGoal | None
) -> dict[str, TargetGeometry]:
    """Ground-truth centres and bounds of ``goal``'s fixed target nodes, by node id."""
    if goal is None:
        return {}
    rooms = world.room_ids(state.dataset, state.house)
    floor_y = None
    if state.live.floor_index is not None:
        grids = world.live_map_grids(state.dataset, state.house, state.body)
        if state.live.floor_index < len(grids):
            floor_y = float(grids[state.live.floor_index]["floor_y"])
    objects = {
        node["id"]: (centre, bounds)
        for room in rooms
        for node in world.room_tree_nodes(state.dataset, state.house, room)
        if node.get("type") == "object"
        and (centre := goals.node_position(node, floor_y)) is not None
        and (bounds := goals.node_bounds(node)) is not None
    }
    return {
        target.node_id: objects[target.node_id]
        for target in goal.targets
        if target.node_id in objects
    }


def _target_route(
    scene: Any,
    start: list[float],
    target: list[float],
    bounds: tuple[list[float], list[float]],
    grids: list[dict[str, Any]],
) -> dict[str, Any]:
    """Route to a target, or zero distance from inside its success region."""
    if benchmarks.object_distance(start, target, *bounds) <= benchmarks.SUCCESS_RADIUS_M:
        return {
            "found": True,
            "points": [list(start)],
            "length_m": 0.0,
        }
    return scene.object_path(start, target, grids, bounds=bounds)


def _resample(points: list[list[float]], spacing: float = PATH_SAMPLE_M) -> list[list[float]]:
    """Densify a polyline so nDTW does not depend on pathfinder corner count."""
    if not points:
        return []
    sampled = [list(points[0])]
    for start, end in zip(points, points[1:]):
        distance = math.dist((start[0], start[2]), (end[0], end[2]))
        steps = max(1, math.ceil(distance / spacing))
        for index in range(1, steps + 1):
            share = index / steps
            sampled.append([start[i] + (end[i] - start[i]) * share for i in range(3)])
    return sampled


def _dtw(first: list[list[float]], second: list[list[float]]) -> float:
    """Dynamic time-warping cost over horizontal world distance."""
    previous = [0.0, *([float("inf")] * len(second))]
    for left in first:
        current = [float("inf")]
        for index, right in enumerate(second, start=1):
            distance = math.dist((left[0], left[2]), (right[0], right[2]))
            current.append(distance + min(current[-1], previous[index], previous[index - 1]))
        previous = current
    return previous[-1]


def _route_scores(
    trajectory: list[list[float]],
    tl: float,
    routes: list[tuple[str, float, list[list[float]], TargetGeometry]],
    reached: set[str],
    scene: Any,
    grids: list[dict[str, Any]],
) -> dict[str, float | None]:
    """Navigation scores with the shortest route as the optimal-path reference."""
    _node_id, shortest, reference, _geometry = min(routes, key=lambda item: item[1])
    final_routes = [
        _target_route(scene, trajectory[-1], centre, bounds, grids)
        for _node_id, _length, _points, (centre, bounds) in routes
    ]
    final_distances = [float(route["length_m"]) for route in final_routes if route["found"]]
    goal_distance = min(final_distances) if final_distances else None
    sr = float(any(route[0] in reached for route in routes))
    denominator = max(shortest, tl)
    spl = sr if denominator == 0.0 else sr * shortest / denominator
    reference_samples = _resample(reference)
    ndtw = math.exp(
        -_dtw(_resample(trajectory), reference_samples)
        / (benchmarks.SUCCESS_RADIUS_M * len(reference_samples))
    )
    return {
        "sr": round(sr, 6),
        "spl": round(spl, 6),
        "ndtw": round(ndtw, 6),
        "shortest_path_m": round(shortest, 3),
        "goal_distance_m": (
            round(goal_distance, 3) if goal_distance is not None else None
        ),
    }


def for_answer(state: EpisodeState, value: NavigationMetrics) -> NavigationMetrics:
    """Zero the scores when the final entity answer fails the fixed goal.

    A benchmark episode keeps its scores: both benchmarks score the stopping position alone.
    """
    if (
        not state.subtasks
        and state.mission is not None
        and state.mission.answer_correct is False
    ):
        return value.model_copy(update={
            "sr": 0.0,
            "spl": 0.0,
            "ndtw": 0.0,
        })
    return value


def score(
    state: EpisodeState,
    scene: Any,
    start: SubtaskStart | None = None,
    end: SubtaskStart | None = None,
    goal: SearchGoal | None = None,
) -> NavigationMetrics:
    """Closest-goal scores for a live trajectory.

    A stop succeeds within `SUCCESS_RADIUS_M` horizontal metres of any target instance's
    observed bounds. Success reads the episode's own observations: an instance no capture
    recorded never scores. The optimal path for SPL and nDTW is the shortest route from the
    spawn to the closest target. An incorrect entity answer zeros SR, SPL and nDTW.

    ``start`` and ``end`` score a chained episode's subtask over the trajectory and distance
    between them, and ``goal`` names that subtask's targets; omitted, the episode's own start,
    its current pose and its mission's goal.
    """
    if goal is None and end is None and state.mission is not None:
        goal = state.mission.goal
    start = start or SubtaskStart()
    stop = end.trail if end is not None else len(state.live.pose_history)
    trajectory = [
        list(point) for point in state.live.pose_history[max(start.trail - 1, 0):stop]
        if len(point) >= 3
    ]
    metres = end.metres if end is not None else state.graph.metres
    tl = round(max(0.0, metres - start.metres), 3)
    if not trajectory:
        return for_answer(state, NavigationMetrics(tl=tl))

    grids = world.live_map_grids(state.dataset, state.house, state.body)
    routes: list[tuple[str, float, list[list[float]], TargetGeometry]] = []
    for node_id, geometry in target_geometries(state, goal).items():
        centre, bounds = geometry
        route = _target_route(scene, trajectory[0], centre, bounds, grids)
        if route["found"] and route["points"]:
            routes.append(
                (node_id, float(route["length_m"]), route["points"], geometry)
            )
    if not routes:
        return for_answer(state, NavigationMetrics(tl=tl))

    reached = {
        node_id
        for node_id, instance in state.live.instances.items()
        if benchmarks.object_distance(
            trajectory[-1], instance.position, instance.aabb_min, instance.aabb_max,
        ) <= benchmarks.SUCCESS_RADIUS_M
    }
    scores = _route_scores(trajectory, tl, routes, reached, scene, grids)
    return for_answer(state, NavigationMetrics(**scores, tl=tl))

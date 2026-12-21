"""Word and score the subtasks of a benchmark episode, whether HM3D or GOAT-Bench.

An HM3D episode, read by `agent.benchmarks.hm3d`, is one object subtask; a GOAT-Bench
episode, read by `agent.benchmarks.goat`, is the dataset's own episode: its start pose, and
its tasks in order.

Each subtask succeeds when the stop closing it leaves the body within `SUCCESS_DISTANCE_M`
geodesic metres of a goal view point, within `metrics.action_limit` actions of its own, and
SPL runs from the pose the subtask started at.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal

import a11

from agent.benchmarks import goat, hm3d, metrics
from agent.episode import goals as search
from agent.state import BenchmarkEpisode, DATA_ROOT, EpisodeState, NavigationMetrics, Subtask


#: The ``success_distance`` to the nearest goal view point, shared by both benchmarks. As
#: GOAT-Bench's ``GoatSuccess``, only a stop the player called succeeds within it.
SUCCESS_DISTANCE_M = 0.25

#: The radius reported results also score success at, as 3D-Mem's and NavHarness's GOAT-Bench
#: evaluations do: geodesic metres to the same view points. As at `SUCCESS_DISTANCE_M`, only
#: a stop the player called succeeds. Play and the stored record keep `SUCCESS_DISTANCE_M`;
#: `scored_within` rescores a stored stop at this radius.
REPORTED_SUCCESS_DISTANCE_M = 1.0


#: Where `scripts/render_goat_goals.py` keeps each GOAT-Bench image goal's picture.
GOAL_PICTURES = DATA_ROOT / "goat_goal_images"



def positions(ref: BenchmarkEpisode, house: str) -> list[int]:
    """Positions in ``house``'s episode file of the episodes ``ref`` plays, in order.

    A GOAT-Bench episode plays the tasks `goat.tasks` keeps, so the positions are those tasks'.
    An HM3D episode plays its own position.
    """
    if ref.benchmark == "goat":
        return goat.tasks(ref.split, house, ref.index)
    if ref.index >= len(hm3d.scene_file(ref.split, house)["episodes"]):
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=f"no HM3D {ref.split} episode {ref.index} in {house}",
        ).to_exception()
    return [ref.index]


def start_pose(ref: BenchmarkEpisode, house: str, chained: list[int]) -> tuple[list[float], Any]:
    """The start position and rotation of chain ``ref``, its positions ``chained``."""
    raw = (
        goat.episode(ref.split, house, ref.index) if ref.benchmark == "goat"
        else hm3d.episode(ref.split, house, chained[0])
    )
    return raw["start_position"], raw["start_rotation"]


def subtask_spec(ref: BenchmarkEpisode, house: str, position: int) -> tuple[
    Literal["object", "description", "image"], str, str, list[dict[str, Any]]
]:
    """Subtask ``position`` of chain ``ref``: its task kind, category, instruction and the
    goal instances it accepts."""
    if ref.benchmark == "goat":
        kind, category, described, goal_list = goat.task(ref.split, house, ref.index, position)
        worded = goat.PROMPTS[kind].format(category=category, described=described or category)
        return kind, category, worded, goal_list
    raw = hm3d.episode(ref.split, house, position)
    category = str(raw["object_category"])
    return "object", category, search.instruction(category), hm3d.goals(ref.split, house, raw)


def goal_camera(
    ref: BenchmarkEpisode, house: str, position: int,
) -> tuple[str, int, dict[str, Any]] | None:
    """The picture an image subtask names: its instance id, its image index and that
    ``image_goals`` entry, GOAT-Bench's camera ``position``, ``rotation``, ``hfov`` and
    ``image_dimensions``; None for another kind or benchmark."""
    if ref.benchmark != "goat":
        return None
    kind, _category, _worded, goal_list = subtask_spec(ref, house, position)
    if kind != "image" or not goal_list:
        return None
    task = goat.episode(ref.split, house, ref.index)["tasks"][position]
    image = int(task[3])
    return str(task[2]), image, goal_list[0]["image_goals"][image]


def view_points(goal_list: list[dict[str, Any]]) -> list[list[float]]:
    """The agent positions from which a goal instance is oracle-visible."""
    return [
        [float(v) for v in point["agent_state"]["position"]]
        for goal in goal_list
        for point in goal["view_points"]
    ]


def goal_picture_path(split: str, house: str, instance: str, image: int) -> Path:
    """Where image ``image`` of goal instance ``instance`` is kept, rendered once per split."""
    return GOAL_PICTURES / split / house / f"{instance}_{image}.jpg"


def goal_node_ids(node_id_by_id: dict[int, str], goal_list: list[dict[str, Any]]) -> set[str]:
    """Materialized node ids of goal instances, through a scene's semantic id table.

    An HM3D ``object_id`` is the raw category and the HM3D semantic id, as in ``freezer_2``.
    """
    return {
        node_id_by_id[semantic_id]
        for goal in goal_list
        if (semantic_id := int(str(goal["object_id"]).rsplit("_", 1)[-1])) in node_id_by_id
    }


def subtask_goals(state: EpisodeState, subtask: Subtask) -> list[dict[str, Any]]:
    """The goal instances ``subtask`` of a benchmark episode accepts."""
    assert state.benchmark_episode is not None
    return subtask_spec(state.benchmark_episode, state.house, subtask.episode)[3]


def actions_spent(state: EpisodeState) -> int:
    """The episode's robot actions: motion, and one stop per closed subtask."""
    closed = sum(subtask.end is not None for subtask in state.subtasks)
    return metrics.actions_taken(state) + closed


def score(
    state: EpisodeState, scene: Any, subtask: Subtask, value: NavigationMetrics
) -> NavigationMetrics:
    """``value`` with SR and SPL for the stop closing ``subtask``.

    The trajectory runs from the subtask's start pose to the pose its `finish` ran at, and the
    stop is that `finish`'s action. A stop past the subtask's own action limit fails, and so
    does a subtask its controller closed, at its last tool call or on a stall. View points are
    snapped to the navmesh first: the dataset stores them up to 0.15 m below the surface a body
    stands on, and the geodesic distance counts that height.
    """
    start, end = subtask.start, subtask.end
    assert start is not None and end is not None
    actions = end.actions - start.actions + 1
    snapped = [
        scene.snap(point) for point in view_points(subtask_goals(state, subtask))
    ]
    points = [point for point in snapped if all(math.isfinite(axis) for axis in point)]
    trajectory = [
        list(point) for point in state.live.pose_history[max(start.trail - 1, 0):end.trail]
        if len(point) >= 3
    ]
    tl = round(max(0.0, end.metres - start.metres), 3)
    if not points or not trajectory:
        return value.model_copy(update={
            "sr": 0.0, "spl": 0.0, "tl": tl, "robot_actions": actions,
        })
    shortest = scene.goal_distance(trajectory[0], points)
    remaining = scene.goal_distance(trajectory[-1], points)
    success, spl = scored_within(
        state, subtask, remaining, shortest, tl, SUCCESS_DISTANCE_M,
    )
    return value.model_copy(update={
        "sr": success,
        "spl": spl,
        "tl": tl,
        "shortest_path_m": round(shortest, 3) if shortest is not None else None,
        "goal_distance_m": round(remaining, 3) if remaining is not None else None,
        "robot_actions": actions,
    })


def scored_within(
    state: EpisodeState,
    subtask: Subtask,
    remaining: float | None,
    shortest: float | None,
    tl: float,
    radius: float,
) -> tuple[float, float]:
    """SR and SPL of ``subtask``'s stop ``remaining`` geodesic metres from its nearest goal view
    point, succeeding within ``radius`` and the subtask's action and step limits.

    ``shortest`` is the distance from the subtask's start pose and ``tl`` the metres it walked.
    Only a subtask the player closed with `finish` succeeds, as GOAT-Bench's ``GoatSuccess``
    requires the stop.
    """
    start, end = subtask.start, subtask.end
    assert start is not None and end is not None
    success = float(
        remaining is not None
        and remaining < radius
        and end.actions - start.actions + 1 <= metrics.action_limit(state)
        and not metrics.subtask_over_budget(start, end)
        and subtask.mission.closed_by == "model"
    )
    if shortest is None:
        return success, 0.0
    denominator = max(shortest, tl)
    return success, round(success if denominator == 0.0 else success * shortest / denominator, 6)


def score_episode(state: EpisodeState, scene: Any) -> None:
    """Score every closed subtask of a finished chained episode, and the episode beside them.

    Each subtask's `navigation_metrics` reads its own start and end counters and its own goal,
    so a call after play reproduces what each `finish` left. The episode's own
    `navigation_metrics` averages SR and SPL over every subtask, a skipped one scoring 0, and
    nDTW over the subtasks that carry one: a closed subtask whose goal binds a reachable target.
    """
    for subtask in state.subtasks:
        if subtask.start is not None and subtask.end is not None:
            subtask.navigation_metrics = score(
                state, scene, subtask, metrics.score(
                    state, scene, subtask.start, subtask.end, subtask.mission.goal,
                ),
            )
    scores = [subtask.navigation_metrics for subtask in state.subtasks]
    ndtw = [value.ndtw for value in scores if value and value.ndtw is not None]
    state.navigation_metrics = NavigationMetrics(
        sr=round(sum(value.sr or 0.0 for value in scores if value) / len(scores), 6),
        spl=round(sum(value.spl or 0.0 for value in scores if value) / len(scores), 6),
        ndtw=round(sum(ndtw) / len(ndtw), 6) if ndtw else None,
        tl=round(max(0.0, state.graph.metres), 3),
        robot_actions=actions_spent(state),
    )


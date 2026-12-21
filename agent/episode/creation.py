"""Create an episode, binding a benchmark episode's goal to house nodes."""

from __future__ import annotations

from typing import Any

import a11
from a11 import status as a11_status

from agent import sim as sim_package
from agent.sim import sim as live_sim
from agent.sim import world
from agent.episode import goals
from agent.benchmarks import chains, metrics
from agent.state import (
    BenchmarkEpisode, chain_instruction, EpisodeState, GraphState, LiveState, Mission, Subtask,
    SubtaskStart,
)


def new_episode(
    dataset: str,
    house: str,
    seed: int,
    instruction: str = "",
    floor_index: int | None = None,
    tag: str | None = None,
    batch_seed: int | None = None,
    benchmark_episode: BenchmarkEpisode | None = None,
) -> EpisodeState:
    """A fresh episode placed on ``house``'s own navmesh, reproducible for ``seed``.

    The pathfinder is seeded, so one seed always places the agent in one spot. Without a
    ``floor_index`` the same seed picks the floor, so a house's floors are played about equally
    across seeds.

    ``instruction`` stays open vocabulary and binds no goal; only a benchmark episode carries
    one. Blank, the episode is played for coverage.

    ``benchmark_episode`` opens the house at that HM3D episode's start pose with one `Subtask`,
    or at a GOAT-Bench episode's start with one per task. The first is the mission. An
    ``instruction``, if given, must be `chain_instruction` of those subtasks.
    """
    body = metrics.BODY if benchmark_episode is not None else sim_package.DEFAULT_BODY
    grids = world.live_map_grids(dataset, house, body)
    pose = None
    chained: list[int] = []
    if benchmark_episode is not None:
        chained = chains.positions(benchmark_episode, house)
        pose = chains.start_pose(benchmark_episode, house, chained)
    if floor_index is not None and floor_index >= len(grids):
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=(
                f"floor {floor_index} does not exist in {dataset}/{house}; the house has"
                f" {len(grids)} floor(s)"
            ),
        ).to_exception()
    placed, selected_floor, floor_rooms = _live_target_scope(
        dataset, house, seed, floor_index, pose, body,
    )
    if pose is not None and floor_index is not None and selected_floor != floor_index:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=f"the benchmark start is on floor {selected_floor}, not {floor_index}",
        ).to_exception()
    # The body stands nowhere named until the first capture segments the floor around it:
    # a live house's rooms are read off its own survey, and there is none yet.
    subtasks: list[Subtask] = []
    active = 0
    if benchmark_episode is not None:
        subtasks = _subtasks(dataset, house, benchmark_episode, chained, floor_rooms, body)
        wanted = chain_instruction(subtasks)
        if instruction.strip() and instruction.strip() != wanted:
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT,
                message=f"benchmark episode {benchmark_episode.index} asks {wanted!r}",
            ).to_exception()
        if not subtasks:
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT,
                message=f"benchmark episode {benchmark_episode.index} has no subtask",
            ).to_exception()
        subtasks[active].start = SubtaskStart()
        mission = subtasks[active].mission.model_copy(deep=True)
    else:
        mission = Mission(instruction=instruction.strip())
    return EpisodeState(
        dataset=dataset,
        house=house,
        seed=seed,
        tag=tag,
        batch_seed=batch_seed,
        benchmark_episode=benchmark_episode,
        subtasks=subtasks,
        active_subtask=active,
        mission=mission,
        graph=GraphState(location=""),
        live=LiveState(
            floor_index=selected_floor,
            position=placed["position"],
            rotation=placed["rotation"],
            pose_history=[placed["position"]],
            body=body,
        ),
    )


def _subtasks(
    dataset: str,
    house: str,
    ref: BenchmarkEpisode,
    chained: list[int],
    floor_rooms: set[str],
    body: str,
) -> list[Subtask]:
    """One `Subtask` per subtask of episode ``ref`` at ``chained`` positions, in order.

    Every subtask is played, as GOAT-Bench plays them: one with no route to its goal fails
    when it closes. A subtask's goal names its instances in the start floor's rooms, or none
    where the scene's regions place no instance there.
    """
    # `agent.sim.session` imports `agent.episode`, so it loads on use.
    from agent.sim import session as live_session  # noqa: PLC0415

    scene = live_session.scene_for(dataset, house, body=body)
    found: list[Subtask] = []
    for position in chained:
        kind, category, worded, goal_list = chains.subtask_spec(ref, house, position)
        mission = Mission(instruction=worded)
        instances = chains.goal_node_ids(scene.node_id_by_id, goal_list)
        try:
            mission.goal = goals.bind(dataset, house, category, instances, floor_rooms)
        except a11_status.StatusException as error:
            if error.status.code != a11.StatusCode.INVALID_ARGUMENT:
                raise
        found.append(Subtask(episode=position, task=kind, mission=mission))
    return found


def _live_target_scope(
    dataset: str,
    house: str,
    seed: int,
    floor_index: int | None,
    pose: tuple[list[float], list[float]] | None = None,
    body: str = sim_package.DEFAULT_BODY,
) -> tuple[
    dict[str, Any],
    int,
    set[str],
]:
    """The seeded live pose, its floor and the rooms on that floor."""
    _scene, placed = live_start_pose(
        dataset, house, seed, floor_index, pose, body,
    )
    grids = world.live_map_grids(dataset, house, body)
    selected_floor = live_sim.floor_for(grids, placed["position"][1])
    floor_rooms = {
        room
        for room in world.room_ids(dataset, house)
        if selected_floor in world.region_floors(dataset, house, room)
    }

    return placed, selected_floor, floor_rooms


def live_start_pose(
    dataset: str,
    house: str,
    seed: int,
    floor_index: int | None,
    pose: tuple[list[float], list[float]] | None = None,
    body: str = sim_package.DEFAULT_BODY,
) -> tuple[Any, dict[str, Any]]:
    """Place one live seed, or the given pose.

    Batch planning calls the same operation before publishing a plan, so every planned live
    start is known to be reproducible by episode creation. A ``pose`` of position and habitat
    quaternion coefficients places the body there instead of at the seeded point. ``body``
    names the `sim_package.BODIES` entry whose navmesh places it.
    """
    # `agent.sim.session` imports `agent.episode`, so it loads on use.
    from agent.sim import session as live_session  # noqa: PLC0415

    scene = live_session.scene_for(dataset, house, body=body)
    if pose is not None:
        return scene, scene.place_at(*pose)
    return scene, scene.place_start(seed, floor_index)


# ── The standing hypothesis ─────────────────────────────────────────────────

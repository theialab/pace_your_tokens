"""Hold the open scene for the process, and fold each capture into the episode that took it.

**The scene.** `agent.sim.sim.Scene` measures 1.9 s to open on an M5 Max. `scene_for`
keeps one loaded mesh and GL context open at a time. `finish` calls `release_scene`.

**The fold.** `absorb` grows the per-cell semantic layer a map draws and, from the same capture,
the instances, the entered regions and the frontiers `agent.mapping.wire.live_graph`
reads. Both halves live on `agent.state.EpisodeState`, so a survey is part of the
episode's record. It survives a restart, is archived with its steps, and
a map renders it from the record alone.

`agent.sim.runtime` retains the tally behind each per-cell winner and the frames of the
newest capture. A cell settles on the
class with the most pixel evidence across every capture that landed on it; the record keeps the
winner, and `runtime.Votes` keeps the counts in an episode-scoped process cache. A
restart therefore keeps every cell's class and loses the evidence behind it, so the next
capture to land on a cell wins it on its own count.
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np

from baselines.msgnav import perception
from agent.mapping import nav
from agent.sim import world
from agent.episode import moves as episode_moves
from agent.mapping import areas, frontier, projection
from agent.sim import BODIES, CAMERA_RIGS, DEFAULT_BODY, runtime, sim
from agent.mapping.floor_paths import FloorPaths, navmesh_obstacles, routing_cells, walked_cells
from agent.state import (
    EpisodeState, LiveArea, LiveInstance, Frontier, instance_label, is_frontier_ref,
)


def visible_instance_ids(
    state: EpisodeState, capture: projection.Capture
) -> list[str]:
    """Instance ids this capture rendered and the episode has recorded."""
    return sorted(
        instance.node_id
        for instance in capture.instances
        if instance.node_id in state.live.instances
    )


def scene_for(
    dataset: str, house: str, rig: str | None = None, body: str = DEFAULT_BODY,
) -> sim.Scene:
    """The open scene for ``house`` with rig ``rig`` and ``body``'s navmesh. Open it, and close
    any other one first.

    ``rig`` is the episode's `LiveState.camera_rig` wherever sensors render; None accepts the
    open scene's rig, for placement and routing alone. ``body`` is the episode's
    `LiveState.body`, which every movement, placement and route reads.
    """
    return runtime.runtimes.scene_for(dataset, house, rig, body)


@contextmanager
def using_scene(
    dataset: str, house: str, rig: str | None = None, body: str = DEFAULT_BODY,
) -> Iterator[sim.Scene]:
    """Keep the selected scene open across a paced operation."""
    scene = scene_for(dataset, house, rig, body)
    with runtime.runtimes.retaining_scene(scene):
        yield scene


def detector(episode_id: str, state: EpisodeState) -> sim.Detect:
    """What an episode's captures read objects through: the YOLO-World + SAM detector in
    `baselines.msgnav.perception` under ``detector`` perception, `no_objects` under
    ``no detector``.
    """
    if state.live.perception == "no detector":
        return no_objects
    return perception.detector(episode_id, state)


def perception_pending(state: EpisodeState) -> bool:
    """Whether an episode's captures read the detector and its service does not answer yet,
    so the first capture would wait for `ensure_perception`."""
    return state.live.perception != "no detector" and not perception.healthy()


def ensure_perception() -> None:
    """Start this process's perception service where it does not answer, and wait for its
    models; see `baselines.msgnav.perception.ensure_service`."""
    perception.ensure_service()


def no_objects(_rgb: Any, depth: Any, _pose: Any, _position: list[float]) -> sim.Detections:
    """A detection of nothing: `sim.Scene.capture` then classes every return as floor, wall or
    other object by its height and keeps the colour frame."""
    return sim.Detections(ids=np.zeros(depth.shape[:2], dtype=np.int32), categories={}, prefix="")


def sensor_frames(
    dataset: str,
    house: str,
    position: list[float],
    rotation: list[float],
) -> dict[str, bytes] | None:
    """Render at a pose without opening a simulator this process does not already hold."""
    return runtime.runtimes.sensor_frames(dataset, house, position, rotation)


def elapsed_s(dataset: str, house: str) -> float | None:
    """Seconds since this process opened ``house``.

    ``None`` where the process holds no scene, or holds another house. A restart starts the
    clock again, and a step that opens the scene reads a value near zero.
    """
    return runtime.runtimes.elapsed_s(dataset, house)


def release_scene() -> bool:
    """Close the open scene. Reports whether there was one."""
    return runtime.runtimes.release_scene()


def votes_for(episode_id: str) -> runtime.Votes:
    """The tally behind ``episode_id``'s per-cell classes, started where there is none."""
    return runtime.runtimes.votes_for(episode_id)


LatestCapture = runtime.LatestCapture


def remember_capture(episode_id: str, latest: LatestCapture) -> None:
    """Keep one capture's render as the last thing the sensors saw."""
    runtime.runtimes.remember_capture(episode_id, latest)


def latest_capture(episode_id: str) -> LatestCapture | None:
    """The newest capture's render, left where it is. ``None`` where the process holds none."""
    return runtime.runtimes.latest_capture(episode_id)


LivePose = runtime.LivePose


def remember_pose(episode_id: str, pose: LivePose) -> LivePose:
    """Keep one pose as where the body stands, and stamp it with the next sequence number."""
    return runtime.runtimes.remember_pose(episode_id, pose)


def latest_pose(episode_id: str) -> LivePose | None:
    """The newest pose, left where it is. ``None`` where the process holds none."""
    return runtime.runtimes.latest_pose(episode_id)


def remember_route(episode_id: str, route: list[list[float]]) -> None:
    """Publish the navmesh route being walked, or clear it with an empty list."""
    runtime.runtimes.remember_route(episode_id, route)


def latest_route(episode_id: str) -> list[list[float]]:
    """The route being walked now, or an empty route where the body stands still."""
    return runtime.runtimes.latest_route(episode_id)


def release_votes(episode_id: str) -> bool:
    """Drop one episode's transient live resources. Reports whether there was a tally."""
    return runtime.runtimes.release(episode_id)


#: Wall cells the opening-turn move must see before the episode frame turns to their axis.
ALIGN_MIN_WALL_CELLS = 150

#: Grid cells per bin when a wall direction's projections are counted.
ALIGN_BIN_CELLS = 2

#: Wall cells sampled when the wall direction is searched.
ALIGN_SAMPLE_CELLS = 4000


def wall_heading(grid: dict[str, int | float], wall_cells: set[int], facing: float) -> float | None:
    """The wall axis nearest ``facing``, a heading in the world's XZ plane, or ``None``.

    Walls of a house run along two perpendicular directions. Each whole degree in [0, 90) is
    scored by how sharply the wall cells' projections onto it and its perpendicular bunch into
    bins; the best one and its three quarter turns are the wall axes. Fewer than
    `ALIGN_MIN_WALL_CELLS` cells give ``None``.
    """
    if len(wall_cells) < ALIGN_MIN_WALL_CELLS:
        return None
    width = int(grid["gw"])
    cells = sorted(wall_cells)
    cells = cells[:: max(1, len(cells) // ALIGN_SAMPLE_CELLS)]
    points = [(cell % width, cell // width) for cell in cells]
    best_angle, best_score = 0.0, -1
    for degrees in range(90):
        angle = math.radians(degrees)
        cos, sin = math.cos(angle), math.sin(angle)
        along: Counter[int] = Counter()
        across: Counter[int] = Counter()
        for col, row in points:
            along[int((col * cos + row * sin) // ALIGN_BIN_CELLS)] += 1
            across[int((row * cos - col * sin) // ALIGN_BIN_CELLS)] += 1
        score = sum(n * n for n in along.values()) + sum(n * n for n in across.values())
        if score > best_score:
            best_angle, best_score = angle, score
    # A grid direction (cos a, sin a) in (x, z) faces atan2(x, z), sim.heading_of's angle.
    axis = math.pi / 2 - best_angle
    quarter = round((facing - axis) / (math.pi / 2))
    heading = axis + quarter * math.pi / 2
    return math.atan2(math.sin(heading), math.cos(heading))


def _align_frame(state: EpisodeState, grid: dict[str, int | float], wall_cells: set[int]) -> None:
    """Turn an unaligned episode frame to its wall axis before the model's first round."""
    origin = state.live.origin
    if origin is None or origin.aligned or state.model_tool_call_rounds:
        return
    heading = wall_heading(grid, wall_cells, origin.heading)
    if heading is not None:
        state.live.origin = origin.model_copy(update={"heading": heading, "aligned": True})


def absorb(
    episode_id: str,
    state: EpisodeState,
    capture: projection.Capture,
    grid: dict[str, int | float],
    rebuild_topology: bool = True,
) -> EpisodeState:
    """Fold one capture into ``state``'s survey, and return the state.

    The capture's pose and floor determine its assignment even when processing follows a move.

    With ``rebuild_topology``, the three cell sets re-segment the floor into areas, each instance
    lands in the area its own depth samples fall in, each object's supporter is found from
    observed footprints and heights, and one frontier pass gives every area its frontiers. A walk accumulates route captures with this false and rebuilds from all of them in
    its terminal observation. Nothing here reads an annotated region.
    """
    votes = votes_for(episode_id)
    state.live.captures += 1
    floor = capture.floor_index
    semantic = state.live.evidence.semantic.setdefault(floor, {})
    wall_cells = state.live.evidence.wall_cells.setdefault(floor, set())
    nav_wall_cells = state.live.evidence.nav_wall_cells.setdefault(floor, set())
    floor_cells = state.live.evidence.floor_cells.setdefault(floor, set())
    free_cells = state.live.evidence.free_cells.setdefault(floor, set())
    wall_cells.update(capture.wall_cells)
    free_cells.update(capture.free_cells)
    nav_wall_cells.update(capture.nav_wall_cells)
    floor_cells.update(capture.floor_cells)
    evidence = state.live.evidence
    evidence.sight_cells.setdefault(floor, set()).update(capture.sight_cells)
    evidence.shadow_cells.setdefault(floor, set()).update(capture.shadow_cells)
    # A body-height return establishes ground at that XZ cell even when furniture or a wall
    # hides the floor itself. Walls remain excluded by `areas.segment`; furniture fills holes.
    floor_cells.update(nav_wall_cells)
    _align_frame(state, grid, wall_cells)
    if state.live.vocabulary:
        searched = evidence.vocabulary_cells.setdefault(floor, {})
        searched.update(dict.fromkeys(
            (*capture.floor_cells, *capture.nav_wall_cells), len(state.live.vocabulary)
        ))
    floor_instance_ids = {
        seen.node_id
        for seen in capture.instances
        if world.surface_kind(seen.category) == "floor"
    }
    instance_cells: dict[str, set[int]] = {}
    for vote in capture.votes:
        cell = cell_of(grid, vote.x, vote.z)
        if cell < 0:
            continue
        semantic[cell] = votes.add(floor, cell, vote.klass, vote.pixels)
        if vote.node_id:
            instance_cells.setdefault(vote.node_id, set()).add(cell)
            if vote.node_id in floor_instance_ids:
                floor_cells.add(cell)
    if rebuild_topology:
        state.live.areas[floor] = resegment(state, grid, floor)
        _register_areas(state, grid, floor, capture.position)
    cell_area = areas.index(state.live.areas.get(floor) or [])
    for seen in capture.instances:
        known = state.live.instances.get(seen.node_id)
        observed_cells = instance_cells.get(seen.node_id, set())
        sight = (
            ray_cells(grid, capture.position, observed_cells)
            if world.surface_kind(seen.category) is None else set()
        )
        if known is None:
            state.live.instances[seen.node_id] = LiveInstance(
                node_id=seen.node_id,
                category=seen.category,
                labels=list(seen.labels),
                label=instance_label(state.live.instances, seen.category),
                surface_kind=world.surface_kind(seen.category),
                evidence_cells={floor: sorted(observed_cells)} if observed_cells else {},
                sight_cells={floor: sorted(sight)} if sight else {},
                pixels=seen.pixels,
                position=list(seen.position),
                aabb_min=list(seen.aabb_min),
                aabb_max=list(seen.aabb_max),
                seen_captures=[state.live.captures],
            )
        else:
            known.pixels += seen.pixels
            known.captures += 1
            if state.live.captures not in known.seen_captures:
                known.seen_captures.append(state.live.captures)
            if seen.labels:
                known.labels = list(seen.labels)
            if observed_cells:
                known.evidence_cells[floor] = sorted(
                    set(known.evidence_cells.get(floor, [])) | observed_cells
                )
            if sight:
                known.sight_cells[floor] = sorted(
                    set(known.sight_cells.get(floor, [])) | sight
                )
            # The observed extent only grows: each capture sees at most what the instance
            # actually spans, so the union across captures approaches its real bounds.
            if seen.aabb_min and seen.aabb_max:
                if known.aabb_min and known.aabb_max:
                    known.aabb_min = [min(a, b) for a, b in zip(known.aabb_min, seen.aabb_min)]
                    known.aabb_max = [max(a, b) for a, b in zip(known.aabb_max, seen.aabb_max)]
                else:
                    known.aabb_min = list(seen.aabb_min)
                    known.aabb_max = list(seen.aabb_max)
    _place_instances(state, grid, cell_area, floor)
    _record_supporters(state, floor, observe=rebuild_topology)
    _rehome_revealed(state)
    if rebuild_topology:
        _refresh_frontiers(
            state, grid, floor, state.live.areas[floor], floor_cells, nav_wall_cells,
        )
    # Reassign mappings to invoke `EpisodeState` assignment validation.
    state.live.evidence.semantic = {floor: dict(layer) for floor, layer in state.live.evidence.semantic.items()}
    state.live.evidence.wall_cells = {floor: set(layer) for floor, layer in state.live.evidence.wall_cells.items()}
    state.live.evidence.nav_wall_cells = {
        floor: set(layer) for floor, layer in state.live.evidence.nav_wall_cells.items()
    }
    state.live.evidence.floor_cells = {floor: set(layer) for floor, layer in state.live.evidence.floor_cells.items()}
    state.live.evidence.free_cells = {floor: set(layer) for floor, layer in state.live.evidence.free_cells.items()}
    evidence.sight_cells = {floor: set(layer) for floor, layer in evidence.sight_cells.items()}
    evidence.shadow_cells = {floor: set(layer) for floor, layer in evidence.shadow_cells.items()}
    evidence.vocabulary_cells = {
        floor: dict(layer) for floor, layer in evidence.vocabulary_cells.items()
    }
    state.live.instances = dict(state.live.instances)
    state.live.openings = dict(state.live.openings)
    state.live.areas = dict(state.live.areas)
    return state


def resegment(state: EpisodeState, grid: dict[str, Any], floor_index: int) -> list[LiveArea]:
    """Segment observed floor with IPA Voronoi and reconcile area references."""
    passable = walked_sight_cells(state, grid, floor_index)
    evidence = (
        sorted(grid.items()),
        sorted(state.live.evidence.floor_cells.get(floor_index, set())),
        sorted(state.live.evidence.wall_cells.get(floor_index, set())),
        sorted(passable),
    )
    digest = hashlib.sha256(repr(evidence).encode()).hexdigest()
    if (state.live.segmentation_inputs.get(floor_index) == digest
            and floor_index in state.live.areas):
        found = list(state.live.areas[floor_index])
        _reconcile_walked_areas(state, grid, found)
        return found
    known = list(state.live.areas.get(floor_index) or [])
    found = areas.segment(
        grid,
        floor_index,
        set(state.live.evidence.floor_cells.get(floor_index, set())),
        set(state.live.evidence.wall_cells.get(floor_index, set())),
        known=known,
        passable=passable,
    )
    _name_spawn_area(state, grid, known, found)
    _reconcile_area_refs(state, known, found, floor_index)
    _reconcile_walked_areas(state, grid, found)
    state.live.segmentation_inputs[floor_index] = digest
    return found


def walked_sight_cells(state: EpisodeState, grid: dict[str, Any], floor_index: int) -> set[int]:
    """Unsurveyed pockets the body walked into whose every cell a capture saw across.

    Consecutive ``live.pose_history`` points on the floor join into segments swept at the
    body radius. From each swept cell without floor or wall evidence, a 4-connected pocket
    of such cells qualifies when every cell lies in ``sight_cells`` and none obstructs.
    """
    evidence = state.live.evidence if state.live else None
    sight = evidence.sight_cells.get(floor_index, set()) if evidence else set()
    if not sight:
        return set()
    surveyed = (set(evidence.floor_cells.get(floor_index, set()))
                | set(evidence.wall_cells.get(floor_index, set())))
    blocked = set(evidence.nav_wall_cells.get(floor_index, set()))
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    voxel = float(grid["voxel_m"])
    reach = int(BODIES[state.body].radius_m / voxel)
    disk = [(d_row, d_col) for d_row in range(-reach, reach + 1)
            for d_col in range(-reach, reach + 1) if d_row * d_row + d_col * d_col <= reach * reach]
    width, height = int(grid["gw"]), int(grid["gh"])
    walked = set()
    trail = sim.floor_trail(grids, floor_index, state.live.pose_history)
    for start, end in zip(trail, trail[1:]):
        if start is None or end is None:
            continue
        samples = max(1, math.ceil(math.dist(start[::2], end[::2]) / voxel))
        for index in range(samples + 1):
            fraction = index / samples
            centre = cell_of(grid, start[0] + (end[0] - start[0]) * fraction,
                             start[2] + (end[2] - start[2]) * fraction)
            if centre < 0:
                continue
            row, col = divmod(centre, width)
            walked.update((row + d_row) * width + col + d_col for d_row, d_col in disk
                          if 0 <= col + d_col < width and 0 <= row + d_row < height)
    passable: set[int] = set()
    rejected: set[int] = set()
    for seed in walked - surveyed - passable - rejected:
        pocket, frontier, open_pocket = {seed}, [seed], True
        while frontier:
            cell = frontier.pop()
            if cell not in sight or cell in blocked:
                open_pocket = False
                break
            row, col = divmod(cell, width)
            for near_row, near_col in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1)):
                near = near_row * width + near_col
                if (0 <= near_row < height and 0 <= near_col < width
                        and near not in surveyed and near not in pocket):
                    pocket.add(near)
                    frontier.append(near)
        (passable if open_pocket else rejected).update(pocket)
    return passable


def _reconcile_area_refs(
    state: EpisodeState, known: list[LiveArea], found: list[LiveArea], floor_index: int = 0,
) -> None:
    """Move current graph evidence to surviving areas after a merge."""
    current = {area.id for area in found}
    stale = {area.id for area in known} - current
    successors: dict[str, str] = {}
    for previous in known:
        if previous.id in current:
            continue
        old_cells = set(previous.cells or previous.core)
        successor = max(
            found,
            key=lambda area: len(old_cells & set(area.cells)),
            default=None,
        )
        if successor is None or not old_cells.intersection(successor.cells):
            state.graph.area_names.pop(previous.id, None)
            state.graph.area_aliases = {
                alias: raw for alias, raw in state.graph.area_aliases.items()
                if raw != previous.id
            }
            continue
        successors[previous.id] = successor.id
        carried = state.graph.area_names.pop(previous.id, None)
        if carried is not None:
            held = state.graph.area_names.get(successor.id)
            if held is None:
                state.graph.area_names[successor.id] = carried
            else:
                held.inherited.extend([carried.model_copy(update={"inherited": []}),
                                       *carried.inherited])
        for alias, raw in state.graph.area_aliases.items():
            if raw == previous.id:
                state.graph.area_aliases[alias] = successor.id

    for instance in state.live.instances.values():
        if instance.room in stale:
            instance.room = successors.get(instance.room, "")
    _rehome_revealed(state)
    active = current | {
        area.id
        for other_floor, floor_areas in state.live.areas.items()
        if other_floor != floor_index
        for area in floor_areas
    }
    occupied = {state.graph.location} if state.graph.location in state.graph.visited_rooms else set()
    state.graph.visited_rooms = ({
        successors.get(room, room) for room in state.graph.visited_rooms
        if room not in stale or room in successors
    } & active) | occupied
    state.graph.concluded_rooms -= stale
    state.live.settled_rooms -= stale | set(successors.values())
    state.live.no_frontier_rooms -= stale | set(successors.values())


def _name_spawn_area(
    state: EpisodeState, grid: dict[str, Any], known: list[LiveArea], found: list[LiveArea],
) -> None:
    """Name `episode_moves.SPAWN` a new area forming under a body still standing there.

    Every other area keeps the id `areas.segment` matched to its cells, wherever the body is.
    """
    position = list(state.live.position or [])
    held = {area.id for area in known}
    if (state.graph.location != episode_moves.SPAWN or episode_moves.SPAWN in held
            or len(position) < 3):
        return
    holding = areas.holding(
        grid, areas.index(found), cell_of(grid, position[0], position[2]),
    )
    here = next((area for area in found if area.id == holding), None)
    if here is None or here.id in held:
        return
    here.id = episode_moves.SPAWN
    found.sort(key=lambda area: area.id)


def _reconcile_walked_areas(
    state: EpisodeState, grid: dict[str, Any], found: list[LiveArea]
) -> None:
    """Project the recorded trajectory through the current area segmentation.

    Later captures can expose a boundary across ground the body already traversed. Replaying
    the trail records that crossing without turning its unsensed cells into floor evidence.
    """
    holding = areas.index(found)
    route = list(state.live.pose_history)
    position = list(state.live.position or [])
    if len(position) >= 3 and (not route or route[-1] != position):
        route.append(position)
    walked: list[str] = []
    for pose in route:
        if len(pose) < 3:
            continue
        room = holding.get(cell_of(grid, pose[0], pose[2]), "")
        if room and (not walked or walked[-1] != room):
            walked.append(room)
    for room in walked:
        state.graph.visited_rooms.add(room)
        episode_moves.register_area(state, room)
    state.graph.traversed_edges = {
        tuple(sorted((left, right)))
        for left, right in zip(walked, walked[1:])
        if left != right
    }


def _register_areas(
    state: EpisodeState,
    grid: dict[str, Any],
    floor_index: int,
    position: list[float],
) -> None:
    """Give every current area a display id, with the body's area first."""
    found = list(state.live.areas.get(floor_index) or [])
    holding = areas.holding(
        grid,
        areas.index(found),
        cell_of(grid, position[0], position[2]) if len(position) >= 3 else -1,
    )
    episode_moves.register_areas(
        state, holding, [area.id for area in found if area.id != holding],
    )


def _rehome_revealed(state: EpisodeState) -> None:
    """Keep each revealed instance under its current area, or unplaced."""
    homes: dict[str, list[str]] = {}
    recorded = {
        node_id: room
        for room, node_ids in state.live.revealed_ids.items()
        for node_id in node_ids
    }
    for node_id, old_room in recorded.items():
        instance = state.live.instances.get(node_id)
        room = instance.room if instance is not None else old_room
        homes.setdefault(room, []).append(node_id)
    state.live.revealed_ids = {
        room: sorted(set(node_ids)) for room, node_ids in homes.items()
    }


def _place_instances(
    state: EpisodeState,
    grid: dict[str, Any],
    cell_area: dict[int, str],
    floor_index: int = 0,
) -> None:
    """File instances under the area containing their projected semantic evidence.

    Area ownership floods from surveyed floor through its observed wall boundary. Evidence on
    that boundary, or immediately beside surveyed floor, belongs to the containing area.
    New evidence across unknown space remains unplaced. A previously placed instance keeps its
    last confirmed area until evidence places it in another one; a partial re-segmentation does
    not disprove that containment. An object geometrically on an observed floor plane inherits
    that plane's area. Records predating cell evidence retain position placement.
    """
    containment = areas.containment_index(
        grid, cell_area, set(state.live.evidence.wall_cells.get(floor_index, set()))
    )
    width, height = int(grid["gw"]), int(grid["gh"])
    for instance in state.live.instances.values():
        evidence = instance.evidence_cells.get(floor_index, set())
        if evidence:
            held = Counter(
                containment[cell] for cell in evidence if cell in containment
            )
            if not held:
                held = Counter(
                    room
                    for cell in evidence
                    if (room := areas.holding(grid, cell_area, cell, reach=1))
                )
            if not held:
                held = Counter(
                    room
                    for cell in evidence
                    for d_row, d_col in ((-1, -1), (-1, 1), (1, -1), (1, 1))
                    if 0 <= (row := cell // width) + d_row < height
                    and 0 <= (col := cell % width) + d_col < width
                    if (
                        room := cell_area.get(
                            (row + d_row) * width + col + d_col, ""
                        )
                    )
                )
            if held:
                instance.room = min(held, key=lambda room: (-held[room], room))
            continue
        if instance.evidence_cells:
            continue
        if not instance.position:
            continue
        cell = cell_of(grid, instance.position[0], instance.position[2])
        if room := areas.holding(grid, cell_area, cell):
            instance.room = room

    for instance in state.live.instances.values():
        if (
            instance.room
            or instance.surface_kind != "floor"
            or floor_index not in instance.evidence_cells
            or not instance.position
        ):
            continue
        cell = cell_of(grid, instance.position[0], instance.position[2])
        if room := areas.holding(grid, cell_area, cell):
            instance.room = room

    floor_ids = {
        node_id
        for node_id, instance in state.live.instances.items()
        if instance.surface_kind == "floor"
        and instance.room
        and floor_index in instance.evidence_cells
    }
    unplaced_ids = {
        node_id
        for node_id, instance in state.live.instances.items()
        if not instance.room
        and instance.surface_kind is None
        and floor_index in instance.evidence_cells
    }
    if not floor_ids or not unplaced_ids:
        return
    supporter_of = nav._floor_supporters(state, floor_ids | unplaced_ids)
    for node_id, supporter in supporter_of.items():
        state.live.instances[node_id].room = state.live.instances[supporter].room


def _record_supporters(
    state: EpisodeState, floor_index: int, observe: bool = True,
) -> None:
    """Persist observed support and file each support chain under one area.

    With ``observe``, every placeable object's supporter is found again from the observed
    footprints and heights, and an object no contact holds keeps none; without it, the
    chains follow the supporters already recorded. A chain runs from an object up through its supporters to the first floor, or to a supporter
    with none. Every object on it takes the area of that top supporter; where the top supporter
    is unplaced, the chain takes the area of its lowest-sorted placed member. A floor holds
    objects across areas and ends a chain without joining it.
    """
    node_ids = {
        node_id
        for node_id, instance in state.live.instances.items()
        if floor_index in instance.evidence_cells
    }
    if observe:
        found = nav._physical_supporters(state, floor_index, node_ids)  # noqa: SLF001
        for node_id in node_ids:
            instance = state.live.instances[node_id]
            if instance.surface_kind is None:
                instance.supporter = found.get(node_id, "")

    def top_of(node_id: str) -> str:
        visited = {node_id}
        while True:
            supporter_id = state.live.instances[node_id].supporter
            supporter = state.live.instances.get(supporter_id or "")
            if supporter is None or supporter.surface_kind == "floor" or supporter_id in visited:
                return node_id
            visited.add(supporter_id)
            node_id = supporter_id

    chains: dict[str, list[str]] = {}
    for node_id in sorted(node_ids):
        if state.live.instances[node_id].surface_kind is None:
            chains.setdefault(top_of(node_id), []).append(node_id)
    for top_id, members in chains.items():
        top = state.live.instances[top_id]
        placed = [state.live.instances[m].room for m in members if state.live.instances[m].room]
        room = top.room or (placed[0] if placed else "")
        if not room:
            continue
        for member in members:
            state.live.instances[member].room = room
        if top.surface_kind is None:
            top.room = room


#: Metres past the body's radius within which a crossing passes through an opening's cells.
FRONTIER_CROSSING_M = 0.5


def cells_distance(grid: dict, cells: list[int], position: list[float]) -> float:
    """Horizontal metres from world ``position`` to the nearest of ``cells``' centres."""
    width, voxel = int(grid["gw"]), float(grid["voxel_m"])
    return min(
        math.hypot(
            float(grid["min_x"]) + (cell % width + 0.5) * voxel - position[0],
            float(grid["min_z"]) + (cell // width + 0.5) * voxel - position[2],
        )
        for cell in cells
    )


def walked_frontier(
    state: EpisodeState, room: str, position: list[float], leads_to: str
) -> str | None:
    """The frontier of ``room`` the walk crossed at ``position``, linked across it, or ``None``.

    Called after a move leaves ``room``. The nearest frontier with a cell within the body's
    radius and `FRONTIER_CROSSING_M` of ``position`` is marked as walked and records the area
    the body entered on its far side. A crossing no frontier lies beside, such as one into
    another surveyed area, marks none.
    """
    way_outs = state.live.openings.get(room) or []
    if not way_outs or len(position) < 3:
        return None
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    floor = sim.floor_for(grids, position[1])
    on_floor = [way_out for way_out in way_outs if way_out.floor_index == floor]
    if on_floor:
        way_outs = on_floor
    grid = grids[floor] if 0 <= floor < len(grids) else None

    def distance(way_out) -> float:
        if grid is not None and way_out.cells:
            return cells_distance(grid, way_out.cells, position)
        spot = way_out.position or [0.0, 0.0, 0.0]
        return math.hypot(spot[0] - position[0], spot[2] - position[2])

    nearest = min(way_outs, key=distance)
    if distance(nearest) > BODIES[state.body].radius_m + FRONTIER_CROSSING_M:
        return None
    nearest.walked = True
    nearest.crossed_at = list(position[:3])
    nearest.leads_to = leads_to
    state.live.openings = dict(state.live.openings)
    return nearest.id


def arrived_frontier(state: EpisodeState) -> Frontier | None:
    """The opening the last walk arrived at while the body stands at its stop, or ``None``."""
    walk = next((
        step for step in reversed(state.graph.log)
        if step.progress is not None and step.progress.action == "walk" and not step.refused
    ), None)
    position = list(state.live.position or [])
    if (
        walk is None or walk.progress is None or walk.progress.status != "arrived"
        or not is_frontier_ref(walk.progress.destination or "")
        or walk.pose is None or len(position) < 3
        or math.dist(walk.pose[:3], position[:3]) > 1e-4
    ):
        return None
    room, frontier_id = nav.resolve_room_edge_ref(state, walk.progress.destination)
    return next((
        way_out for way_out in state.live.openings.get(room or "") or []
        if way_out.id == frontier_id
    ), None)


def count_arrival(state: EpisodeState) -> None:
    """Add one to `Frontier.arrived` of the opening a walk just recorded arrived at."""
    way_out = arrived_frontier(state)
    if way_out is not None:
        way_out.arrived += 1
        state.live.openings = dict(state.live.openings)


def frontier_stop(state: EpisodeState) -> tuple[Frontier, set[int]] | None:
    """`arrived_frontier`, with the surveyed cells on its floor for `record_gain` to compare a
    look's survey against, or ``None``."""
    way_out = arrived_frontier(state)
    if way_out is None:
        return None
    return way_out, _surveyed(state, way_out.floor_index)


def record_gain(state: EpisodeState, stop: tuple[Frontier, set[int]] | None) -> None:
    """Set `Frontier.gained_m2` of the `frontier_stop` frontier to the surveyed floor the look
    since added within a body radius of its cells.

    The frontier is found by id after the look's fold; one the fold closed or renamed is left.
    """
    if stop is None:
        return
    before, surveyed = stop
    way_out = next((
        way_out for held in state.live.openings.values() for way_out in held
        if way_out.id == before.id and way_out.floor_index == before.floor_index
    ), None)
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if way_out is None or not 0 <= way_out.floor_index < len(grids):
        return
    grid = grids[way_out.floor_index]
    voxel = float(grid["voxel_m"])
    band = frontier.near_cells(
        grid, way_out.cells, math.ceil(BODIES[state.body].radius_m / voxel),
    )
    added = len((_surveyed(state, way_out.floor_index) - surveyed) & band)
    way_out.gained_m2 = round(added * voxel * voxel, 1)
    state.live.openings = dict(state.live.openings)


def _surveyed(state: EpisodeState, floor_index: int) -> set[int]:
    """Every surveyed cell on one floor: floor, free, wall or navmesh wall."""
    evidence = state.live.evidence
    return (
        set(evidence.floor_cells.get(floor_index, set()))
        | set(evidence.free_cells.get(floor_index, set()))
        | set(evidence.wall_cells.get(floor_index, set()))
        | set(evidence.nav_wall_cells.get(floor_index, set()))
    )


def area_at(state: EpisodeState, floor_index: int, position: list[float]) -> str:
    """The id of the area ``position`` stands in, or ``""`` where the survey holds none.

    The episode's own segmentation answers where the body is, so a pose resolves against the
    floor this episode revealed rather than against an annotated region. A pose on floor it has
    not surveyed names no area.
    """
    found = state.live.areas.get(floor_index) or []
    if not found:
        return ""
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if not grids:
        return ""
    grid = affine_of(grids[max(0, min(floor_index, len(grids) - 1))])
    # A pose on a cell no area claimed -- a doorway's own wall band, or floor a capture drew
    # and the erosion dropped -- takes the area whose floor is nearest. The body stands on
    # surveyed ground by construction, so the search always lands.
    cell = cell_of(grid, position[0], position[2])
    return areas.holding(grid, areas.index(found), cell)


def affine_of(grid: dict[str, int | float]) -> dict[str, float]:
    """One materialized grid reduced to the numbers that place a cell in the world.

    `agent.sim.world.live_map_grids` hands back each floor's walkability rows beside its
    affine, and nothing binning a capture reads the rows. Dropping them is what lets a grid
    travel beside a capture as six numbers.
    """
    return {
        "gw": float(grid["gw"]),
        "gh": float(grid["gh"]),
        "min_x": float(grid["min_x"]),
        "min_z": float(grid["min_z"]),
        "voxel_m": float(grid["voxel_m"]),
        "floor_y": float(grid.get("floor_y", 0.0)),
    }


def ray_cells(
    grid: dict[str, int | float], camera: list[float], ends: set[int],
) -> set[int]:
    """Cells under the straight floor tracks from ``camera`` to each cell of ``ends``.

    Each track is sampled every half voxel from the camera to the end cell's centre. The end
    cells themselves are left out: they hold the object, not a place to look from.
    """
    if len(camera) != 3 or not ends:
        return set()
    width, voxel = int(grid["gw"]), float(grid["voxel_m"])
    crossed: set[int] = set()
    for end in ends:
        x = float(grid["min_x"]) + (end % width + 0.5) * voxel
        z = float(grid["min_z"]) + (end // width + 0.5) * voxel
        samples = max(1, math.ceil(math.hypot(x - camera[0], z - camera[2]) / (voxel / 2)))
        for index in range(samples):
            share = index / samples
            cell = cell_of(grid, camera[0] + (x - camera[0]) * share,
                           camera[2] + (z - camera[2]) * share)
            if cell >= 0:
                crossed.add(cell)
    return crossed - ends


def cell_of(grid: dict[str, int | float], x: float, z: float) -> int:
    """Row-major cell index for a world position, or -1 outside the grid."""
    col = int((x - grid["min_x"]) // grid["voxel_m"])
    row = int((z - grid["min_z"]) // grid["voxel_m"])
    if 0 <= row < grid["gh"] and 0 <= col < grid["gw"]:
        return row * int(grid["gw"]) + col
    return -1


def surveyed_floor_cells(state: EpisodeState, floor_index: int) -> set[int]:
    """Sensor-observed floor cells that no sensor-observed obstacle blocks."""
    return set(state.live.evidence.floor_cells.get(floor_index, set())) - set(
        state.live.evidence.nav_wall_cells.get(floor_index, set())
    )


def known_obstacles(state: EpisodeState, grid: dict[str, Any], floor_index: int) -> set[int]:
    """Wall cells and the observed obstacle cells whose navmesh cell cannot hold the body."""
    return set(state.live.evidence.wall_cells.get(floor_index, set())) | navmesh_obstacles(
        grid, state.live.evidence.nav_wall_cells.get(floor_index, set())
    )


def routing_floor_cells(
    state: EpisodeState, grids: list[dict[str, Any]], floor_index: int,
) -> set[int]:
    """Known-free and unknown cells, excluding observed obstacles and their clearance, and the
    cells the body walked on the floor, `agent.mapping.floor_paths.routing_cells`."""
    grid = grids[floor_index]
    return routing_cells(
        grid,
        set(state.live.evidence.floor_cells.get(floor_index, set())),
        known_obstacles(state, grid, floor_index),
        list(state.live.position or []),
        BODIES[state.body].radius_m,
        unknown_walkable=True,
        contacts=state.live.evidence.contact_cells.get(floor_index, set()),
        walked=walked_cells(grid, sim.floor_trail(grids, floor_index, state.live.pose_history)),
    )


def record_contact(
    state: EpisodeState, grid: dict[str, Any], floor_index: int,
    position: list[float], contact: list[float],
) -> int:
    """Record the cells a collision kept the body's centre out of, and count the new ones.

    The cells run from ``position``, where the collision left the body, toward ``contact``,
    the point the cut-short step aimed at. The body's own cell stays open; where ``contact``
    shares it, the next cell along the step's direction is recorded.
    """
    dx, dz = contact[0] - position[0], contact[2] - position[2]
    length = math.hypot(dx, dz)
    if not length:
        return 0
    voxel = float(grid["voxel_m"])
    here = cell_of(grid, position[0], position[2])
    cells: set[int] = set()
    step, travelled = voxel / 4, voxel / 4
    while travelled <= length or (not cells and travelled <= length + 2 * voxel):
        cell = cell_of(
            grid, position[0] + dx / length * travelled, position[2] + dz / length * travelled,
        )
        if cell >= 0 and cell != here:
            cells.add(cell)
        travelled += step
    layer = state.live.evidence.contact_cells.setdefault(floor_index, set())
    added = cells - layer
    layer.update(added)
    return len(added)


def surveyed_route(
    state: EpisodeState, grids: list[dict[str, Any]], floor_index: int, target: list[float]
) -> list[list[float]]:
    """Shortest route to ``target`` through known-free or unknown floor cells."""
    position = list(state.live.position or [])
    grid = grids[floor_index]
    destination = cell_of(grid, target[0], target[2]) if len(target) >= 3 else -1
    _distance, points = FloorPaths(
        grid, routing_floor_cells(state, grids, floor_index), position
    ).route({destination})
    if points:
        points[-1] = list(target)
    return points


def _refresh_frontiers(
    state: EpisodeState,
    grid: dict[str, Any],
    floor_index: int,
    found_areas: list[LiveArea],
    floor_cells: set[int],
    nav_wall_cells: set[int],
) -> None:
    """Give every area on one floor its frontiers, from one frontier pass over that floor.

    A frontier cluster narrower than the body's diameter is no way out and is dropped. A cluster
    belongs to the area holding most of its cells, so a frontier names the room it is a way out
    of. An episode that segments no areas files every cluster under the empty area id ``""``.
    One that does files a cluster no area holds, such as one on a rim the segmentation left
    unassigned, under the area nearest its middle cell (`areas.holding`), and drops it where no
    area lies within that reach. A cluster is the recorded frontier its cells
    overlap within a body radius, each recorded frontier going to one cluster: one in its own
    area first, then the one sharing the most cells, then the one with the most cells near it.
    It keeps that opening's ``arrived`` count, ``gained_m2``, destination and number, and its
    ``walked`` flag while it holds a cell within the body's radius and `FRONTIER_CROSSING_M` of
    ``crossed_at``, so a frontier grown away from where the body crossed reads as unwalked
    again. Its id is ``<area>/<number>``, so a cluster the segmentation has moved to another
    area keeps its number there. Openings on other floors stay as they are and reserve their
    ids. A new frontier takes the next number the episode has issued on no floor and in no area
    (`LiveState.frontier_count`), so ``F<n>`` names one frontier and a closed one's number
    names nothing else.

    A capture marks no no-return cell: a missing depth return reveals nothing.

    Unsurveyed space the depth sensor saw only behind a body-height return, and never across,
    is no frontier where surveyed cells close it off within the view radius
    (`frontier.unhidden_frontier_cells`). Nor is the floor below the camera's view around the
    poses the body stood at, where the survey encloses it (`frontier.blind_pockets`).
    """
    surveyed = (
        set(floor_cells)
        | set(state.live.evidence.free_cells.get(floor_index, set()))
        | set(state.live.evidence.wall_cells.get(floor_index, set()))
        | set(nav_wall_cells)
    )
    poses = [
        pose[:3] for pose in [*state.live.pose_history, *state.live.look_poses] if len(pose) >= 3
    ]
    if poses:
        grids = world.live_map_grids(state.dataset, state.house, state.body)
        surveyed |= frontier.blind_pockets(
            grid, surveyed,
            [pose for pose in poses if sim.floor_for(grids, pose[1]) == floor_index],
            CAMERA_RIGS[state.live.camera_rig].blind_radius_m,
        )
    edge = frontier.frontier_cells(grid, set(floor_cells), surveyed, set(nav_wall_cells))
    evidence = state.live.evidence
    edge = frontier.unhidden_frontier_cells(
        grid, edge, surveyed,
        evidence.shadow_cells.get(floor_index, set())
        - evidence.sight_cells.get(floor_index, set()),
        CAMERA_RIGS[state.live.camera_rig].view_radius_m,
    )
    holding = areas.index(found_areas)
    before = [
        way_out
        for held in state.live.openings.values()
        for way_out in held
        if way_out.floor_index == floor_index
    ]
    taken = {way_out.id for way_out in before}
    voxel = float(grid["voxel_m"])
    radius = BODIES[state.body].radius_m
    groups: list[list[int]] = []
    partitions: list[str] = []

    def home(group: list[int]) -> str | None:
        held = Counter(holding[cell] for cell in group if cell in holding).most_common(1)
        if held:
            return held[0][0]
        middle = frontier.middle_cell(group, int(grid["gw"]))
        return areas.holding(grid, holding, middle) or None

    for group in frontier.clusters(grid, edge):
        if len(group) < frontier.MIN_FRONTIER_CELLS or (
            frontier.span_m(group, int(grid["gw"]), voxel) < 2 * radius
        ):
            continue
        if (room := home(group)) is not None:
            groups.append(group)
            partitions.append(room)
    groups = frontier.merge_boundary_groups(grid, groups, surveyed, partitions)
    rooms = [home(group) or "" for group in groups]
    steps = math.ceil(radius / voxel)
    pairs = []
    for way_out in before:
        own = set(way_out.cells)
        near = frontier.near_cells(grid, own, steps)
        for index, group in enumerate(groups):
            if close := sum(cell in near for cell in group):
                pairs.append((
                    way_out.id.rsplit("/", 1)[0] == rooms[index],
                    sum(cell in own for cell in group), close, way_out.id, index, way_out,
                ))
    matches: dict[int, Frontier] = {}
    reused: set[str] = set()
    for *_order, identifier, index, way_out in sorted(
        pairs, key=lambda pair: (not pair[0], -pair[1], -pair[2], pair[3], pair[4]),
    ):
        if index not in matches and identifier not in reused:
            matches[index] = way_out
            reused.add(identifier)
    found: dict[str, list[Frontier]] = {}
    for index, (group, room) in enumerate(zip(groups, rooms)):
        matched = matches.get(index)
        since = state.live.captures
        identifier = None
        if matched is not None:
            identifier = f"{room}/{nav.frontier_number(matched.id)}"
            since = matched.since_capture
            if identifier != matched.id and identifier in taken:
                identifier = None
        if identifier is None:
            state.live.frontier_count = _issued_number(state) + 1
            identifier = f"{room}/{state.live.frontier_count}"
        taken.add(identifier)
        crossed = bool(matched and matched.walked) and (
            cells_distance(grid, group, matched.crossed_at) <= radius + FRONTIER_CROSSING_M
        )
        found.setdefault(room, []).append(
            Frontier(
                id=identifier,
                cells=group,
                position=frontier.world_of(grid, frontier.middle_cell(group, int(grid["gw"]))),
                floor_index=floor_index,
                walked=crossed,
                crossed_at=list(matched.crossed_at) if crossed and matched else [],
                arrived=matched.arrived if matched else 0,
                gained_m2=matched.gained_m2 if matched else None,
                leads_to=matched.leads_to if matched else None,
                since_capture=since,
            )
        )
    out: dict[str, list[Frontier]] = {}
    for room, held in state.live.openings.items():
        others = [way_out for way_out in held if way_out.floor_index != floor_index]
        if others:
            out[room] = others
    for room, held in found.items():
        out.setdefault(room, []).extend(held)
    state.live.openings = {
        room: sorted(held, key=lambda way_out: (way_out.floor_index, way_out.id))
        for room, held in out.items()
    }


def _issued_number(state: EpisodeState) -> int:
    """The highest frontier number issued, counting every recorded opening's number."""
    return max(
        state.live.frontier_count,
        *(
            nav.frontier_number(way_out.id)
            for held in state.live.openings.values() for way_out in held
        ),
        0,
    )


def nodes_for(state: EpisodeState, rendered: set[str]) -> list[str]:
    """The graph nodes ``rendered`` instances belong to, in `agent.mapping.wire.live_graph`'s
    own ids.

    An instance's id is ``<room>/<label>``, ``room`` its raw area id whether or not the body has
    entered it -- the display label `agent.mapping.nav.project` itself renders, since a live
    instance carries no id ``nav_state.md`` names. A capture is the view cone, so this is the
    cone expressed in what the panel draws. An instance outside segmented floor names the
    graph's disconnected unplaced node.
    """
    if not rendered:
        return []
    seen: set[str] = set()
    labels: dict[str, dict[str, str]] = {}
    for node_id in rendered:
        instance = state.live.instances.get(node_id)
        rooms = [instance.room] if (
            instance is not None
            and (instance.room or instance.evidence_cells)
        ) else [
            room
            for room, revealed in state.live.revealed_ids.items()
            if node_id in revealed
        ]
        for room in rooms:
            if room not in labels:
                labels[room] = nav.display_ids(state, room)
            label = labels[room].get(node_id)
            if not label:
                continue
            if not room:
                seen.add(f"unplaced/{node_id}")
                continue
            seen.add(f"{room}/{label}")
            seen.add(room)
    return sorted(seen)

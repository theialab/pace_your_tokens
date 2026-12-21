"""Name surveyed floor positions that offer another camera pose."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterable
from dataclasses import dataclass

from agent.mapping import nav
from agent.sim import world
from agent import state as state_models
from agent.mapping import frontier
from agent.mapping.floor_paths import FloorPaths
from agent.sim import BODIES, CAMERA_RIGS, LOOK_PITCH_DEGREES, heading_of

SECTOR_DEGREES = 45
OBJECT_MIN_DISTANCE_M = 0.75
OBJECT_TARGET_DISTANCE_M = 1.5
OBJECT_MAX_DISTANCE_M = 3.0
OBJECT_MAX_TARGETS = 4
#: Clearance erosion keeps routing off the floor edge where frontiers lie; a frontier cell
#: within the body's radius plus this distance of a routed cell is reached through that cell.
FRONTIER_SNAP_MARGIN_M = 0.1


def frontier_snap_m(body: str) -> float:
    """How far from a routed cell a frontier cell is reached through it, for ``body``."""
    return BODIES[body].radius_m + FRONTIER_SNAP_MARGIN_M


@dataclass(frozen=True)
class Target:
    """One geometry-only place `walk` can resolve."""

    token: str
    room: str
    floor_index: int
    cell: int
    position: tuple[float, float, float]
    heading: float
    bearing_degrees: int
    distance_m: float
    direction: str = ""
    pitch_degrees: float = 0.0


def frontier_target(
    state: state_models.EpisodeState,
    way_out: state_models.Frontier,
    paths: FloorPaths,
) -> Target | None:
    """Choose a pose facing unsurveyed space through a frontier.

    The pose is the surveyed standable cell on the route nearest the frontier, facing unsurveyed
    space. A frontier cell off the routed set is reached through the routed cell within
    `frontier_snap_m` of it. A crossed frontier uses its nearest pose.
    """
    floor_index = state.live.floor_index if state.live.floor_index is not None else 0
    if way_out.floor_index != floor_index:
        return None
    width, height = paths.width, paths.height
    surveyed = (
        set(state.live.evidence.floor_cells.get(floor_index, set()))
        | set(state.live.evidence.free_cells.get(floor_index, set()))
        | set(state.live.evidence.wall_cells.get(floor_index, set()))
    )
    stand = (
        set(state.live.evidence.floor_cells.get(floor_index, set()))
        - set(state.live.evidence.wall_cells.get(floor_index, set()))
        - set(state.live.evidence.nav_wall_cells.get(floor_index, set()))
    )
    facing = heading_of(state.live.rotation or [])
    if facing is None:
        return None
    body_position = state.live.position or []
    if len(body_position) < 3:
        return None
    blocked_tokens = _blocked_view_tokens(state)
    choices = []
    for cell in way_out.cells:
        reached = _reached_near(paths, cell, frontier_snap_m(state.body))
        if reached is None:
            continue
        row, col = divmod(cell, width)
        unseen = [
            (d_row, d_col)
            for d_row in (-1, 0, 1)
            for d_col in (-1, 0, 1)
            if d_row or d_col
            if 0 <= row + d_row < height
            and 0 <= col + d_col < width
            and (row + d_row) * width + col + d_col not in surveyed
        ]
        if not unseen:
            continue
        d_row = sum(item[0] for item in unseen)
        d_col = sum(item[1] for item in unseen)
        if d_row == d_col == 0:
            d_row, d_col = unseen[0]
        heading = math.atan2(d_col, d_row)
        frontier_position = tuple(paths.point(cell))
        target_cell = _standable_end(paths, reached, stand)
        position = tuple(paths.point(target_cell))
        if target_cell != cell:
            heading = math.atan2(
                frontier_position[0] - position[0],
                frontier_position[2] - position[2],
            )
        token = view_token(floor_index, target_cell, heading)
        if token in blocked_tokens or (
            math.dist(body_position[::2], position[::2]) <= 1e-3
            and captured_here(state, list(position), heading, 0.0)
        ):
            continue
        choices.append((
            paths.distance[reached], cell, target_cell, position, heading,
        ))
    if not choices:
        return None
    if not way_out.walked:
        choices = [choice for choice in choices if choice[2] in stand and choice[2] in paths.distance]
        if not choices:
            return None
        ordered = sorted(choices, key=lambda choice: (choice[2], choice[4], choice[1]))
        cap = state.communication_budget.standpoint_samples
        samples = [ordered[index] for index in sorted({
            round(index * (len(ordered) - 1) / max(1, cap - 1)) for index in range(min(cap, len(ordered)))
        })]
        rig = CAMERA_RIGS[state.live.camera_rig]
        def score(choice: tuple) -> tuple:
            _distance, _frontier, cell, position, heading = choice
            coverage = frontier.visible_fog_cells(
                paths.grid, surveyed,
                set(state.live.evidence.wall_cells.get(floor_index, set())),
                set(state.live.evidence.nav_wall_cells.get(floor_index, set())),
                position, (heading,), 5.0, rig.hfov_deg,
            )
            return -len(coverage), paths.distance[cell], cell, heading
        chosen = min(samples, key=score)
    else:
        chosen = min(choices) if way_out.walked else max(choices)
    _frontier_distance, _frontier_cell, cell, position, heading = chosen
    return Target(
        token=view_token(floor_index, cell, heading),
        room=way_out.id.split("/", 1)[0],
        floor_index=floor_index,
        cell=cell,
        position=position,
        heading=heading,
        bearing_degrees=round(_degrees(heading - facing)),
        distance_m=paths.distance[cell],
    )


def frontier_reached(
    paths: FloorPaths, way_out: state_models.Frontier, body: str,
) -> bool:
    """Whether a routed cell lies within `frontier_snap_m` of any of the frontier's cells."""
    return any(
        _reached_near(paths, cell, frontier_snap_m(body)) is not None for cell in way_out.cells
    )


def _reached_near(paths: FloorPaths, cell: int, radius_m: float) -> int | None:
    """Return ``cell`` when routed, else the nearest routed cell within ``radius_m``."""
    if cell in paths.distance:
        return cell
    width, height = paths.width, paths.height
    row, col = divmod(cell, width)
    reach = math.ceil(radius_m / paths.voxel)
    near = [
        (math.hypot(d_row, d_col), (row + d_row) * width + col + d_col)
        for d_row in range(-reach, reach + 1)
        for d_col in range(-reach, reach + 1)
        if math.hypot(d_row, d_col) * paths.voxel <= radius_m
        and 0 <= row + d_row < height
        and 0 <= col + d_col < width
        and (row + d_row) * width + col + d_col in paths.distance
    ]
    return min(near)[1] if near else None


def _standable_end(paths: FloorPaths, cell: int, stand: set[int]) -> int:
    """Return the route cell nearest ``cell`` along its route, on ``stand`` if any."""
    chain = [cell]
    while paths.parent[chain[-1]] is not None:
        chain.append(paths.parent[chain[-1]])
    return next((candidate for candidate in chain if candidate in stand), cell)


def object_targets(
    state: state_models.EpisodeState,
    node_id: str,
    paths: FloorPaths | None = None,
) -> list[Target]:
    """Reachable surveyed poses that face an observed object without reaching it."""
    position = state.live.position or []
    rotation = state.live.rotation or []
    instance = state.live.instances.get(node_id)
    if (
        instance is None
        or len(instance.position) < 3
        or len(position) < 3
        or len(rotation) != 4
    ):
        return []
    floor_index = state.live.floor_index if state.live.floor_index is not None else 0
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if not 0 <= floor_index < len(grids):
        return []
    blocked = (
        set(state.live.evidence.wall_cells.get(floor_index, set()))
        | set(state.live.evidence.nav_wall_cells.get(floor_index, set()))
    )
    cells = set(state.live.evidence.floor_cells.get(floor_index, set())) - blocked
    paths = paths or FloorPaths(grids[floor_index], cells, position)
    facing = heading_of(rotation)
    if not paths.distance or facing is None:
        return []
    area = next(
        (
            held
            for held in state.live.areas.get(floor_index, [])
            if held.id == instance.room
        ),
        None,
    )
    grounded = set(area.cells) if area is not None else set(paths.distance)
    blocked_tokens = _blocked_view_tokens(state)
    visible = paths.approach(
        list(instance.position), blocked, radius=OBJECT_MAX_DISTANCE_M,
    )
    by_sector: dict[int, tuple[tuple[float, float, int], Target]] = {}
    for candidates, nearby in (
        (visible & paths.distance.keys() & grounded, True),
        (paths.distance.keys() & grounded, False),
    ):
        for cell in candidates:
            point = paths.point(cell)
            object_distance = math.dist(point[::2], instance.position[::2])
            if object_distance < OBJECT_MIN_DISTANCE_M:
                continue
            if nearby and object_distance > OBJECT_MAX_DISTANCE_M:
                continue
            heading = math.atan2(
                instance.position[0] - point[0],
                instance.position[2] - point[2],
            )
            token = view_token(floor_index, cell, heading)
            if token in blocked_tokens:
                continue
            around = _degrees(math.atan2(
                point[0] - instance.position[0],
                point[2] - instance.position[2],
            ))
            sector = round(around / SECTOR_DEGREES)
            target = Target(
                token=token,
                room=instance.room,
                floor_index=floor_index,
                cell=cell,
                position=tuple(point),
                heading=heading,
                bearing_degrees=round(_degrees(heading - facing)),
                distance_m=paths.distance[cell],
            )
            rank = (
                (
                    abs(object_distance - OBJECT_TARGET_DISTANCE_M)
                    if nearby else object_distance
                ),
                paths.distance[cell],
                cell,
            )
            current = by_sector.get(sector)
            if current is None or rank < current[0]:
                by_sector[sector] = (rank, target)
        if by_sector:
            break
    if not by_sector:
        for cell in paths.distance:
            point = paths.point(cell)
            toward = math.atan2(
                instance.position[0] - point[0],
                instance.position[2] - point[2],
            )
            for quarter in range(4):
                heading = _radians(toward + quarter * math.pi / 2)
                token = view_token(floor_index, cell, heading)
                if token in blocked_tokens:
                    continue
                target = Target(
                    token=token,
                    room=instance.room,
                    floor_index=floor_index,
                    cell=cell,
                    position=tuple(point),
                    heading=heading,
                    bearing_degrees=round(_degrees(heading - facing)),
                    distance_m=paths.distance[cell],
                )
                rank = (paths.distance[cell], abs(target.bearing_degrees), cell)
                by_sector[quarter] = (rank, target)
    ordered = sorted(
        (value for _rank, value in by_sector.values()),
        key=lambda target: (target.distance_m, abs(target.bearing_degrees), target.cell),
    )
    return ordered[:OBJECT_MAX_TARGETS]


def stationary_targets(
    state: state_models.EpisodeState, room: str | None = None,
    aims: Iterable[tuple[str, list[float]]] = (),
) -> list[Target]:
    """Candidate headings at the body's current surveyed cell.

    Each unwalked frontier on this floor, and each ``(reference, position)`` in ``aims``,
    yields an ``aim:<reference>`` heading within the aim distance and the camera pan range.
    """
    position = state.live.position or []
    rotation = state.live.rotation or []
    if len(position) < 3 or len(rotation) != 4:
        return []
    floor_index = state.live.floor_index if state.live.floor_index is not None else 0
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if not 0 <= floor_index < len(grids):
        return []
    paths = FloorPaths(
        grids[floor_index],
        set(state.live.evidence.floor_cells.get(floor_index, set()))
        - set(state.live.evidence.nav_wall_cells.get(floor_index, set())),
        position,
    )
    cell = paths.cell(position)
    facing = heading_of(rotation)
    if cell < 0 or facing is None:
        return []
    point = tuple(paths.point(cell))
    blocked_tokens = _blocked_view_tokens(state)
    result = []
    directions = (
        ("left", 1, 0.0),
        ("right", -1, 0.0),
        ("down", 0, -LOOK_PITCH_DEGREES),
    )
    for direction, quarter, pitch_degrees in directions:
        heading = _radians(facing + quarter * math.pi / 2)
        if captured_here(state, position, heading, pitch_degrees):
            continue
        token = view_token(floor_index, cell, heading, pitch_degrees)
        if token in blocked_tokens:
            continue
        result.append(Target(
            token=token,
            room=room or state.graph.location,
            floor_index=floor_index,
            cell=cell,
            position=point,
            heading=heading,
            bearing_degrees=round(_degrees(heading - facing)),
            distance_m=0.0,
            direction=direction,
            pitch_degrees=pitch_degrees,
        ))
    budget = state.communication_budget
    pan = min(budget.aim_pan_deg, CAMERA_RIGS[state.live.camera_rig].pan_limit_deg)
    frontiers = [
        (nav.frontier_display_ref(nav.room_display_id(state, holder),
                                  nav.frontier_number(way_out.id)), way_out.position)
        for holder in sorted(state.live.openings)
        for way_out in sorted(state.live.openings[holder], key=lambda item: item.id)
        if not way_out.walked and way_out.floor_index == floor_index
    ]
    for ref, place in (*frontiers, *aims):
        if len(place) < 3:
            continue
        distance = math.dist(position[::2], place[::2])
        if distance > budget.aim_distance_m or distance <= 1e-3:
            continue
        heading = math.atan2(place[0] - position[0], place[2] - position[2])
        bearing = _degrees(heading - facing)
        if abs(bearing) > pan or captured_here(state, position, heading, 0.0):
            continue
        token = view_token(floor_index, cell, heading)
        if token in blocked_tokens:
            continue
        result.append(Target(
            token=token, room=room or state.graph.location, floor_index=floor_index,
            cell=cell, position=tuple(position), heading=heading,
            bearing_degrees=round(bearing), distance_m=0.0, direction=f"aim:{ref}",
        ))
    return result


def captured_here(
    state: state_models.EpisodeState,
    position: list[float],
    heading: float,
    pitch_degrees: float,
) -> bool:
    """Whether one world-facing sensor pose was already captured here."""
    for pose in state.live.look_poses:
        if len(pose) < 4 or any(
            abs(pose[index] - position[index]) > 1e-3 for index in range(3)
        ):
            continue
        gap = abs(_radians(pose[3] - heading))
        pitch = pose[4] if len(pose) > 4 else 0.0
        if gap <= math.radians(1.0) and abs(pitch - pitch_degrees) <= 1e-3:
            return True
    return False


def _degrees(radians: float) -> float:
    """Normalize an angle to ``[-180, 180)`` degrees."""
    return (math.degrees(radians) + 180.0) % 360.0 - 180.0


def _radians(value: float) -> float:
    """Normalize an angle to ``[-pi, pi)``."""
    return (value + math.pi) % (2 * math.pi) - math.pi


def _blocked_view_tokens(state: state_models.EpisodeState) -> set[str]:
    """Geometric view tokens whose navmesh approaches failed in this episode."""
    blocked = set()
    for entry in state.graph.log:
        progress = entry.progress
        walked = progress is not None and progress.action == "walk"
        if walked and progress.status == "blocked" and progress.standpoint_token:
            blocked.add(progress.standpoint_token)
        destination = progress.destination if progress is not None else None
        if (
            walked
            and not entry.refused
            and progress.status == "blocked"
            and destination
            and destination.startswith("view_")
        ):
            parts = destination.split("_", 2)
            if len(parts) == 3:
                blocked.add(f"open_{parts[2]}")
    return blocked


def view_token(
    floor_index: int, cell: int, heading: float, pitch_degrees: float = 0.0,
) -> str:
    """A stable opaque spelling for one floor-local position and heading."""
    direction = round(math.degrees(_radians(heading)))
    pitch = round(pitch_degrees)
    digest = hashlib.sha256(
        f"{floor_index}:{cell}:{direction}:{pitch}".encode()
    ).hexdigest()[:8]
    return f"open_{digest}"

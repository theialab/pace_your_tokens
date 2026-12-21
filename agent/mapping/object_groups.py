"""Derive nearby observed-object groups inside surveyed rooms."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass

from agent import types
from agent.mapping import nav
from agent.sim import world
from agent.mapping.floor_paths import FloorPaths
from agent.state import EpisodeState


MAX_GROUP_DISTANCE_M = 2.0
APPROACH_RADIUS_M = 0.8
_STRUCTURAL_CATEGORIES = {
    types.normalize_category(category)
    for category in (*world.STRUCTURAL_CATEGORIES, "ceiling_wall")
}


@dataclass(frozen=True)
class ObjectGroup:
    """One room-local cluster, anchored by its first observed member."""

    id: str
    room: str
    members: tuple[str, ...]


def observed_ids(state: EpisodeState, room: str) -> list[str]:
    """Observed, non-structural instance ids in discovery order."""
    return [
        node_id for node_id in nav.discovery_order(state, room)
        if node_id in state.live.instances
        and not node_id.startswith("structure_")
        and state.live.instances[node_id].category.strip()
        and types.normalize_category(state.live.instances[node_id].category)
        not in _STRUCTURAL_CATEGORIES
    ]


def groups(state: EpisodeState, room: str, observed: list[str]) -> list[ObjectGroup]:
    """Group revealed instances by bounded surveyed-floor distance.

    Every pair in a group must be close, so a chain cannot join opposite ends
    of a room. Unknown positions remain singleton groups.
    """
    if not observed:
        return []
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    area = next(
        (area for floor in state.live.areas.values() for area in floor if area.id == room),
        None,
    )
    floor = area.floor_index if area is not None else state.live.floor_index or 0
    if not 0 <= floor < len(grids):
        return [_group(room, [node_id]) for node_id in observed]
    grid = grids[floor]
    blocked = (
        set(state.live.evidence.wall_cells.get(floor, set()))
        | set(state.live.evidence.nav_wall_cells.get(floor, set()))
    )
    cells = set(state.live.evidence.floor_cells.get(floor, set())) - blocked
    origin = state.live.position or [0.0, float(grid.get("floor_y", 0.0)), 0.0]
    surface = FloorPaths(grid, cells, origin, max_distance=0.0)
    positions: dict[str, list[float]] = {}
    approaches: dict[str, int] = {}
    for node_id in observed:
        instance = state.live.instances.get(node_id)
        if instance is None or instance.room != room or len(instance.position) != 3:
            continue
        point = instance.position
        if not all(math.isfinite(value) for value in point):
            continue
        nearby = surface.approach(point, blocked, radius=APPROACH_RADIUS_M)
        if not nearby:
            continue
        positions[node_id] = point
        approaches[node_id] = min(
            nearby,
            key=lambda cell: (math.dist(surface.point(cell)[::2], point[::2]), cell),
        )

    fields: dict[str, FloorPaths] = {}
    pair_distances: dict[tuple[str, str], float] = {}

    def distance(left: str, right: str) -> float:
        pair = tuple(sorted((left, right)))
        if pair in pair_distances:
            return pair_distances[pair]
        if left not in approaches or right not in approaches:
            return math.inf
        if math.dist(positions[left][::2], positions[right][::2]) > MAX_GROUP_DISTANCE_M:
            return math.inf
        if left not in fields:
            fields[left] = FloorPaths(
                grid, cells, surface.point(approaches[left]),
                max_distance=MAX_GROUP_DISTANCE_M,
            )
        found = fields[left].distance.get(approaches[right], math.inf)
        pair_distances[pair] = found
        return found

    clustered: list[list[str]] = []
    for node_id in observed:
        eligible = [
            (max(distance(node_id, member) for member in held), index)
            for index, held in enumerate(clustered)
            if all(distance(node_id, member) <= MAX_GROUP_DISTANCE_M for member in held)
        ]
        if eligible:
            clustered[min(eligible)[1]].append(node_id)
        else:
            clustered.append([node_id])
    return [_group(room, held) for held in clustered]


def _group(room: str, members: list[str]) -> ObjectGroup:
    digest = hashlib.sha256(members[0].encode()).hexdigest()[:8]
    return ObjectGroup(id=f"group_{digest}", room=room, members=tuple(members))

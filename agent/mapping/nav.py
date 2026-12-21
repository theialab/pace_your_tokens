"""Project an episode's record into the fog-of-war view.

`project` takes an `agent.state.EpisodeState` -- area ids, the live survey, traversed
edges -- and returns the `agent.state.NavStateDoc` a dashboard reads: display ids, the
objects captures revealed, walked and observed edges, and frontiers. An area reports
uncertainty once for its graph rather than under each instance.

Nothing here mutates. The verbs in `agent.episode` change the record; this module reads it.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

import a11.status as a11_status

from agent.sim import world
from agent.mapping import frontier, relations
from agent.state import (
    EpisodeState,
    KnownNode,
    LiveInstance,
    MissionView,
    NavigationProgress,
    NavStateDoc,
    ObservedEdge,
    OpenDoor,
    Placement,
    RoomView,
    TraversedEdge,
    UNNAMED_ROOM,
    category_slug,
    frontier_ref,
    is_frontier_ref,
    split_frontier_ref,
)

#: Metres an object's box bottom may differ from a floor plane's to rest on it.
_FLOOR_SUPPORT_HEIGHT_M = 0.12


# ── Discovery reads ─────────────────────────────────────────────────────────


def discovery_order(state: EpisodeState, room: str) -> list[str]:
    """Revealed ids whose instances currently belong to ``room``, in the order captures
    revealed them."""
    found: list[str] = []
    seen: set[str] = set()
    for recorded_room, node_ids in state.live.revealed_ids.items():
        for node_id in node_ids:
            instance = state.live.instances.get(node_id)
            home = instance.room if instance is not None else recorded_room
            if home == room and node_id not in seen:
                found.append(node_id)
                seen.add(node_id)
    return found


def known_ids(state: EpisodeState, room: str) -> frozenset:
    """The node ids captures have revealed in ``room``. Empty before the first look."""
    return frozenset(discovery_order(state, room))


def room_movement_ready(state: EpisodeState, room: str) -> bool:
    """Whether the model has explicitly judged ``room`` explored."""
    return room in state.graph.concluded_rooms


def is_episode_complete(state: EpisodeState) -> bool:
    """Whether every visited room is movement-ready and fully walked.

    Completion requires a walk from each visited room to have already reported no reachable
    unvisited region, which is what
    `agent.state.EpisodeState.live.no_frontier_rooms` records.
    """
    return all(
        room_movement_ready(state, room) and room in state.live.no_frontier_rooms
        for room in state.graph.visited_rooms
    )


def display_ids(state: EpisodeState, room: str) -> dict[str, str]:
    """Map each known node id in ``room`` to the label a step sees.

    A label is the instance's own `LiveInstance.label`, unique across the episode and fixed at
    first capture, such as ``wall_1`` and ``wall_2``. Whitespace becomes underscores.
    """
    return object_display_ids(
        {node_id: live_label(state, node_id) for node_id in discovery_order(state, room)}
    )


def bearing_degrees(radians: float) -> int:
    """A world heading in whole degrees within ``(-180, 180]``."""
    degrees = round(math.degrees(radians)) % 360
    return degrees - 360 if degrees > 180 else degrees


def placement_between(origin: list[float], target: list[float]) -> Placement | None:
    """World bearing and floor distance from ``origin`` to ``target``, both ``[x, y, z]``."""
    if len(origin) < 3 or len(target) < 3:
        return None
    dx, dz = float(target[0]) - float(origin[0]), float(target[2]) - float(origin[2])
    return Placement(
        bearing_deg=bearing_degrees(math.atan2(dx, dz)),
        distance_m=round(math.hypot(dx, dz), 1),
    )


def placement(
    state: EpisodeState, target: list[float], floor_index: int | None = None,
) -> Placement | None:
    """Where ``target`` stands from the body, or ``None`` off the body's floor or unposed."""
    if floor_index is not None and floor_index != (state.live.floor_index or 0):
        return None
    return placement_between(list(state.live.position or []), target)


def floor_grid(state: EpisodeState) -> dict | None:
    """The body's floor grid, or ``None`` for a house with none recorded."""
    try:
        grids = world.live_map_grids(state.dataset, state.house, state.body)
    except a11_status.StatusException:
        return None
    floor = state.live.floor_index or 0
    return grids[floor] if 0 <= floor < len(grids) and "gw" in grids[floor] else None


def instance_point(
    state: EpisodeState, node_id: str, origin: list[float], grid: dict | None = None,
) -> list[float] | None:
    """Where a live instance stands on the body's floor, read from its evidence cells.

    An object stands at its cells' centroid, and a wall, floor, or ceiling at its cell nearest
    ``origin``. An instance with evidence cells and none on the body's floor stands on another
    floor; one with no cells, or no ``grid``, stands at its first capture's ``position``.
    """
    instance = state.live.instances.get(node_id)
    if instance is None:
        return None
    floor = state.live.floor_index or 0
    if instance.evidence_cells and floor not in instance.evidence_cells:
        return None
    cells = instance.evidence_cells.get(floor) or []
    if grid is None or not cells:
        return list(instance.position) or None
    points = [frontier.world_of(grid, cell) for cell in cells]
    if instance.surface_kind is not None and len(origin) >= 3:
        return min(points, key=lambda p: math.hypot(p[0] - origin[0], p[2] - origin[2]))
    return [sum(p[axis] for p in points) / len(points) for axis in range(3)]


def instance_heading(state: EpisodeState, node_id: str, origin: list[float]) -> float | None:
    """The heading from ``origin`` to where a live instance stands, `instance_point` on the
    body's floor grid, the point a look toward it aims at; None where it has no point."""
    point = instance_point(state, node_id, origin, floor_grid(state))
    if point is None or len(point) < 3 or len(origin) < 3:
        return None
    return math.atan2(point[0] - origin[0], point[2] - origin[2])


def instance_placement(
    state: EpisodeState, node_id: str, grid: dict | None = None,
) -> Placement | None:
    """Where a live instance stands from the body, by `instance_point`."""
    origin = list(state.live.position or [])
    point = instance_point(state, node_id, origin, grid)
    return None if point is None else placement_between(origin, point)


def reference_point(
    state: EpisodeState, ref: str, origin: list[float], grid: dict | None = None,
) -> list[float] | None:
    """The world point of an observed area, frontier, or ``<area>/<label>`` object.

    ``None`` for a reference naming none of them on the body's floor, such as a view id.
    """
    floor = state.live.floor_index or 0
    frontier = split_frontier_ref(ref)
    if frontier is not None:
        raw = resolve_room_display_id(state, frontier[0])
        return next((
            list(way_out.position) for way_out in state.live.openings.get(raw or "") or []
            if frontier_number(way_out.id) == frontier[1] and way_out.floor_index == floor
        ), None)
    raw = resolve_room_display_id(state, ref)
    if raw is not None:
        return next((
            list(area.position) for area in state.live.areas.get(floor) or []
            if area.id == raw and area.position
        ), None)
    hits = find_node_ref(state, ref)
    return instance_point(state, hits[0][1], origin, grid) if len(hits) == 1 else None


def _area_placements(state: EpisodeState) -> dict[str, Placement]:
    """Each segmented area's centroid from the body, with its surveyed floor extent."""
    grid = floor_grid(state)
    voxel = float(grid.get("voxel_m", 0.0)) if grid is not None else 0.0
    found: dict[str, Placement] = {}
    for floor_index, held in state.live.areas.items():
        for area in held:
            place = placement(state, area.position, floor_index)
            if place is not None:
                if voxel:
                    place.extent_m2 = round(len(area.cells) * voxel * voxel, 1)
                found[area.id] = place
    return found


def _centroids(state: EpisodeState) -> dict[str, tuple[int, list[float]]]:
    """Each segmented area's floor and centroid."""
    return {
        area.id: (floor_index, area.position)
        for floor_index, held in state.live.areas.items()
        for area in held
    }


def _edge_placement(
    centroids: dict[str, tuple[int, list[float]]], a: str, b: str,
) -> Placement | None:
    """Where area ``b``'s centroid stands from area ``a``'s, on one floor."""
    first, second = centroids.get(a), centroids.get(b)
    if first is None or second is None or first[0] != second[0]:
        return None
    return placement_between(first[1], second[1])


def live_label(state: EpisodeState, node_id: str) -> str:
    """A live node's stable label, or its id where no instance records one."""
    instance = state.live.instances.get(node_id)
    if instance is None:
        return node_id
    return instance.label or category_slug(instance.category) or node_id


def object_display_ids(labels: dict[str, str]) -> dict[str, str]:
    """Name objects by category, indexing duplicate names in discovery order."""
    labels = {
        node_id: re.sub(r"\s+", "_", label.strip()) for node_id, label in labels.items()
    }
    counts = Counter(labels.values())
    seen_count: dict[str, int] = {}
    out = {}
    for node_id in labels:
        label = labels[node_id]
        if counts[label] > 1:
            out[node_id] = f"{label}_{seen_count.get(label, 0)}"
            seen_count[label] = seen_count.get(label, 0) + 1
        else:
            out[node_id] = label
    return out


# ── Display ids ─────────────────────────────────────────────────────────────


#: The prefix a display id carries, ``A0`` as every text names an area.
DISPLAY_PREFIX = "A"


def room_display_id(state: EpisodeState, room: str) -> str:
    """The area id a step sees, numbered by this episode's discovery order.

    The numeral is the area's index in ``visit_order``, fixed when its surveyed floor first
    forms an area, and
    the prefix is `DISPLAY_PREFIX` for the episode's life. No ground truth reaches the id: a
    room type is the model's own claim, rendered in the heading rather than in the name.
    """
    if room not in state.graph.visit_order:
        return room
    return f"{DISPLAY_PREFIX}{state.graph.visit_order.index(room)}"


def resolve_room_display_id(state: EpisodeState, display: str) -> str | None:
    """The raw area id ``display`` names, or ``None`` when it names no visited area."""
    display = display.strip()
    if not display.startswith(DISPLAY_PREFIX):
        return None
    try:
        idx = int(display[len(DISPLAY_PREFIX):])
    except ValueError:
        return None
    return state.graph.visit_order[idx] if 0 <= idx < len(state.graph.visit_order) else None


def door_number(state: EpisodeState, room: str, neighbor: str) -> int:
    """The number the view names ``neighbor``, a frontier of ``room``, by: the number its id
    ends in. ``0`` for anything naming none."""
    return frontier_number(neighbor)


def frontier_display_ref(room: str, number: int) -> str:
    """The agent-visible reference for one live surveyed-floor frontier, ``A0:F2``."""
    return frontier_ref(room, number)


def reference_token(ref: str) -> str:
    """Return the actionable token from a rendered navigation reference.

    A frontier renders as ``A0:F1``. A dataset
    door is a frontier in the graph tiers and renders in ``nav_state.md`` as
    ``A0/1:???`` or ``A0/1:kitchen?``. An object graph target may qualify its label
    with a colon instead of the canonical slash, as ``A0:chair``. A link copied with its
    placement, ``A0:A1 @90/2.0/1.3``, names the link.
    """
    clean = ref.strip().removeprefix("frontier ")
    clean = re.sub(r"^(\S+:\S+)\s+@-?\d+/\d+(?:\.\d+)?" + _WIDTH + r"(?:\s+rev=\d+)?$",
                   r"\1", clean)
    frontier = re.match(r"^(.+?:F\d+)(?![\w])", clean)
    if frontier is not None:
        return frontier.group(1)
    frontier, separator, _annotation = clean.partition(": ")
    if separator and is_frontier_ref(frontier):
        return frontier
    token, separator, annotation = clean.partition(":")
    if separator and "/" in token and annotation.endswith("?"):
        return token
    if separator and "/" not in clean:
        return f"{token}/{annotation}"
    return clean


def resolve_room_edge_ref(
    state: EpisodeState, ref: str
) -> tuple[str | None, str | None]:
    """Resolve an area or one of its unwalked frontiers to its raw pair.

    ``neighbor_raw`` is ``None`` for the area-only form, and the opening's id for ``A0:F2`` or
    ``A0/2``: there is no area behind a frontier until a walk goes through. ``(None, None)``
    when the parent names no visited area or no such frontier.
    """
    ref = reference_token(ref)
    frontier = split_frontier_ref(ref)
    if frontier is None:
        display, sep, idx_str = ref.rpartition("/")
        if sep and idx_str.isdigit():
            frontier = (display, int(idx_str))
    if frontier is None:
        parent_raw = resolve_room_display_id(state, ref)
        return (parent_raw, None) if parent_raw is not None else (None, None)
    parent_raw = resolve_room_display_id(state, frontier[0])
    if parent_raw is None:
        return None, None
    for way_out in state.live.openings.get(parent_raw) or []:
        if frontier_number(way_out.id) == frontier[1] and not way_out.walked:
            return parent_raw, way_out.id
    return None, None


def object_references(state: EpisodeState) -> dict[str, str]:
    """Observed node identities mapped to their current exact display references."""
    return {
        node_id: f"{room_display_id(state, room)}/{label}"
        for room in rendered_rooms(state)
        for node_id, label in display_ids(state, room).items()
    }


def assign_object_handles(state: EpisodeState) -> None:
    """Allocate monotonic object ids to every referenced object that has none."""
    following = max(state.object_handles.values(), default=0) + 1
    for identity in object_references(state):
        if identity not in state.object_handles:
            state.object_handles[identity] = following
            following += 1


def object_name(state: EpisodeState, node_id: str, grid: dict | None = None) -> str:
    """A live object as ``nav_state.md`` names it, ``bed@72/1.2``: its category and where it stands
    from the body, or its category alone off the body's floor. ``grid`` defaults to
    `floor_grid`, so every caller places an object at its evidence cells."""
    instance = state.live.instances.get(node_id)
    if instance is None:
        return node_id
    place = instance_placement(state, node_id, grid if grid is not None else floor_grid(state))
    return category_token(instance.category) + ("" if place is None else place.token())


def category_token(category: str) -> str:
    """``category`` as one word, every run of other characters an underscore: ``door/window``
    reads ``door_window``."""
    return re.sub(r"\W+", "_", category.strip()).strip("_")


#: A placement's width, which a link carries and a target ignores.
_WIDTH = r"(?:/\d+(?:\.\d+)?)?"
_RE_OBJECT = re.compile(
    r"^(?P<unsure>~?)(?P<category>[^\W\d]\w*?)\s*"
    r"(?:@(?P<bearing>-?\d+)/(?P<distance>\d+(?:\.\d+)?)" + _WIDTH
    + r"(?:\s+rev=(?P<revision>\d+))?)?$"
)


def resolve_object_handle(state: EpisodeState, ref: str) -> str:
    """Resolve an object reference to its exact ``<area>/<label>`` reference.

    An object is named by its category and, optionally, where it stands: ``door``,
    ``door@72/1.2`` or ``door@72/1.2 rev=93``. The placement names a point from the body's pose
    at that revision, or the current pose without one, and the observed object of that category
    on the body's floor nearest the point wins. A placement with no category, ``@-22/1.5``,
    resolves to `point_reference`. Any other reference returns unchanged.
    """
    point = point_reference(state, ref)
    if point is not None:
        return point
    token = ref.strip()
    references = object_references(state)
    node_id = nearest_object(state, token, references)
    return token if node_id is None else references[node_id]


def nearest_object(state: EpisodeState, token: str, candidates: Iterable[str]) -> str | None:
    """The node id among ``candidates`` that ``chair``, ``chair@72/1.2`` or
    ``chair@72/1.2 rev=93`` names: the observed object of that category on the body's floor
    nearest the point the placement names, or nearest the body for a bare category. ``None``
    where ``token`` is no object name, or a bare category no candidate carries."""
    match = _RE_OBJECT.match(token.strip())
    if match is None:
        return None
    category = match["category"]
    candidates = [
        node_id for node_id in candidates
        if node_id in state.live.instances
        and category_token(state.live.instances[node_id].category) == category
    ]
    if not candidates:
        if match["bearing"] is None and not match["unsure"]:
            return None
        raise _invalid(f"no observed {category} on this floor")
    if match["unsure"]:
        raise _invalid(f"{token!r} has no known area; walk or look toward its area instead")
    origin = _origin(state, match["revision"])
    point = origin if match["bearing"] is None else _placed(
        origin, int(match["bearing"]), float(match["distance"]),
    )
    grid = floor_grid(state)
    placed = [(node_id, instance_point(state, node_id, origin, grid)) for node_id in candidates]
    placed = [(node_id, at) for node_id, at in placed if at is not None]
    if not placed:
        raise _invalid(f"no observed {category} on this floor")
    node_id, _at = min(placed, key=lambda item: math.hypot(item[1][0] - point[0],
                                                           item[1][2] - point[2]))
    return node_id


_RE_POINT = re.compile(
    r"^@(?P<bearing>-?\d+)/(?P<distance>\d+(?:\.\d+)?)" + _WIDTH
    + r"(?:\s+rev=(?P<revision>\d+))?$"
)
_RE_WORLD_POINT = re.compile(r"point@(?P<x>-?\d+\.\d+),(?P<z>-?\d+\.\d+)")


def point_reference(state: EpisodeState, token: str) -> str | None:
    """The world point a placement with no category names, as ``point@<x>,<z>``, or ``None``.

    ``@-22/1.5`` is measured from the body's current pose and ``@-22/1.5 rev=93`` from its pose
    at revision 93, so the reference stays one spot on the floor however the body moves.
    """
    match = _RE_POINT.match(token.strip())
    if match is None:
        return None
    point = _placed(_origin(state, match["revision"]), int(match["bearing"]),
                    float(match["distance"]))
    return f"point@{point[0]:.2f},{point[2]:.2f}"


def world_point(state: EpisodeState, ref: str) -> list[float] | None:
    """The ``[x, y, z]`` a ``point@<x>,<z>`` reference names, at the body's height."""
    match = _RE_WORLD_POINT.fullmatch(ref.strip())
    if match is None or len(state.live.position or []) < 3:
        return None
    return [float(match["x"]), float(state.live.position[1]), float(match["z"])]


def _origin(state: EpisodeState, revision: str | None) -> list[float]:
    """The body's pose now, or at ``revision`` where one is named.

    The body moves only within a step, so its pose at a revision is the pose the last step at or
    before that revision recorded.
    """
    origin = list(state.live.position or [])
    if revision is not None:
        step = next((step for step in reversed(state.graph.log)
                     if step.revision <= int(revision) and step.pose is not None), None)
        if step is None:
            raise _invalid(f"no recorded body pose at rev={revision}")
        origin = list(step.pose)
    if len(origin) < 3:
        raise _invalid("the body has no recorded pose")
    return origin


def _placed(origin: list[float], bearing_deg: int, distance_m: float) -> list[float]:
    """The point ``distance_m`` from ``origin`` along world bearing ``bearing_deg``."""
    bearing = math.radians(bearing_deg)
    return [origin[0] + distance_m * math.sin(bearing), origin[1],
            origin[2] + distance_m * math.cos(bearing)]


def _invalid(message: str) -> a11_status.StatusException:
    return a11_status.Status(code=a11_status.StatusCode.INVALID_ARGUMENT,
                             message=message).to_exception()


def find_node_ref(state: EpisodeState, ref: str) -> list[tuple[str, str]]:
    """Every ``(room, node_id)`` a revealed node's label names, in visit order.

    Labels are unique within a room but not across the house, so a bare ``ceiling`` matches one
    per room that has revealed one. ``A2/ceiling`` names the room as well, which is how a
    repeated label is addressed down to one.

    A live capture records what it renders in the area that thing stands in, which need not be
    an area the body has entered, so the search runs over every rendered area (`rendered_rooms`).
    Visited rooms come first, in visit order, and a label they share is theirs.
    """
    ref = resolve_object_handle(state, ref)
    display, sep, label = ref.strip().rpartition("/")
    if sep and not label.isdigit():
        room = resolve_room_display_id(state, display)
        rooms = [room] if room is not None else []
    else:
        label = ref.strip()
        visited = sorted(state.graph.visited_rooms, key=state.graph.visit_order.index)
        rooms = visited + [room for room in rendered_rooms(state) if room not in state.graph.visited_rooms]
    return [
        (room, node_id)
        for room in rooms
        for node_id, shown in display_ids(state, room).items()
        if shown == label
    ]


def location_status(state: EpisodeState) -> str:
    """The model's area judgment, without consulting reveal-plan exhaustion."""
    if state.graph.location in state.graph.concluded_rooms:
        return "concluded_early"
    return "needs_look_around"


# ── The projection ──────────────────────────────────────────────────────────


def _floor_supporters(state: EpisodeState, node_ids: set[str]) -> dict[str, str]:
    """Observed objects resting at the height of a floor plane on the same map layer.

    A first view often sees an object but not the floor patch directly beneath it. The semantic
    floor instance still establishes the plane height; horizontal distance only chooses between
    floor instances at that height.

    Only an instance the detector classed as floor supplies a plane; under no detector
    perception none does, and this returns nothing.
    """
    floors = {
        node_id: instance
        for node_id, instance in state.live.instances.items()
        if node_id in node_ids
        and instance.surface_kind == "floor"
        and instance.aabb_min
    }
    found: dict[str, str] = {}
    for node_id, instance in state.live.instances.items():
        if (
            node_id not in node_ids
            or instance.surface_kind is not None
            or not instance.aabb_min
            or not instance.aabb_max
        ):
            continue
        candidates = []
        for floor_id, floor in floors.items():
            if not set(instance.evidence_cells) & set(floor.evidence_cells):
                continue
            vertical = abs(instance.aabb_min[1] - floor.aabb_min[1])
            if vertical > _FLOOR_SUPPORT_HEIGHT_M:
                continue
            dx = max(
                floor.aabb_min[0] - instance.aabb_max[0],
                instance.aabb_min[0] - floor.aabb_max[0],
                0.0,
            )
            dz = max(
                floor.aabb_min[2] - instance.aabb_max[2],
                instance.aabb_min[2] - floor.aabb_max[2],
                0.0,
            )
            candidates.append((dx * dx + dz * dz, vertical, floor_id))
        if candidates:
            found[node_id] = min(candidates)[2]
    return found


def _physical_supporters(
    state: EpisodeState, floor_index: int, node_ids: set[str]
) -> dict[str, str]:
    """Each placeable node's supporting object on ``floor_index``, from the observed boxes.

    VLA-3D's ``on`` and ``hanging_on`` tests run over the boxes of the placeable objects
    with evidence on the floor, every object one class so that no class table gates a result.
    A node held by several anchors takes the ``on`` one before a ``hanging_on`` one, then the
    one sharing the most of its footprint, then the smaller box.

    Floors and walls support nothing: an object standing on one sits in its area directly. An
    ``on`` anchor's bottom lies below the node's and a ``hanging_on`` anchor's well below it,
    so supporters form no cycle.
    """
    objects = {}
    for node_id, instance in state.live.instances.items():
        if (
            node_id in node_ids
            and instance.surface_kind is None
            and floor_index in instance.evidence_cells
            and len(instance.aabb_min) == 3
            and len(instance.aabb_max) == 3
        ):
            bounds = list(zip(instance.aabb_min, instance.aabb_max))
            center = [(low + high) / 2 for low, high in bounds]
            size = [high - low for low, high in bounds]
            objects[node_id] = {
                "object_id": node_id, "center": center,
                "size": size, "bbox": relations.object_aabb_corners(center, size),
            }
    found = relations.compute_containment(list(objects.values()))
    candidates: dict[str, list[tuple[bool, float, float, str]]] = {}
    for relation in ("on", "hanging_on"):
        for anchor, targets in found[relation].items():
            for target in targets:
                candidates.setdefault(target, []).append((
                    relation != "on",
                    -relations.calculate_iom_poly(objects[target], objects[anchor]),
                    objects[anchor]["size"][0] * objects[anchor]["size"][2],
                    anchor,
                ))
    return {target: min(options)[3] for target, options in candidates.items()}


def _instance_supporters(state: EpisodeState, node_ids: set[str]) -> dict[str, str]:
    """The persisted supporter of each of ``node_ids`` that rests on another of them."""
    return {
        node_id: instance.supporter
        for node_id, instance in state.live.instances.items()
        if node_id in node_ids and instance.supporter in node_ids
    }


def resting_root(state: EpisodeState, room: str, node_id: str) -> str:
    """The outermost placeable object ``node_id`` rests on, or ``node_id``.

    The chain follows ``room``'s containment tree, as `_live_nodes` nests it, and stops below a
    floor, wall, or ceiling surface.
    """
    supporter_of = _instance_supporters(state, set(known_ids(state, room)))
    while node_id in supporter_of:
        supporter_id = supporter_of[node_id]
        supporter = state.live.instances.get(supporter_id)
        if supporter is None or supporter.surface_kind is not None:
            break
        node_id = supporter_id
    return node_id


def _live_nodes(state: EpisodeState, room: str) -> list[KnownNode]:
    """One area's contents, as the tree `KnownNode.render` walks.

    Physical nesting comes from each instance's persisted ``supporter``: an object nests under
    the object it rests on. Everything else follows at the top level in discovery order.

    Depth 1 is a room's own top level, matching the indentation a ground-truth room file gives
    a node directly inside the room, so both kinds of house render and parse as one format.
    """
    held = set(known_ids(state, room))
    disp = display_ids(state, room)
    grid = floor_grid(state)
    supporter_of = _instance_supporters(state, held)
    resting_on: dict[str, list[str]] = {}
    for object_id, supporter_id in supporter_of.items():
        resting_on.setdefault(supporter_id, []).append(object_id)

    def build(node_id: str, depth: int) -> KnownNode:
        instance = state.live.instances.get(node_id)
        node = KnownNode(
            label=disp.get(node_id) or node_id, depth=depth,
            place=instance_placement(state, node_id, grid),
        )
        for child_id in resting_on.get(node_id, []):
            node.children.append(build(child_id, depth + 1))
        return node

    grouped: set[str] = set(supporter_of)
    nodes: list[KnownNode] = []
    nodes.extend(
        build(node_id, 1)
        for node_id in discovery_order(state, room)
        if node_id not in grouped and node_id not in supporter_of
    )
    return nodes


def _room_view(
    state: EpisodeState, room: str, provisional: dict[str, str] | None = None,
) -> RoomView:
    """One area's block of the view.

    ``provisional`` is `provisional_object_areas` for ``state``, computed here when omitted.

    The heading is the model's own label for the area, or `UNNAMED_ROOM`: HM3D carries no
    room type. Its contents are the instances the captures placed there, followed by the
    objects `provisional_object_areas` files beside it.
    """
    label = UNNAMED_ROOM
    if room in state.graph.area_names:
        label = f"{state.graph.area_names[room].display_name}?"
    nodes = _live_nodes(state, room)
    if provisional is None:
        provisional = provisional_object_areas(state)
    labels = display_ids(state, "")
    grid = floor_grid(state)
    nodes.extend(
        KnownNode(
            label=labels.get(node_id, node_id), depth=1, unconfirmed=True,
            place=instance_placement(state, node_id, grid),
        )
        for node_id in discovery_order(state, "")
        if provisional.get(node_id) == room
        and not world.is_surface_category(state.live.instances[node_id].category)
    )
    concluded = room in state.graph.concluded_rooms
    return RoomView(
        display_id=room_display_id(state, room),
        label=label,
        is_current=(room == state.graph.location),
        entered=room in state.graph.visited_rooms,
        place=_area_placements(state).get(room),
        nodes=nodes,
        unsearched=unsearched_words(state, room),
        concluded_early=concluded,
        unknown_remaining=not concluded,
    )


def unsearched_words(state: EpisodeState, room: str) -> dict[str, int]:
    """Each vocabulary word captures searched for over less than all of live area ``room``'s
    floor, in the order added, with the whole percent of its floor cells they searched,
    rounded down; none for any other room."""
    if not state.live.vocabulary:
        return {}
    for floor_index, held in state.live.areas.items():
        area = next((area for area in held if area.id == room), None)
        if area is None or not area.cells:
            continue
        searched = state.live.evidence.vocabulary_cells.get(floor_index, {})
        counts = [searched.get(cell, 0) for cell in area.cells]
        shares = {
            word: sum(count > index for count in counts)
            for index, word in enumerate(state.live.vocabulary)
        }
        return {word: 100 * found // len(counts)
                for word, found in shares.items() if found < len(counts)}
    return {}


def frontier_number(frontier_id: str) -> int:
    """The numeral an opening's id ends in, which is the door number a step names it by."""
    tail = frontier_id.rsplit("/", 1)[-1]
    return int(tail) if tail.isdigit() else 0


def visible_area_edges(state: EpisodeState) -> set[tuple[str, str]]:
    """Area pairs joined by a shared boundary in the surveyed 2D floor."""
    visible = set(rendered_rooms(state))
    try:
        grids = world.live_map_grids(state.dataset, state.house, state.body)
    except a11_status.StatusException:
        return set()
    found: set[tuple[str, str]] = set()
    for floor_index, held in state.live.areas.items():
        if not 0 <= floor_index < len(grids):
            continue
        width = int(grids[floor_index]["gw"])
        by_cell = {
            cell: area.id
            for area in held
            if area.id in visible
            for cell in area.cells
        }
        for cell, area in by_cell.items():
            _, col = divmod(cell, width)
            neighbors = []
            if col + 1 < width:
                neighbors.append(cell + 1)
            neighbors.append(cell + width)
            for near in neighbors:
                other = by_cell.get(near)
                if other is not None and other != area:
                    found.add(tuple(sorted((area, other))))
    return found


def provisional_object_areas(state: EpisodeState) -> dict[str, str]:
    """Nearest surveyed area for each observed object beyond segmented floor.

    The result is an unconfirmed spatial relation. It does not change an instance's room or
    make the object an area-qualified navigation target. An object with no segmented area on
    its evidence floors falls back to the body's rendered area.
    """
    try:
        grids = world.live_map_grids(state.dataset, state.house, state.body)
    except a11_status.StatusException:
        return {}
    visible = set(rendered_rooms(state))
    area_points: dict[int, list[tuple[str, tuple[int, int, int, int], list[tuple[int, int]]]]]
    area_points = {}
    for floor_index, held in state.live.areas.items():
        if not 0 <= floor_index < len(grids):
            continue
        width = int(grids[floor_index]["gw"])
        for area in held:
            if area.id not in visible or not area.cells:
                continue
            points = [divmod(cell, width) for cell in area.cells]
            rows = [point[0] for point in points]
            cols = [point[1] for point in points]
            bounds = (min(rows), max(rows), min(cols), max(cols))
            area_points.setdefault(floor_index, []).append((area.id, bounds, points))
    found: dict[str, str] = {}
    for node_id in known_ids(state, ""):
        instance = state.live.instances.get(node_id)
        if instance is None or instance.surface_kind is not None:
            continue
        best: tuple[float, str] | None = None
        for floor_index, evidence in instance.evidence_cells.items():
            if not evidence or not 0 <= floor_index < len(grids):
                continue
            width = int(grids[floor_index]["gw"])
            points = [divmod(cell, width) for cell in evidence]
            row = sum(point[0] for point in points) / len(points)
            col = sum(point[1] for point in points) / len(points)
            voxel = float(grids[floor_index].get("voxel_m", 1.0))
            for area_id, (low_row, high_row, low_col, high_col), points in area_points.get(
                floor_index, [],
            ):
                gap_row = max(0.0, low_row - row, row - high_row)
                gap_col = max(0.0, low_col - col, col - high_col)
                if best is not None and (gap_row ** 2 + gap_col ** 2) * voxel * voxel > best[0]:
                    continue
                distance = min(
                    (area_row - row) ** 2 + (area_col - col) ** 2
                    for area_row, area_col in points
                ) * voxel * voxel
                candidate = (distance, area_id)
                if best is None or candidate < best:
                    best = candidate
        if best is not None:
            found[node_id] = best[1]
        elif state.graph.location in visible:
            found[node_id] = state.graph.location
    return found


def _edges(state: EpisodeState) -> list[object]:
    """The ``## edges`` block: walked edges, observed boundaries, then frontiers.

    A frontier is a surveyed-floor boundary into unseen space that no walk has crossed. It
    renders as ``A0:F2``; its number comes from the stored frontier id, so it survives the
    survey growing around it.
    """
    out: list[object] = []
    seen: set[tuple[str, str]] = set()
    centroids = _centroids(state)
    for room in sorted(state.graph.visited_rooms, key=state.graph.visit_order.index):
        for a, b in sorted(state.graph.traversed_edges):
            if room not in (a, b) or (a, b) in seen:
                continue
            seen.add((a, b))
            out.append(TraversedEdge(
                a=room_display_id(state, a), b=room_display_id(state, b),
                place=_edge_placement(centroids, a, b),
            ))
    for a, b in sorted(visible_area_edges(state) - state.graph.traversed_edges):
        out.append(ObservedEdge(
            a=room_display_id(state, a), b=room_display_id(state, b),
            place=_edge_placement(centroids, a, b),
        ))
    seen_frontiers: set[str] = set()
    grid = floor_grid(state)
    for room in rendered_rooms(state):
        for way_out in state.live.openings.get(room) or []:
            if way_out.walked or way_out.id in seen_frontiers:
                continue
            seen_frontiers.add(way_out.id)
            place = placement(state, way_out.position, way_out.floor_index)
            if place is not None and grid is not None:
                place.width_m = round(len(way_out.cells) * float(grid["voxel_m"]), 1)
            out.append(OpenDoor(
                room=room_display_id(state, room),
                door=frontier_number(way_out.id),
                unseen_boundary=True,
                place=place,
            ))
    return out


def _mission_view(state: EpisodeState) -> MissionView | None:
    mission = state.mission
    # An exploration episode carries a blank instruction, and the view then omits the line.
    if mission is None or (mission.instruction == "" and not mission.answer):
        return None
    return MissionView(
        instruction=mission.instruction,
        answer=[one.label for one in mission.answer],
        answered_step=mission.answered_step,
    )


def rendered_rooms(state: EpisodeState) -> list[str]:
    """Every area with a block of its own, in display order.

    Every live area segmented from surveyed floor draws a block, including one with no revealed
    contents. The body's provisional area also remains visible until floor evidence places it.
    `RoomView.entered` marks whether the body has stood in it.
    """
    active = {area.id for floor in state.live.areas.values() for area in floor}
    areas = active or (set(state.graph.visited_rooms) | {
        area for area, ids in state.live.revealed_ids.items() if ids
    })
    if state.graph.location in state.graph.visited_rooms:
        areas.add(state.graph.location)
    # A replayed entry can carry live_revealed_ids from state later than its own visit_order
    # snapshot (`agent.records.replay`), naming an area that snapshot never registered.
    areas &= set(state.graph.visit_order)
    return sorted(areas, key=state.graph.visit_order.index)


def _progress(state: EpisodeState, view: NavStateDoc) -> NavigationProgress | None:
    """Retain a named route across looks using recorded walk feedback.

    Remaining distance is the last measurement, not a recomputed path. A named
    destination absent from the current view carries `destination_unavailable`.
    """
    latest = None
    for entry in reversed(state.graph.log):
        progress = entry.progress
        if progress is None or entry.refused:
            continue
        if latest is None:
            latest = progress.model_copy(deep=True)
        destination = progress.destination or ""
        if progress.action != "walk" or not destination:
            continue
        latest.destination = destination
        latest.status = progress.status
        latest.remaining_metres = progress.remaining_metres
        references = {room.display_id for room in view.rooms}
        references.update(
            frontier_display_ref(edge.room, edge.door)
            if edge.unseen_boundary else f"{edge.room}/{edge.door}"
            for edge in view.edges if isinstance(edge, OpenDoor)
        )
        references.update(
            f"{edge.room}/{edge.door}" for edge in view.edges
            if isinstance(edge, OpenDoor) and edge.unseen_boundary
        )
        for room in view.rooms:
            for root in room.nodes:
                for node in root.walk():
                    if node.unconfirmed:
                        continue
                    references.update((node.label, f"{room.display_id}/{node.label}"))
        if destination not in references:
            latest.status = "destination_unavailable"
            latest.remaining_metres = None
        break
    return latest


def unplaced_objects(
    state: EpisodeState, *, include_provisional: bool = True,
    provisional: dict[str, str] | None = None,
) -> list[str]:
    """Observed non-structural objects that no named area holds, by display name.

    A capture files the objects around a body whose own area is not segmented yet under the
    empty location, so the area-by-area view lists none of them. ``provisional`` is
    `provisional_object_areas` for ``state``, computed here when omitted and needed.
    """
    placed = {
        node_id for area, ids in state.live.revealed_ids.items() if area for node_id in ids
    }
    if include_provisional:
        provisional = {}
    elif provisional is None:
        provisional = provisional_object_areas(state)
    return [
        live_label(state, node_id)
        for node_id, instance in state.live.instances.items()
        if node_id not in placed
        and node_id not in provisional
        and not world.is_surface_category(instance.category)
    ]


def project(state: EpisodeState) -> NavStateDoc:
    """The fog-of-war view of ``state``. Needs the materialized house under the data root."""
    provisional = provisional_object_areas(state)
    view = NavStateDoc(
        dataset=state.dataset,
        house=state.house,
        location=room_display_id(state, state.graph.location),
        location_status=location_status(state),
        mission=_mission_view(state),
        edges=_edges(state),
        unplaced=unplaced_objects(state, include_provisional=False, provisional=provisional),
        rooms=[_room_view(state, room, provisional) for room in rendered_rooms(state)],
    )
    view.progress = _progress(state, view)
    return view


__all__ = [
    "discovery_order",
    "display_ids",
    "door_number",
    "find_node_ref",
    "is_episode_complete",
    "known_ids",
    "location_status",
    "frontier_display_ref",
    "project",
    "rendered_rooms",
    "resolve_room_display_id",
    "resolve_room_edge_ref",
    "room_display_id",
    "room_movement_ready",
]

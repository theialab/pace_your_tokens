"""Read observed references and shortest routes through surveyed floor."""

from __future__ import annotations

from collections import OrderedDict
import math
import re

import a11

from agent import benchmarks, types
from agent.mapping import nav
from agent.sim import world
from agent.benchmarks import APPROACH_STANDOFF_M, SUCCESS_RADIUS_M, object_distance
from agent.sim import AGENT_RADIUS_M, BODIES
from agent.mapping.floor_paths import (
    FloorPaths, navmesh_legs, navmesh_obstacles, route_length, routing_cells, segment_is_allowed,
    shortcut_route, walked_cells,
)
from agent.mapping import frontier, open_floor
from agent.sim import sim
from agent.state import (
    EpisodeState,
    KnownNode,
    LiveArea,
    LiveInstance,
    Frontier,
    NavStateDoc,
    ObservedEdge,
    OpenDoor,
    Placement,
    RoomView,
    TraversedEdge,
    is_frontier_ref,
)


def _category(label: str) -> str:
    """Remove a rendered instance suffix from a label."""
    return re.sub(r"_\d+$", "", label)


def view_documents(view: NavStateDoc) -> list[types.GraphDocument]:
    """Build area documents from one projected navigation view."""
    connected: dict[str, set[str]] = {room.display_id: set() for room in view.rooms}
    for edge in view.edges:
        if isinstance(edge, (ObservedEdge, TraversedEdge)):
            connected.setdefault(edge.a, set()).add(edge.b)
            connected.setdefault(edge.b, set()).add(edge.a)
    result = []
    for room in view.rooms:
        objects: list[str] = []
        relations: list[str] = []
        for root in room.nodes:
            objects.extend(_category(item.label) for item in root.walk())
            for parent in root.walk():
                relations.extend(
                    f"{_category(child.label)} in {_category(parent.label)}"
                    for child in parent.children
                    if child.depth == parent.depth + 1
                )
        neighbors = sorted(connected.get(room.display_id, set()))
        result.append(types.GraphDocument(
            area=room.display_id,
            objects=objects,
            relations=relations,
            connected=neighbors,
            text="\n".join(room.render()),
        ))
    return result


def route_standpoint(state: EpisodeState, route: types.FloorRoute) -> str:
    """The floor-local view identity at a route's projected stopping pose."""
    if not route.points or route.heading is None:
        return ""
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if not 0 <= route.floor_index < len(grids):
        return ""
    probe = FloorPaths(grids[route.floor_index], (), route.points[-1])
    return open_floor.view_token(route.floor_index, probe.cell(route.points[-1]), route.heading)


def look_sweep_degrees(state: EpisodeState, direction: str) -> float:
    """Return the sweep angle for a relative horizontal look, or toward a frontier, area or object.

    Any direction other than ahead, left, right, up and down names an aim target, with or
    without the ``aim:`` prefix. An area aims at its centroid, `LiveArea.position`, and an
    object at `nav.instance_point`, where its placement measures it.
    """
    if direction not in {"ahead", "left", "right", "up", "down"}:
        ref = nav.resolve_object_handle(state, direction.removeprefix("aim:"))
        aims: list[tuple[str, list[float]]] = []
        if not is_frontier_ref(ref):
            raw = nav.resolve_room_display_id(state, ref)
            area = next((area for areas in state.live.areas.values() for area in areas
                         if area.id == raw), None)
            if area is not None:
                aims = [(ref, area.position)]
            elif hits := nav.find_node_ref(state, ref):
                point = nav.instance_point(state, hits[0][1], list(state.live.position or []),
                                           nav.floor_grid(state))
                aims = [(ref, point)] if point is not None else []
        return aim_degrees(state, ref, aims)
    return {"left": 90.0, "right": -90.0}.get(direction, 0.0)


def faced(state: EpisodeState, node_id: str) -> bool:
    """Whether a level capture from the body's pose already faces the observed object
    ``node_id``, at `nav.instance_point`, as a look toward it would aim."""
    position = list(state.live.position or [])
    heading = nav.instance_heading(state, node_id, position)
    return heading is not None and open_floor.captured_here(state, position, heading, 0.0)


def aim_degrees(state: EpisodeState, ref: str, aims: list[tuple[str, list[float]]]) -> float:
    """The turn that faces ``ref``, a frontier or one of ``aims``' ``(reference, position)``,
    within the aim distance and the camera pan range."""
    target = next((item for item in open_floor.stationary_targets(state, aims=aims)
                   if item.direction == "aim:" + ref), None)
    if target is None:
        raise a11.Status(code=a11.StatusCode.FAILED_PRECONDITION,
                         message="aim is stale, captured, outside camera pan, or beyond 5 m").to_exception()
    return float(target.bearing_degrees)


def frontier_facts(state: EpisodeState) -> dict[str, types.FrontierFacts]:
    """Measured facts for each unwalked frontier on the body's floor, by frontier reference."""
    floor = state.live.floor_index or 0
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if not 0 <= floor < len(grids):
        return {}
    voxel = float(grids[floor]["voxel_m"])
    paths = VisiblePaths(state)
    facts = {}
    for room, way_outs in state.live.openings.items():
        for way_out in way_outs:
            if way_out.walked or way_out.floor_index != floor or not way_out.cells:
                continue
            ref = nav.frontier_display_ref(
                nav.room_display_id(state, room), nav.frontier_number(way_out.id),
            )
            route = paths.route(ref)
            facts[ref] = types.FrontierFacts(
                route_status=route.status,
                route_m=route.distance_m if route.status == "reachable" else None,
                unsurveyed_m=route.unseen_m,
                width_m=len(way_out.cells) * voxel,
                arrived=way_out.arrived,
                gained_m2=way_out.gained_m2,
            )
    return facts


def find(
    state: EpisodeState, kind: str = "object", category: str = "", area: str = "",
    node: str = "",
) -> types.GraphMatches:
    """Match categories exactly and optionally include one observed area subgraph.

    The area subgraph folds same-category leaves into ``category xN``. ``node`` narrows it to
    that node's full subtree, or to every node of that category, with exact labels.
    """
    view = nav.project(state)
    if area:
        raw = nav.resolve_room_display_id(state, area)
        if raw is not None:
            area = nav.room_display_id(state, raw)
    if area and view.room(area) is None:
        raise a11.Status(code=a11.StatusCode.INVALID_ARGUMENT,
                         message=f"no observed area {area!r}").to_exception()
    matches = []
    if kind in {"object", "any"}:
        for room in nav.rendered_rooms(state):
            display = nav.room_display_id(state, room)
            if area and display != area:
                continue
            for node_id, label in nav.display_ids(state, room).items():
                instance = state.live.instances.get(node_id)
                name = instance.category if instance else re.sub(r"_\d+$", "", label)
                if category and types.normalize_category(name) != types.normalize_category(category):
                    continue
                matches.append(types.GraphMatch(ref=f"{display}/{label}", kind="object",
                                               category=name, area=display))
    if kind in {"frontier", "any"} and not category:
        for edge in view.edges:
            if isinstance(edge, OpenDoor) and (not area or edge.room == area):
                matches.append(types.GraphMatch(
                    ref=nav.frontier_display_ref(edge.room, edge.door), kind="frontier",
                    category="frontier", area=edge.room,
                ))
    document = next(
        (item for item in view_documents(view) if item.area == area), None
    ) if area else None
    if document is not None:
        room = view.room(area)
        if node:
            selected = _recalled_nodes(room, node)
            labels = {item.label for root in selected for item in root.walk()}
            matches = [
                item for item in matches
                if item.kind == "object" and item.ref.split("/", 1)[-1] in labels
            ]
            text = "\n".join([
                room.render()[0], *(line for root in selected for line in root.render()),
            ])
        else:
            text = "\n".join(room.render(fold=True))
        document = document.model_copy(update={"text": text})
    connections = [
        edge.render() for edge in view.edges
        if isinstance(edge, (ObservedEdge, TraversedEdge))
        and area in (edge.a, edge.b)
    ] if area else []
    return types.GraphMatches(
        revision=state.revision, matches=matches, document=document,
        area_name=(state.graph.area_names.get(nav.resolve_room_display_id(state, area))
                   if area else None),
        connections=connections,
    )


def _recalled_nodes(room: RoomView, node: str) -> list[KnownNode]:
    """The node labelled ``node`` in ``room``, or else every node of category ``node``."""
    nodes = [item for root in room.nodes for item in root.walk()]
    exact = [item for item in nodes if item.label == node]
    selected = exact or [
        item for item in nodes
        if types.normalize_category(_category(item.label)) == types.normalize_category(node)
    ]
    if not selected:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=f"no observed node or category {node!r} in {room.display_id}",
        ).to_exception()
    return selected


#: Height above the routing floor an object box must reach to block the body.
APPROACH_STEP_M = 0.2

#: Metres around a point target whose cells are the target's own: a capture must reach them to
#: show it, and they block no sight line to it.
POINT_REACH_M = 0.3

#: Extra metres a square-on crossing may add over the plain route to a frontier or area.
CROSSING_SLACK_M = 0.5


def body_obstacles(state: EpisodeState, floor_height: float) -> list[LiveInstance]:
    """Observed objects whose boxes reach into the body's height band above ``floor_height``."""
    return [
        instance for instance in state.live.instances.values()
        if instance.surface_kind is None
        and len(instance.aabb_min) == 3 and len(instance.aabb_max) == 3
        and _raised(instance, floor_height)
        and instance.aabb_min[1] < floor_height + BODIES[state.body].height_m
    ]


def _raised(instance: LiveInstance, floor_height: float) -> bool:
    return len(instance.aabb_max) == 3 and instance.aabb_max[1] > floor_height + APPROACH_STEP_M


class ObjectApproach:
    """Find floor cells from which an observed object's bounds can be approached.

    ``obstacles``, as `body_obstacles` lists them, keep an approach cell at least the body's
    ``radius_m`` from their observed footprints on ``floor``, `clear`. An object with
    `LiveInstance.sight_cells` on ``floor`` is in sight from those cells alone, `sees`.
    """

    def __init__(
        self, paths: FloorPaths, walls: set[int], obstacles: list[LiveInstance] | None = None,
        floor: int = 0, radius_m: float = AGENT_RADIUS_M,
        standoff_m: float = APPROACH_STANDOFF_M,
    ) -> None:
        self.paths = paths
        self.radius_m = radius_m
        self.standoff_m = standoff_m
        self.walls = walls
        self.obstacles = obstacles or []
        self.floor = floor
        self._sight: dict[str, set[int]] = {}

    def object_cells(
        self, instance: LiveInstance, cells: set[int], radius: float | None = None,
        reached_only: bool = True, holder: LiveInstance | None = None,
    ) -> set[int]:
        """Cells with a wall-free line to ``instance``'s box (`sees`) at the approach distance.

        With ``radius``, the cells' horizontal distance to the box is capped there, as
        `agent.benchmarks.metrics.score` measures success. Where no such cell lies under the
        sensor's rays to the object, the cells with a wall-free line to its box are in sight
        instead: rays that reach an object over furniture cover no floor beside it. The cells
        in sight group into
        8-connected patches, `frontier.clusters`, and each patch's band keeps its cells within
        half a voxel of its distance nearest ``standoff_m``, `APPROACH_STANDOFF_M` by default. `facing` narrows the bands
        together, and a route ends in the kept cells it reaches first. Without ``radius``, the
        kept cells lie within half a voxel of the nearest such cell. ``holder``, the outermost
        placeable object ``instance`` rests on, takes over that cap: a pillow on an L-shaped
        sofa keeps the cells within ``radius`` of the sofa. ``reached_only`` drops cells the source has no route to.
        """
        holder = holder or instance
        reached = (self.paths.distance.keys() & cells) if reached_only else set(cells)
        reached = self.clear(reached, instance) or reached
        if radius is not None and len(holder.aabb_min) == 3 and len(holder.aabb_max) == 3:
            low = self.paths.cell(
                [holder.aabb_min[0] - radius, 0.0, holder.aabb_min[2] - radius]
            )
            high = self.paths.cell(
                [holder.aabb_max[0] + radius, 0.0, holder.aabb_max[2] + radius]
            )
            if low >= 0 and high >= 0:
                (row_low, col_low), (row_high, col_high) = (
                    divmod(low, self.paths.width), divmod(high, self.paths.width)
                )
                reached = {
                    cell for cell in reached
                    if row_low <= cell // self.paths.width <= row_high
                    and col_low <= cell % self.paths.width <= col_high
                }
        measured = [
            (object_distance(
                self.paths.point(cell), instance.position,
                instance.aabb_min, instance.aabb_max,
            ), cell)
            for cell in reached
            if radius is None or object_distance(
                self.paths.point(cell), holder.position, holder.aabb_min, holder.aabb_max,
            ) <= radius
        ]
        if radius is not None:
            in_sight = {cell for _distance, cell in measured if self.sees(cell, instance)}
            if not in_sight and instance.sight_cells.get(self.floor):
                in_sight = {
                    cell for _distance, cell in measured
                    if self.sees(cell, instance, rays=False)
                }
            standoff = {
                cell: abs(distance - self.standoff_m)
                for distance, cell in measured if cell in in_sight
            }
            bands = []
            for patch in frontier.clusters(self.paths.grid, set(standoff)):
                best = min(standoff[cell] for cell in patch)
                bands.append(
                    {cell for cell in patch if standoff[cell] <= best + self.paths.voxel / 2}
                )
            return self.facing(bands, instance)
        found: set[int] = set()
        for distance, cell in sorted(measured):
            if found and distance > nearest + self.paths.voxel / 2:
                break
            if self.sees(cell, instance):
                nearest = min(nearest, distance) if found else distance
                found.add(cell)
        return found

    def facing(self, bands: list[set[int]], instance: LiveInstance) -> set[int]:
        """The cells of ``bands`` that face ``instance``'s box most squarely.

        A cell is square to a face where it lies half a voxel inside the box's extent along x
        or z, off the face's edges, so the object fills the view head-on rather than from a
        corner; a face narrower than a voxel takes the voxel about its centre. Where any band
        holds such cells, each 8-connected run of them keeps its `frontier.middle_cell`, as a
        seam stops at its middle, and bands facing only a corner are dropped. Otherwise each band keeps
        its cells within half a voxel of its least offset off a face's extent. An object with
        no box keeps every band.
        """
        if len(instance.aabb_min) != 3 or len(instance.aabb_max) != 3:
            return set().union(*bands)
        inset = self.paths.voxel / 2
        spans = []
        for axis in (0, 2):
            low, high = sorted((instance.aabb_min[axis], instance.aabb_max[axis]))
            middle = (low + high) / 2
            spans.append(
                (axis, min(low + inset, middle - inset), max(high - inset, middle + inset))
            )

        def offset(cell: int) -> float:
            point = self.paths.point(cell)
            return min(
                max(low - point[axis], 0.0, point[axis] - high) for axis, low, high in spans
            )

        square = {cell for band in bands for cell in band if offset(cell) == 0.0}
        if square:
            return {
                frontier.middle_cell(sorted(run), self.paths.width)
                for run in frontier.clusters(self.paths.grid, square)
            }
        kept: set[int] = set()
        for band in bands:
            least = min(map(offset, band))
            kept.update(cell for cell in band if offset(cell) <= least + inset)
        return kept

    def clear(self, cells: set[int], instance: LiveInstance) -> set[int]:
        """``cells`` at least ``radius_m`` from every obstacle and a raised target.

        An object's extent is its `LiveInstance.evidence_cells` on the floor, and its box where
        it has none there: the box of an L-shaped bath surround covers the open floor in front
        of the bath. A raised target is one whose box tops `APPROACH_STEP_M` above the routing
        floor, so a wall-mounted object keeps the body out from under it.
        """
        floor_height = self.paths.start[1] if len(self.paths.start) == 3 else None
        shapes = list(self.obstacles)
        if floor_height is not None and _raised(instance, floor_height):
            shapes.append(instance)
        width, voxel = self.paths.width, self.paths.voxel
        reach = math.ceil(self.radius_m / voxel)
        disk = [
            row * width + col for row in range(-reach, reach + 1)
            for col in range(-reach, reach + 1)
            if math.hypot(row, col) * voxel < self.radius_m
        ]
        footprint = {
            cell for shape in shapes for cell in shape.evidence_cells.get(self.floor, [])
        }
        boxes = [shape for shape in shapes if not shape.evidence_cells.get(self.floor)]
        return {
            cell for cell in cells
            if not any(cell + offset in footprint for offset in disk)
            and all(
                object_distance(self.paths.point(cell), box.position, box.aabb_min, box.aabb_max)
                >= self.radius_m
                for box in boxes
            )
        }

    def sees(self, cell: int, instance: LiveInstance, rays: bool = True) -> bool:
        """Whether ``instance`` is in sight from ``cell``.

        An instance with `LiveInstance.sight_cells` on this floor is in sight from those cells,
        which lie under the sensor's own rays to it. Without them, or with ``rays`` false, the
        segment from ``cell`` to the nearest box point must cross no wall cell: only sensor
        ``wall_cells`` block, and cells inside the box footprint are the object's own evidence
        and do not block.
        """
        if rays and instance.sight_cells.get(self.floor):
            if instance.node_id not in self._sight:
                self._sight[instance.node_id] = set(instance.sight_cells[self.floor])
            return cell in self._sight[instance.node_id]
        bounded = len(instance.aabb_min) == 3 and len(instance.aabb_max) == 3
        low = instance.aabb_min if bounded else instance.position
        high = instance.aabb_max if bounded else instance.position
        return self._wall_free(cell, low, high)

    def sees_point(self, cell: int, point: list[float]) -> bool:
        """Whether ``point`` is in sight from ``cell``: the segment to within `POINT_REACH_M`
        of it crosses no sensor wall cell outside that patch, so a point on furniture the map
        draws as wall is not hidden by the furniture itself."""
        low = [point[0] - POINT_REACH_M, point[1], point[2] - POINT_REACH_M]
        high = [point[0] + POINT_REACH_M, point[1], point[2] + POINT_REACH_M]
        return self._wall_free(cell, low, high)

    def _wall_free(self, cell: int, low: list[float], high: list[float]) -> bool:
        """Whether the segment from ``cell`` to the nearest point of the box ``low`` to
        ``high`` crosses no wall cell outside it but the cell it ends on."""
        start = self.paths.point(cell)
        end = list(start)
        for axis in (0, 2):
            lower, upper = sorted((low[axis], high[axis]))
            end[axis] = min(max(start[axis], lower), upper)
        own = self.paths.cell(end)
        samples = max(1, math.ceil(math.dist(start[::2], end[::2]) / (self.paths.voxel / 2)))
        for index in range(samples + 1):
            point = [a + (b - a) * index / samples for a, b in zip(start, end)]
            crossed = self.paths.cell(point)
            inside = all(
                min(low[axis], high[axis]) <= point[axis] <= max(low[axis], high[axis])
                for axis in (0, 2)
            )
            if crossed in self.walls and crossed != own and not inside:
                return False
        return True

#: Evidence states and poses whose routing field `VisiblePaths` keeps.
ROUTE_CACHE_STATES = 4

_ROUTING: OrderedDict[
    tuple, tuple[dict, tuple[set[int], set[int], set[int], set[int], FloorPaths]]
] = OrderedDict()


def _routing(
    state: EpisodeState, floor: int, grids: list[dict],
) -> tuple[set[int], set[int], set[int], set[int], FloorPaths]:
    """Walls, blocked cells, surveyed floor, routing cells and the body's distance field.

    The result is kept for the `ROUTE_CACHE_STATES` most recent combinations of grid, floor
    evidence, body pose and trail, and is shared: callers read it and do not mutate it. An
    entry holds its grid, so the grid's ``id`` in the key stays unique while the entry lives.
    """
    grid = grids[floor]
    evidence = state.live.evidence
    floor_cells = frozenset(evidence.floor_cells.get(floor, set()))
    walls = frozenset(evidence.wall_cells.get(floor, set()))
    nav_walls = frozenset(evidence.nav_wall_cells.get(floor, set()))
    contacts = frozenset(evidence.contact_cells.get(floor, set()))
    position = list(state.live.position or [])
    trail = tuple(tuple(pose) for pose in state.live.pose_history)
    key = (id(grid), floor_cells, walls, nav_walls, contacts, tuple(position), trail)
    held = _ROUTING.get(key)
    if held is not None and held[0] is grid:
        _ROUTING.move_to_end(key)
        return held[1]
    blocked = set(walls) | navmesh_obstacles(grid, nav_walls)
    walked = walked_cells(grid, sim.floor_trail(grids, floor, state.live.pose_history))
    cells = routing_cells(
        grid, floor_cells, blocked, position, BODIES[state.body].radius_m,
        unknown_walkable=True, contacts=contacts, walked=walked,
    )
    found = (
        set(walls), blocked, set(floor_cells) - blocked, cells,
        FloorPaths(grid, cells, position),
    )
    _ROUTING[key] = (grid, found)
    while len(_ROUTING) > ROUTE_CACHE_STATES:
        _ROUTING.popitem(last=False)
    return found


class Sight:
    """Sight tests on the body's floor from any of its cells, over one evidence state: the
    walls and the cell index are read once for every test."""

    def __init__(self, state: EpisodeState) -> None:
        floor = state.live.floor_index if state.live.floor_index is not None else 0
        grids = world.live_map_grids(state.dataset, state.house, state.body)
        self.approach: ObjectApproach | None = None
        if 0 <= floor < len(grids):
            walls, _blocked, _surveyed, _cells, paths = _routing(state, floor, grids)
            self.approach = ObjectApproach(
                paths, walls, floor=floor, radius_m=BODIES[state.body].radius_m,
            )

    def _cell(self, origin: list[float]) -> int:
        if self.approach is None or len(origin) != 3:
            return -1
        return self.approach.paths.cell(origin)

    def sees(self, instance: LiveInstance, origin: list[float]) -> bool | None:
        """Whether ``instance`` is in sight from ``origin``'s cell, `ObjectApproach.sees`;
        ``None`` where ``origin`` lies on no cell of the floor grid."""
        cell = self._cell(origin)
        return None if cell < 0 else self.approach.sees(cell, instance)

    def sees_point(self, point: list[float], origin: list[float]) -> bool | None:
        """Whether ``point`` is in sight from ``origin``'s cell, `ObjectApproach.sees_point`;
        ``None`` where ``origin`` lies on no cell of the floor grid."""
        cell = self._cell(origin)
        return None if cell < 0 or len(point) != 3 else self.approach.sees_point(cell, point)


def in_sight(
    state: EpisodeState, instance: LiveInstance, point: list[float] | None = None,
) -> bool | None:
    """Whether ``instance`` is in sight from ``point``'s cell, `Sight.sees`. ``point``
    defaults to the body's position."""
    origin = point if point is not None else state.live.position or []
    return Sight(state).sees(instance, list(origin))


def target_gap(
    state: EpisodeState, instance: LiveInstance, point: list[float] | None = None,
) -> tuple[float | None, bool | None]:
    """Horizontal metres from ``point`` to ``instance``'s box, and `in_sight` from ``point``.

    ``point`` defaults to the body's position. Both are ``None`` without a finite distance.
    `agent.benchmarks.beside_target` renders the pair.
    """
    point = list(point if point is not None else (state.live.position if state.live else []))
    distance = object_distance(point, instance.position, instance.aabb_min, instance.aabb_max)
    if not math.isfinite(distance):
        return None, None
    return round(distance, 2), in_sight(state, instance, point)


def verifies(state: EpisodeState) -> bool:
    """Whether ``state`` offers `reveal`: a setting offering it."""
    return state.live.reveal


def target_shown(instance: LiveInstance) -> bool | None:
    """Whether `reveal` showed ``instance``, or None where it did not;
    `agent.benchmarks.beside_target` reads it as ``shown``."""
    return True if instance.verified in {"viewed", "confirmed"} else None


class VisiblePaths:
    """Resolve visible references on a single floor and episode revision.

    A named source uses the approach reached by the shortest route from the
    body's actual pose. The subsequent leg starts at that same approach.
    """

    def __init__(self, state: EpisodeState, source: str = "here") -> None:
        self.state = state
        self.floor = state.live.floor_index if state.live.floor_index is not None else 0
        grids = world.live_map_grids(state.dataset, state.house, state.body)
        if not 0 <= self.floor < len(grids):
            raise a11.Status(code=a11.StatusCode.FAILED_PRECONDITION,
                             message="the episode has no grid for its current floor").to_exception()
        grid = grids[self.floor]
        self.grid = grid
        self.walls, self.blocked, self.surveyed, cells, self.paths = _routing(
            state, self.floor, grids,
        )
        self.obstacles = (
            body_obstacles(state, self.paths.start[1]) if len(self.paths.start) == 3 else []
        )
        self.source = source.strip()
        self.unplaced = not self.paths.distance
        self.references = {item.ref: item for item in find(state, "any").matches}
        self.views: dict[str, open_floor.Target] = {}
        self.openings: dict[str, Frontier] = {}
        if self.source != "here":
            self.source = self.resolve(self.source)
            _distance, points = self.paths.route(self.grounding(self.source).cells)
            self.unplaced = not points
            if points:
                self.paths = FloorPaths(grids[self.floor], cells, points[-1])

    def resolve(self, ref: str) -> str:
        """Resolve an exact qualified reference, or one unambiguous bare label.

        ``A1:A2``, ``A1~A2`` or ``A1/A2`` with two area ids names the boundary between those
        areas, as ``A1:A2``; `nav.reference_token` turns ``A1:A2`` into ``A1/A2``.
        """
        sides = re.split(r"[:~/]", ref.strip())
        if len(sides) == 2:
            raws = [nav.resolve_room_display_id(self.state, side) for side in sides]
            if None not in raws and raws[0] != raws[1]:
                return ":".join(nav.room_display_id(self.state, raw) for raw in raws)
        ref = nav.reference_token(nav.resolve_object_handle(self.state, ref))
        if (point := nav.world_point(self.state, ref)) is not None:
            self.views[ref] = self.point_target(ref, point)
            return ref
        if ref.startswith(f"view_{self.state.revision}_") and ref not in self.views:
            for target in open_floor.stationary_targets(self.state):
                name = (
                    f"view_{self.state.revision}_"
                    f"{target.token.removeprefix('open_')}"
                )
                self.views[name] = target
                if name == ref:
                    return ref
            for room in nav.rendered_rooms(self.state):
                for node_id in nav.discovery_order(self.state, room):
                    for target in open_floor.object_targets(
                        self.state, node_id, self.paths,
                    ):
                        name = (
                            f"view_{self.state.revision}_"
                            f"{target.token.removeprefix('open_')}"
                        )
                        self.views[name] = target
                        if name == ref:
                            return ref
        if ref == "here" or ref in self.references or ref in self.views:
            return ref
        rooms = {nav.room_display_id(self.state, room) for room in nav.rendered_rooms(self.state)}
        if ref in rooms:
            return ref
        matches = [key for key, item in self.references.items()
                   if item.kind == "object" and key.split("/", 1)[-1] == ref]
        if len(matches) == 1:
            return matches[0]
        if ref.startswith("view_"):
            message = (
                f"{ref!r} was not returned by rank at revision {self.state.revision}."
                " Never edit a view id or carry it across a revision; call rank again, or walk"
                " to an exact observed area, object, or frontier."
            )
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT, message=message
            ).to_exception()
        message = (f"ambiguous object {ref!r}; use " + ", ".join(matches)
                   if matches else f"no observed reference {ref!r}; recall an area to list its objects")
        raise a11.Status(code=a11.StatusCode.INVALID_ARGUMENT, message=message).to_exception()

    def point_target(self, ref: str, point: list[float]) -> open_floor.Target:
        """The stop a ``point@<x>,<z>`` reference names: the reached cell nearest it, surveyed
        or not, as a route may cross unknown floor, facing on along the line from the body."""
        reached = self.paths.distance.keys()
        if not reached:
            raise a11.Status(code=a11.StatusCode.FAILED_PRECONDITION,
                             message="no reached floor to stop on").to_exception()
        cell = min(reached, key=lambda item: (math.dist(self.paths.point(item)[::2], point[::2]),
                                               item))
        body = list(self.state.live.position or point)
        place = nav.placement_between(body, point) or Placement(bearing_deg=0, distance_m=0.0)
        return open_floor.Target(
            token=ref, room="", floor_index=self.floor, cell=cell,
            position=tuple(self.paths.point(cell)),
            heading=math.atan2(point[0] - body[0], point[2] - body[2]),
            bearing_degrees=place.bearing_deg, distance_m=place.distance_m,
        )

    def grounding(self, ref: str) -> types.SpatialGrounding:
        """Give one resolved graph reference its surveyed-floor meaning."""
        if ref == "here":
            cells = {self.paths.cell(self.state.live.position or [])} & self.paths.cells
            return types.SpatialGrounding(
                revision=self.state.revision, reference=ref, kind="pose",
                floor_index=self.floor, cells=cells,
            )
        item = self.references.get(ref)
        if item is not None and item.kind == "frontier":
            cells: set[int] = set()
            heading = None
            room, frontier_id = nav.resolve_room_edge_ref(self.state, ref)
            for way_out in self.state.live.openings.get(room, []):
                if way_out.floor_index == self.floor and way_out.id == frontier_id:
                    self.openings[ref] = way_out
                    target = open_floor.frontier_target(self.state, way_out, self.paths)
                    if target is not None:
                        self.views[ref] = target
                        cells = {target.cell} & self.surveyed
                        heading = target.heading
                    break
            return types.SpatialGrounding(
                revision=self.state.revision, reference=ref, kind="frontier",
                floor_index=self.floor, cells=cells, heading=heading,
            )
        if item is not None:
            hits = nav.find_node_ref(self.state, ref)
            instance = self.state.live.instances.get(hits[0][1]) if hits else None
            cells = (
                self.object_cells(
                    instance, self.surveyed, SUCCESS_RADIUS_M, holder=self.holder(ref),
                )
                if instance else set()
            )
            return types.SpatialGrounding(
                revision=self.state.revision, reference=ref, kind="object",
                floor_index=self.floor, cells=cells,
            )
        if ref in self.views:
            view = self.views[ref]
            point = nav.world_point(self.state, ref) is not None
            return types.SpatialGrounding(
                revision=self.state.revision, reference=ref, kind="view",
                floor_index=self.floor, cells={view.cell} & (self.paths.cells if point
                                                              else self.surveyed),
                heading=view.heading,
            )
        areas = {
            nav.room_display_id(self.state, area.id): area
            for area in self.state.live.areas.get(self.floor, [])
        }
        near, _, far = ref.partition(":")
        if near in areas and far in areas:
            return self.seam(ref, areas[near], areas[far])
        for area in self.state.live.areas.get(self.floor, []):
            if nav.room_display_id(self.state, area.id) == ref:
                return types.SpatialGrounding(
                    revision=self.state.revision, reference=ref, kind="area",
                    floor_index=self.floor, cells=self.area_cells(area),
                )
        rooms = {
            nav.room_display_id(self.state, room)
            for room in nav.rendered_rooms(self.state)
        }
        if ref in rooms:
            return types.SpatialGrounding(
                revision=self.state.revision, reference=ref, kind="area",
                floor_index=self.floor, cells=set(),
            )
        raise ValueError(f"resolved reference {ref!r} has no spatial grounding")

    def area_cells(self, area: LiveArea) -> set[int]:
        """Where a walk to ``area`` may stop: its standable floor.

        Segmentation counts furniture footprints as floor and routing does not, so an area
        segmented from footprints alone holds no standable cell. Its walk stops beside it, on
        surveyed standable floor within `SUCCESS_RADIUS_M`, else on routable floor there.
        Standable floor is surveyed and routable: a surveyed cell the body's raster blocks is
        no place to stop.
        """
        held = set(area.cells or area.core)
        standable = held & self.surveyed & self.paths.cells
        if standable:
            return standable
        width = int(self.grid["gw"])
        reach = int(SUCCESS_RADIUS_M / float(self.grid["voxel_m"]))
        disk = [(row, col) for row in range(-reach, reach + 1)
                for col in range(-reach, reach + 1) if row * row + col * col <= reach * reach]
        ring = {
            cell + row * width + col for cell in held for row, col in disk
            if 0 <= cell % width + col < width
        } - held
        return (ring & self.surveyed & self.paths.cells) or (ring & self.paths.cells)

    def seam(self, ref: str, near: LiveArea, far: LiveArea) -> types.SpatialGrounding:
        """Ground ``near:far`` at the seam cell nearest the middle of ``near``'s floor cells
        touching ``far``, among the standable ones, else among the surveyed ones.

        Segmentation counts furniture footprints as floor, so a seam can run under furniture.
        The stop faces from the seam toward ``far``'s cells across it. Areas sharing no cell
        edge, or a seam with no surveyed cell, give no cells.
        """
        width = int(self.grid["gw"])
        seam, heading = self.seam_cells(near, far)
        surveyed = [cell for cell in seam if cell in self.surveyed]
        placed = [cell for cell in surveyed if cell in self.paths.cells] or surveyed
        cells = set()
        if placed:
            middle = frontier.middle_cell(seam, width)
            cells = {min(placed, key=lambda cell: (
                (cell // width - middle // width) ** 2 + (cell % width - middle % width) ** 2
            ))}
        return types.SpatialGrounding(
            revision=self.state.revision, reference=ref, kind="boundary",
            floor_index=self.floor, cells=cells, heading=heading,
        )

    def seam_cells(self, near: LiveArea, far: LiveArea) -> tuple[list[int], float | None]:
        """``near``'s floor cells sharing an edge with ``far``, and the heading across to ``far``.

        The heading is square to the seam cells' principal axis, on the side of the ``far``
        cells they touch. A seam of fewer than three cells, or with no dominant axis, heads from
        its cells' mean to theirs. Areas sharing no cell edge give no cells and no heading.
        """
        width = int(self.grid["gw"])
        seam, across = frontier.seam_cells(width, near.cells, far.cells)
        if not seam:
            return [], None
        col = sum(cell % width for cell in seam) / len(seam)
        row = sum(cell // width for cell in seam) / len(seam)
        d_col = sum(cell % width for cell in across) / len(across) - col
        d_row = sum(cell // width for cell in across) / len(across) - row
        var_col = sum((cell % width - col) ** 2 for cell in seam)
        var_row = sum((cell // width - row) ** 2 for cell in seam)
        covar = sum((cell % width - col) * (cell // width - row) for cell in seam)
        if len(seam) >= 3 and math.hypot(var_col - var_row, 2 * covar) > 1.0:
            axis = 0.5 * math.atan2(2 * covar, var_col - var_row)
            normal_col, normal_row = -math.sin(axis), math.cos(axis)
            if normal_col * d_col + normal_row * d_row < 0:
                normal_col, normal_row = -normal_col, -normal_row
            d_col, d_row = normal_col, normal_row
        return seam, math.atan2(d_col, d_row)

    def crossings(self, target: str, kind: str) -> list[tuple[int, float]]:
        """Cells where a walk to a frontier or area crosses into it, each with its normal heading.

        A frontier offers its opening's cells, all facing the unsurveyed cells beside them. An
        area offers each neighbouring area's cells along their shared seam, facing across it.
        """
        width, height = int(self.grid["gw"]), int(self.grid["gh"])
        if kind == "frontier" and target in self.openings:
            evidence = self.state.live.evidence
            known = (
                set(evidence.floor_cells.get(self.floor, set()))
                | set(evidence.free_cells.get(self.floor, set()))
                | set(evidence.wall_cells.get(self.floor, set()))
            )
            cells = self.openings[target].cells
            d_row = d_col = 0
            for cell in cells:
                row, col = divmod(cell, width)
                for step_row in (-1, 0, 1):
                    for step_col in (-1, 0, 1):
                        if (
                            (step_row or step_col)
                            and 0 <= row + step_row < height and 0 <= col + step_col < width
                            and (row + step_row) * width + col + step_col not in known
                        ):
                            d_row, d_col = d_row + step_row, d_col + step_col
            if d_row == d_col == 0:
                return []
            heading = math.atan2(d_col, d_row)
            return [(cell, heading) for cell in cells]
        if kind != "area":
            return []
        areas = self.state.live.areas.get(self.floor, [])
        far = next((area for area in areas if nav.room_display_id(self.state, area.id) == target), None)
        result = []
        for near in areas:
            if far is None or near.id == far.id:
                continue
            seam, heading = self.seam_cells(near, far)
            result.extend((cell, heading) for cell in seam if heading is not None)
        return result

    def crossing_route(
        self, field: FloorPaths, crossings: list[tuple[int, float]], goals: set[int],
    ) -> tuple[list[list[float]], float | None]:
        """The shortest route that crosses at one of ``crossings`` square to its heading.

        Each crossing is approached over the last body radius along its heading. `route`
        keeps such a route only within `CROSSING_SLACK_M` of the plain route's length. With
        ``goals``, the route continues along the heading to its first point in ``goals``.
        Returns no points where no crossing has a clear approach.
        """
        best = None
        reach = math.ceil(1.0 / field.voxel)
        for cell, heading in crossings:
            if cell not in field.cells:
                continue
            end = field.point(cell)
            radius = BODIES[self.state.body].radius_m
            pre = [end[0] - math.sin(heading) * radius, end[1],
                   end[2] - math.cos(heading) * radius]
            if field.cell(pre) not in field.distance or not segment_is_allowed(
                pre, end, field.grid, field.cells,
            ):
                continue
            tail = [end]
            if goals:
                inside = next((
                    point for point in (
                        [end[0] + math.sin(heading) * field.voxel * index, end[1],
                         end[2] + math.cos(heading) * field.voxel * index]
                        for index in range(reach + 1)
                    )
                    if field.cell(point) in goals
                ), None)
                if inside is None or not segment_is_allowed(end, inside, field.grid, field.cells):
                    continue
                tail.append(inside)
            cost = field.distance[field.cell(pre)] + route_length([pre, *tail])
            if best is None or (cost, cell) < best[:2]:
                best = (cost, cell, pre, tail, heading)
        if best is None:
            return [], None
        _cost, _cell, pre, tail, heading = best
        _distance, points = field.smooth(field.route({field.cell(pre)})[1])
        for point in tail:
            if math.dist(points[-1][::2], point[::2]) > 1e-6:
                points.extend(field.leg(points[-1], point))
        return points, heading

    def object_cells(
        self, instance: LiveInstance, cells: set[int], radius: float | None = None,
        reached_only: bool = True, holder: LiveInstance | None = None,
    ) -> set[int]:
        """The reachable floor cells from which an object can be approached, at the standoff
        `benchmarks.APPROACH_CELLS_M`."""
        return ObjectApproach(
            self.paths, self.walls, self.obstacles, self.floor,
            BODIES[self.state.body].radius_m, benchmarks.APPROACH_CELLS_M,
        ).object_cells(
            instance, cells, radius, reached_only, holder,
        )

    def sees(self, cell: int, instance: LiveInstance) -> bool:
        """Whether an object is unobstructed from a route cell."""
        return ObjectApproach(
            self.paths, self.walls, self.obstacles, self.floor,
            BODIES[self.state.body].radius_m,
        ).sees(cell, instance)

    def route(self, target: str, closest: bool = False) -> types.FloorRoute:
        """Route from the source to ``target``'s grounding.

        An object routes to reached surveyed cells within `SUCCESS_RADIUS_M` of its box, then to
        reached unknown floor within that radius. With ``closest``, an object with neither
        route ends at the reached surveyed cells nearest its box, and the route says so,
        `types.FloorRoute.closest`. An object resting in, on, or
        hanging on another routes to the cells beside its `holder` nearest it. An area routes
        over the same field as every other target, where unknown floor is walkable, so a route
        crosses an unseen patch surveyed floor encloses. A frontier or an area is entered square
        to its boundary at the crossing giving the shortest route, `crossing_route`; a frontier
        walk stops on its frontier facing through it, and an area walk at its first point inside.
        An area with no such crossing takes the shortest route into it and stops at the first
        route point inside it. `FloorPaths.smooth` straightens every route over the
        cells of the field that planned it.
        """
        target = self.resolve(target)
        grounding = self.grounding(target) if not self.unplaced else None
        goals = grounding.cells if grounding is not None else set()
        distance, points = None, []
        crossed = None
        field = self.paths
        if not self.unplaced and grounding is not None and grounding.kind == "frontier":
            points, crossed = self.crossing_route(field, self.crossings(target, "frontier"), set())
            plain = field.route(goals)[0]
            if points and plain is not None and route_length(points) > plain + CROSSING_SLACK_M:
                points, crossed = [], None
            distance = route_length(points) if points else None
        if not self.unplaced and grounding is not None and grounding.kind == "area":
            crossings = self.crossings(target, "area")
            if goals & field.distance.keys():
                _distance, plain = field.smooth(field.route(goals)[1])
                plain = plain[:next(index for index, point in enumerate(plain)
                                    if field.cell(point) in goals) + 1]
                if field.cell(field.start) not in goals:
                    points, crossed = self.crossing_route(field, crossings, goals)
                if not points or route_length(points) > route_length(plain) + CROSSING_SLACK_M:
                    points, crossed = plain, None
                distance = route_length(points)
        if not self.unplaced and not points:
            field = self.paths
            distance, points = field.route(goals)
            if points:
                distance, points = field.smooth(points)
        unreached = False
        nearest_only = False
        if (
            not self.unplaced
            and grounding is not None
            and grounding.kind == "object"
            and not points
        ):
            hits = nav.find_node_ref(self.state, target)
            instance = self.state.live.instances.get(hits[0][1]) if hits else None
            if instance is not None:
                holder = self.holder(target)
                goals = self.object_cells(
                    instance, self.paths.cells, SUCCESS_RADIUS_M, holder=holder,
                )
                if not goals and closest:
                    goals = self.object_cells(instance, self.surveyed)
                    nearest_only = bool(goals)
                distance, points = self.paths.route(goals)
                if points:
                    distance, points = self.paths.smooth(points)
                unreached = not goals and bool(self.object_cells(
                    instance, self.paths.cells, SUCCESS_RADIUS_M, reached_only=False,
                    holder=holder,
                ))
        if not self.unplaced and not goals and target in self.openings:
            unreached = not open_floor.frontier_reached(
                self.paths, self.openings[target], self.state.body,
            )
        status = ("source_unplaced" if self.unplaced
                  else "no_known_path" if unreached
                  else "target_unplaced" if not goals
                  else "reachable" if points else "no_known_path")
        if status == "reachable" and len(points) > 1:
            points = self.navmesh_route(points)
            distance = route_length(points)
        unseen = sum(
            math.dist(start[::2], end[::2]) for start, end in zip(points, points[1:])
            if self.paths.cell(end) not in self.surveyed
        ) if points else None
        view = self.views.get(target)
        return types.FloorRoute(revision=self.state.revision, source=self.source,
                                target=target, floor_index=self.floor, status=status,
                                distance_m=distance, unseen_m=unseen, points=points,
                                heading=(crossed if crossed is not None
                                         else grounding.heading if grounding is not None
                                         else view.heading if view is not None else None),
                                through=self.through(points),
                                closest=nearest_only and bool(points),
                                straight=self.straight(target))

    def navmesh_route(self, points: list[list[float]]) -> list[list[float]]:
        """``points`` along the episode body's navmesh wherever it stays on surveyed floor.

        Each leg of the grid route, once `shortcut_route` merges grid-scale bends as a walk
        does, takes the navmesh's own path where every part of it lies on surveyed floor, so a
        plan reads no geometry an unsurveyed cell hides; elsewhere it stays straight. The
        result is resampled at one point per cell, as `FloorPaths.smooth` leaves a route.
        Without a navmesh to read, the grid route stands.
        """
        pathfinder = sim.planning_pathfinder(
            self.state.dataset, self.state.house, self.state.body,
        )
        if pathfinder is None:
            return points
        followed = navmesh_legs(
            shortcut_route(points, self.grid, self.paths.cells, sim.ROUTE_SHORTCUT_M),
            self.grid, self.surveyed,
            lambda start, end: sim.solve_path(pathfinder, start, end),
        )
        resampled = [list(followed[0])]
        for end in followed[1:]:
            resampled.extend(self.paths.leg(resampled[-1], end))
        return resampled

    def holder(self, ref: str) -> LiveInstance | None:
        """The outermost placeable object a resolved object ``ref`` rests on, `nav.resting_root`."""
        hits = nav.find_node_ref(self.state, ref)
        if not hits:
            return None
        room, node_id = hits[0]
        return self.state.live.instances.get(nav.resting_root(self.state, room, node_id))

    def through(self, points: list[list[float]]) -> list[str]:
        """The areas ``points`` cross in order, as `types.FloorRoute.through` names them."""
        if len(points) < 2:
            return []
        area_of = {
            cell: area.id
            for area in self.state.live.areas.get(self.floor) or [] for cell in area.cells
        }
        runs: list[list] = []
        for start, end in zip(points, points[1:]):
            cell = self.paths.cell(end)
            label = types.UNSEEN_FLOOR if cell not in self.surveyed else area_of.get(cell)
            if label is None:
                continue
            step = math.dist(start[::2], end[::2])
            if runs and runs[-1][0] == label:
                runs[-1][1] += step
            else:
                runs.append([label, step])
        kept = [
            label for index, (label, length) in enumerate(runs)
            if length >= types.ROUTE_STRETCH_M or index in (0, len(runs) - 1)
        ]
        merged = [label for index, label in enumerate(kept) if index == 0 or label != kept[index - 1]]
        return [
            label if label == types.UNSEEN_FLOOR else nav.room_display_id(self.state, label)
            for label in merged
        ]

    def straight(self, target: str) -> Placement | None:
        """Where ``target`` stands from the source: the body, or the source reference itself."""
        body = list(self.state.live.position or [])
        origin = body if self.source == "here" else nav.reference_point(
            self.state, self.source, body, self.grid,
        )
        if not origin:
            return None
        point = nav.reference_point(self.state, target, origin, self.grid)
        return None if point is None else nav.placement_between(origin, point)

"""Shortest paths over one floor's observed walkable cells."""

from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from collections.abc import Callable, Iterable, Iterator
from typing import Any

#: Cell lengths along a segment within which its crossings of a row line and a column line
#: count as one pass through their shared corner.
CORNER_TOLERANCE_CELLS = 1e-3


def cells_with_clearance(
    grid: dict, cells: Iterable[int], blocked: Iterable[int], radius: float,
) -> set[int]:
    """Remove cells whose centres fall within ``radius`` of a blocked cell."""
    width, height = int(grid["gw"]), int(grid["gh"])
    voxel = float(grid["voxel_m"])
    found = {cell for cell in cells if 0 <= cell < width * height}
    reach = math.ceil(radius / voxel)
    offsets = [
        (d_row, d_col)
        for d_row in range(-reach, reach + 1)
        for d_col in range(-reach, reach + 1)
        if math.hypot(d_row, d_col) * voxel <= radius
    ]
    for cell in blocked:
        row, col = divmod(cell, width)
        for d_row, d_col in offsets:
            near_row, near_col = row + d_row, col + d_col
            if 0 <= near_row < height and 0 <= near_col < width:
                found.discard(near_row * width + near_col)
    return found


def pose_connector(
    grid: dict, surveyed: Iterable[int], start: list[float], forbidden: Iterable[int] = (),
) -> set[int]:
    """Shortest navmesh-cell chain from a body pose to surveyed floor.

    The returned cells support routing only. Callers must not add them to survey evidence.
    Habitat still validates the body's continuous movement over the corresponding route.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    blocked = grid.get("blocked")
    if not blocked or len(blocked) != height or any(len(row) != width for row in blocked):
        return set()
    probe = FloorPaths(grid, (), start)
    origin = probe.cell(start)
    excluded = set(forbidden)

    def navigable(cell: int) -> bool:
        if not 0 <= cell < width * height or cell in excluded:
            return False
        row, col = divmod(cell, width)
        return not blocked[row][col]

    goals = {cell for cell in surveyed if navigable(cell)}
    if not navigable(origin) or not goals:
        return set()
    if origin in goals:
        return {origin}

    distance = {origin: 0.0}
    parent: dict[int, int | None] = {origin: None}
    pending = [(0.0, origin)]
    reached = None
    while pending:
        cost, cell = heapq.heappop(pending)
        if cost != distance[cell]:
            continue
        if cell in goals:
            reached = cell
            break
        row, col = divmod(cell, width)
        for d_row, d_col in ((-1, 0), (0, -1), (0, 1), (1, 0)):
            near_row, near_col = row + d_row, col + d_col
            if not (0 <= near_row < height and 0 <= near_col < width):
                continue
            near = near_row * width + near_col
            if not navigable(near):
                continue
            if d_row and d_col and (
                not navigable(cell + d_row * width) or not navigable(cell + d_col)
            ):
                continue
            following = cost + (math.sqrt(2) if d_row and d_col else 1.0)
            if following < distance.get(near, math.inf):
                distance[near] = following
                parent[near] = cell
                heapq.heappush(pending, (following, near))
    if reached is None:
        return set()
    chain = {reached}
    while parent[reached] is not None:
        reached = parent[reached]  # type: ignore[assignment]
        chain.add(reached)
    return chain


def walked_cells(grid: dict, trail: Iterable[list[float] | None]) -> set[int]:
    """Cells the body's centre crossed between consecutive ``trail`` points on this floor.

    ``trail`` holds the body's recorded poses in order; ``None`` marks a pose on another floor
    and breaks the trail there. Each pair of consecutive poses joins by its straight leg.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    found: set[int] = set()
    previous = None
    for point in trail:
        if point is None or len(point) != 3 or not all(math.isfinite(v) for v in point):
            previous = None
            continue
        crossed = list(segment_cells(previous or point, point, grid))
        corners = [
            # A diagonal step passes through the corner the two side cells share.
            side for (row, col), (next_row, next_col) in zip(crossed, crossed[1:])
            if row != next_row and col != next_col
            for side in ((row, next_col), (next_row, col))
        ]
        found.update(
            row * width + col for row, col in crossed + corners
            if 0 <= row < height and 0 <= col < width
        )
        previous = point
    return found


def navmesh_obstacles(grid: dict, observed: Iterable[int]) -> set[int]:
    """Observed obstacle cells whose navmesh cell cannot hold the body.

    Captured geometry can cover a traversable navmesh cell. The grid only resolves that
    contradiction for cells already observed as obstacles; it does not reveal unseen floor.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    blocked = grid.get("blocked")
    cells = set(observed)
    if not blocked or len(blocked) != height or any(len(row) != width for row in blocked):
        return cells
    return {
        cell for cell in cells
        if 0 <= cell < width * height and blocked[cell // width][cell % width]
    }


def routing_cells(
    grid: dict,
    surveyed: Iterable[int],
    blocked: Iterable[int],
    start: list[float],
    clearance: float,
    unknown_walkable: bool = False,
    contacts: Iterable[int] = (),
    walked: Iterable[int] = (),
) -> set[int]:
    """Floor available to a route, plus the robot's connection into it.

    A surveyed cell is available where the grid's ``blocked`` raster, the navmesh baked for the
    body, admits the body's centre and no sensor evidence blocks it: the navmesh already holds
    the body's radius and climb, so surveyed floor takes no ``clearance``. A walk follows the
    navmesh itself between a route's points (`agent.sim.sim.Scene.walk_route`). A
    grid without that raster keeps ``clearance`` from ``blocked`` cells on surveyed floor too.

    ``unknown_walkable`` admits every in-grid unsurveyed cell not blocked by sensor evidence,
    ``clearance`` from it. The raster is not read there, so a route reveals no unseen geometry;
    Habitat stops physical movement when an unknown cell contains an obstacle. ``contacts``
    are cells a collision kept the body's centre out of; they and the cells sharing an edge
    with them leave the result, but for ``walked`` cells beside them. A body beside a contact escapes around it, as does a body on
    a blocked cell that `pose_connector` does not link to clear floor.

    ``walked`` holds the cells the body's centre crossed on this floor, `walked_cells`. The body
    reached each on the navmesh, so each is available whatever the raster, sensor evidence or
    a neighbouring contact reads, but for the contacts themselves. A route leaves the body's
    cell and returns along its walk.
    """
    known_blocked = set(blocked)
    width, cell_count = int(grid["gw"]), int(grid["gw"]) * int(grid["gh"])
    surveyed = set(surveyed)
    unseen = (set(range(cell_count)) - surveyed) - known_blocked if unknown_walkable else set()
    raster = grid.get("blocked")
    floor = surveyed - known_blocked
    if raster and len(raster) == int(grid["gh"]) and all(len(row) == width for row in raster):
        floor = {
            cell for cell in floor
            if 0 <= cell < cell_count and not raster[cell // width][cell % width]
        }
        walkable = floor | unseen
    else:
        walkable = floor | unseen
        floor = cells_with_clearance(grid, floor, known_blocked, clearance)
    contacts, walked = set(contacts), set(walked)
    walkable |= walked
    clear = cells_with_clearance(
        grid, floor | walked | cells_with_clearance(grid, unseen, known_blocked, clearance),
        contacts, float(grid["voxel_m"]),
    ) | (walked - contacts)
    probe = FloorPaths(grid, (), start)
    origin = probe.cell(start)
    if origin in clear:
        return clear
    if origin not in walkable:
        connector = pose_connector(grid, clear, start)
        if connector or origin < 0:
            clear.update(connector)
            return clear
    probe = FloorPaths(grid, walkable - contacts | {origin}, start)
    reachable = clear & probe.distance.keys()
    if reachable:
        _distance, escape = probe.route(reachable)
        escape_cells = [probe.cell(point) for point in escape]
        clear.update(escape_cells)
        for current, following in zip(escape_cells, escape_cells[1:]):
            row, col = divmod(current, probe.width)
            next_row, next_col = divmod(following, probe.width)
            d_row, d_col = next_row - row, next_col - col
            if d_row and d_col:
                clear.update({current + d_row * probe.width, current + d_col})
    clear.add(origin)
    return clear


def segment_is_allowed(
    start: list[float], end: list[float], grid: dict[str, Any], allowed: set[int]
) -> bool:
    """Whether every grid cell crossed by one movement advance is allowed."""
    width, height = int(grid["gw"]), int(grid["gh"])
    for row, col in segment_cells(start, end, grid):
        if not (0 <= row < height and 0 <= col < width):
            return False
        if row * width + col not in allowed:
            return False
    return True


def segment_cells(
    start: list[float], end: list[float], grid: dict[str, Any]
) -> Iterator[tuple[int, int]]:
    """Every ``(row, col)`` whose interior the segment from ``start`` to ``end`` enters.

    A grid traversal in the x-z plane. A segment passing within `CORNER_TOLERANCE_CELLS` of a
    shared cell corner steps diagonally and omits the two cells that only touch it there, so
    the cells of a sub-segment starting from a float32 body pose on the segment are a subset of
    the cells of the whole segment.
    """
    voxel = float(grid["voxel_m"])
    x0 = (start[0] - float(grid["min_x"])) / voxel
    z0 = (start[2] - float(grid["min_z"])) / voxel
    x1 = (end[0] - float(grid["min_x"])) / voxel
    z1 = (end[2] - float(grid["min_z"])) / voxel
    col, row = math.floor(x0), math.floor(z0)
    last_col, last_row = math.floor(x1), math.floor(z1)
    dx, dz = x1 - x0, z1 - z0
    step_col = 1 if dx > 0 else -1
    step_row = 1 if dz > 0 else -1
    next_x = ((col + (dx > 0)) - x0) / dx if dx else math.inf
    next_z = ((row + (dz > 0)) - z0) / dz if dz else math.inf
    delta_x = abs(1 / dx) if dx else math.inf
    delta_z = abs(1 / dz) if dz else math.inf
    corner = CORNER_TOLERANCE_CELLS / math.hypot(dx, dz) if dx or dz else 0.0
    yield row, col
    while (col, row) != (last_col, last_row) and min(next_x, next_z) <= 1.0:
        if abs(next_x - next_z) <= corner:
            col += step_col
            row += step_row
            next_x += delta_x
            next_z += delta_z
        elif next_x < next_z:
            col += step_col
            next_x += delta_x
        else:
            row += step_row
            next_z += delta_z
        yield row, col


#: Approach windows `FloorPaths.approach` keeps, keyed by the window's own evidence.
APPROACH_CACHE_SIZE = 4096

_APPROACHES: OrderedDict[tuple, frozenset[int]] = OrderedDict()


class FloorPaths:
    """A distance field rooted at a pose, without diagonal corner cutting.

    Distances are eight-neighbor grid-route lengths in metres. Unknown cells
    are absent. The affine locates cells but supplies no occupancy.
    """

    def __init__(
        self, grid: dict, cells: Iterable[int], start: list[float],
        max_distance: float | None = None,
    ) -> None:
        self.grid = grid
        self.width = int(grid["gw"])
        self.height = int(grid["gh"])
        self.voxel = float(grid["voxel_m"])
        if self.width <= 0 or self.height <= 0 or self.voxel <= 0:
            raise ValueError("floor grid dimensions and resolution must be positive")
        self.cells = {cell for cell in cells if 0 <= cell < self.width * self.height}
        self.start = list(start)
        self.distance: dict[int, float] = {}
        self.parent: dict[int, int | None] = {}
        origin = self.cell(start)
        if origin not in self.cells:
            return
        self.parent[origin] = None
        self.distance[origin] = math.dist(start[::2], self.point(origin)[::2])
        pending = [(self.distance[origin], origin)]
        while pending:
            distance, cell = heapq.heappop(pending)
            if distance != self.distance[cell]:
                continue
            if max_distance is not None and distance > max_distance:
                break
            row, col = divmod(cell, self.width)
            for dr, dc in ((-1, 0), (0, -1), (0, 1), (1, 0),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)):
                if not (0 <= row + dr < self.height and 0 <= col + dc < self.width):
                    continue
                near = cell + dr * self.width + dc
                if near not in self.cells:
                    continue
                if dr and dc and (
                    cell + dr * self.width not in self.cells or cell + dc not in self.cells
                ):
                    continue
                cost = distance + self.voxel * (math.sqrt(2) if dr and dc else 1)
                if max_distance is not None and cost > max_distance:
                    continue
                if cost < self.distance.get(near, math.inf):
                    self.distance[near] = cost
                    self.parent[near] = cell
                    heapq.heappush(pending, (cost, near))

    def cell(self, point: list[float]) -> int:
        """The containing cell, or -1 outside this floor's grid."""
        if len(point) != 3 or not all(math.isfinite(value) for value in point):
            return -1
        col = math.floor((point[0] - self.grid["min_x"]) / self.voxel)
        row = math.floor((point[2] - self.grid["min_z"]) / self.voxel)
        return row * self.width + col if 0 <= row < self.height and 0 <= col < self.width else -1

    def point(self, cell: int) -> list[float]:
        """The cell centre at the body's current floor height."""
        row, col = divmod(cell, self.width)
        return [self.grid["min_x"] + (col + 0.5) * self.voxel,
                self.start[1], self.grid["min_z"] + (row + 0.5) * self.voxel]

    def approach(self, point: list[float], blocked: set[int], radius: float = 0.6) -> set[int]:
        """Surveyed cells within the radius, with no known wall towards the object."""
        middle = self.cell(point)
        if middle < 0:
            return set()
        row, col = divmod(middle, self.width)
        reach = math.ceil(radius / self.voxel)
        rows = range(max(0, row - reach), min(self.height, row + reach + 1))
        cols = range(max(0, col - reach), min(self.width, col + reach + 1))
        window = [r * self.width + c for r in rows for c in cols]
        key = (
            self.width, self.height, self.voxel, self.grid["min_x"], self.grid["min_z"],
            tuple(point[::2]), radius,
            tuple(cell in blocked for cell in window), tuple(cell in self.cells for cell in window),
        )
        held = _APPROACHES.get(key)
        if held is not None:
            _APPROACHES.move_to_end(key)
            return set(held)
        # walls[i][j] counts blocked cells in the window above and left of (i, j).
        walls = [[0] * (len(cols) + 1) for _ in range(len(rows) + 1)]
        for i, r in enumerate(rows, 1):
            for j, c in enumerate(cols, 1):
                walls[i][j] = (
                    walls[i - 1][j] + walls[i][j - 1] - walls[i - 1][j - 1]
                    + (r * self.width + c in blocked)
                )
        min_x, min_z = self.grid["min_x"], self.grid["min_z"]
        found = set()
        for r in rows:
            for c in cols:
                cell = r * self.width + c
                if cell not in self.cells:
                    continue
                start = self.point(cell)
                distance = math.dist(start[::2], point[::2])
                if distance > radius:
                    continue
                # Samples fall in cells between the two endpoint cells on each axis.
                low_row, high_row = min(r, row) - rows[0], max(r, row) - rows[0] + 1
                low_col, high_col = min(c, col) - cols[0], max(c, col) - cols[0] + 1
                if not (
                    walls[high_row][high_col] - walls[low_row][high_col]
                    - walls[high_row][low_col] + walls[low_row][low_col]
                ):
                    found.add(cell)
                    continue
                samples = max(1, math.ceil(distance / (self.voxel / 2)))
                clear = True
                for i in range(samples + 1):
                    x = start[0] + (point[0] - start[0]) * i / samples
                    z = start[2] + (point[2] - start[2]) * i / samples
                    sample_col = math.floor((x - min_x) / self.voxel)
                    sample_row = math.floor((z - min_z) / self.voxel)
                    if (
                        0 <= sample_row < self.height and 0 <= sample_col < self.width
                        and sample_row * self.width + sample_col in blocked
                    ):
                        clear = False
                        break
                if clear:
                    found.add(cell)
        _APPROACHES[key] = frozenset(found)
        while len(_APPROACHES) > APPROACH_CACHE_SIZE:
            _APPROACHES.popitem(last=False)
        return found

    def object_centre(
        self, point: list[float], allowed: Iterable[int] | None = None,
    ) -> set[int]:
        """The object centre cell when it belongs to reachable allowed floor."""
        middle = self.cell(point)
        eligible = self.cells if allowed is None else self.cells & set(allowed)
        return {middle} if middle in eligible and middle in self.distance else set()

    def object_goals(
        self, point: list[float], clearance: float = 0.1, radius: float = 0.6,
        allowed: Iterable[int] | None = None,
    ) -> set[int]:
        """The approachable centre, or allowed goals nearest the object clearance."""
        centre = self.object_centre(point, allowed)
        if centre:
            return centre
        middle = self.cell(point)
        if middle < 0:
            return set()
        row, col = divmod(middle, self.width)
        reach = math.ceil(radius / self.voxel)
        eligible = self.cells if allowed is None else self.cells & set(allowed)
        candidates = []
        for near_row in range(max(0, row - reach), min(self.height, row + reach + 1)):
            for near_col in range(max(0, col - reach), min(self.width, col + reach + 1)):
                cell = near_row * self.width + near_col
                if cell not in eligible:
                    continue
                distance = math.dist(self.point(cell)[::2], point[::2])
                if distance <= radius:
                    candidates.append((cell, distance))
        if not candidates:
            return set()
        nearest = min(abs(distance - clearance) for _cell, distance in candidates)
        return {
            cell for cell, distance in candidates
            if abs(distance - clearance) <= nearest + self.voxel / 2
        }

    def route(self, goals: Iterable[int]) -> tuple[float | None, list[list[float]]]:
        """The shortest route to any goal, or an absent distance and empty route."""
        goals = set(goals)
        origin = self.cell(self.start)
        if origin in goals and origin in self.distance:
            return 0.0, [list(self.start)]
        reached = goals & self.distance.keys()
        if not reached:
            return None, []
        end = min(reached, key=lambda cell: (self.distance[cell], cell))
        chain = [end]
        while self.parent[chain[-1]] is not None:
            chain.append(self.parent[chain[-1]])
        points = [list(self.start), *(self.point(cell) for cell in reversed(chain))]
        return self.distance[end], points

    def smooth(self, points: list[list[float]]) -> tuple[float, list[list[float]]]:
        """String-pull ``points`` over this field's cells, and return the route's new length.

        A straight leg replaces a run of points where every cell it crosses is in `cells`. The
        legs are resampled at one point per cell length, so per-point checks see each stretch.
        """
        if len(points) >= 3:
            corners = [points[0]]
            anchor, candidate = 0, 2
            while candidate < len(points):
                if segment_is_allowed(points[anchor], points[candidate], self.grid, self.cells):
                    candidate += 1
                    continue
                corners.append(points[candidate - 1])
                anchor, candidate = candidate - 1, candidate + 1
            corners.append(points[-1])
            points = [list(corners[0])]
            for end in corners[1:]:
                points.extend(self.leg(points[-1], end))
        return route_length(points), points

    def leg(self, start: list[float], end: list[float]) -> list[list[float]]:
        """The straight leg from ``start`` to ``end`` at one point per cell length, past ``start``."""
        count = max(1, math.ceil(math.dist(start[::2], end[::2]) / self.voxel))
        return [
            [start[axis] + (end[axis] - start[axis]) * index / count for axis in range(3)]
            for index in range(1, count + 1)
        ]


def shortcut_route(
    points: list[list[float]], grid: dict, allowed: set[int], span_m: float,
) -> list[list[float]]:
    """Remove grid-scale bends while each replacement, at most ``span_m``, stays on ``allowed``."""
    if len(points) < 3:
        return points
    kept = [points[0]]
    anchor, candidate = 0, 2
    while candidate < len(points):
        span = math.dist(
            (points[anchor][0], points[anchor][2]),
            (points[candidate][0], points[candidate][2]),
        )
        if span <= span_m and segment_is_allowed(
            points[anchor], points[candidate], grid, allowed
        ):
            candidate += 1
            continue
        kept.append(points[candidate - 1])
        anchor = candidate - 1
        candidate = anchor + 2
    if kept[-1] != points[-1]:
        kept.append(points[-1])
    return kept


def navmesh_legs(
    points: list[list[float]], grid: dict, mask: set[int],
    solve: Callable[[list[float], list[float]], list[list[float]]],
) -> list[list[float]]:
    """``points`` with each leg replaced by the navmesh's path where it stays on ``mask``.

    ``solve`` gives the navmesh's path between two points, both ends included, or ``[]`` where
    it has none. A leg whose path leaves ``mask`` stays straight.
    """
    followed = [list(points[0])] if points else []
    for end in points[1:]:
        legs = solve(followed[-1], end)
        if len(legs) >= 2 and all(
            segment_is_allowed(start, stop, grid, mask) for start, stop in zip(legs, legs[1:])
        ):
            followed.extend(legs[1:])
        else:
            followed.append(list(end))
    return followed


def route_length(points: list[list[float]]) -> float:
    """Metres along ``points`` in the floor plane."""
    return sum(math.dist(start[::2], end[::2]) for start, end in zip(points, points[1:]))

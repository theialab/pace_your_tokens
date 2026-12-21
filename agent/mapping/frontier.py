"""Find the ways out of a room a live survey has not been through yet.

A **frontier** is a cluster of surveyed navigable floor cells touching unsurveyed cells. It
represents a possible route from the room. The graph names it ``A0:F2``, `walk` goes through
it, and a map draws it.

Opening detection uses integer arithmetic over the floor, wall, and obstructing-wall cell sets.
Separate clusters in one area form one frontier when their outward cells face the same connected
fog component around observed floor, walls, and obstructors.
It reads archived episode state without a simulator.

`agent.sim.session` keeps an opening's id as the survey grows around it: a cluster
overlapping a recorded frontier within a body radius, `near_cells`, is that frontier. Clusters
below `MIN_FRONTIER_CELLS`, or narrower than the body, are dropped -- a 4 cm raster leaves single
stray cells at the ragged edge of every capture, and a doorway is 0.7 m of floor or more.
"""

from __future__ import annotations

from collections import OrderedDict, deque
import math

import numpy as np

#: Minimum frontier size. At the 4 cm raster, 16 cells cover 0.026 m2.
MIN_FRONTIER_CELLS = 16

#: Use eight neighbours for frontier detection and clustering.
_AROUND = ((-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1))
_CARDINAL = ((-1, 0), (0, -1), (0, 1), (1, 0))


def _row_col(cell: int, width: int) -> tuple[int, int]:
    return divmod(cell, width)


def frontier_cells(
    grid: dict[str, float | int],
    floor_cells: set[int],
    surveyed: set[int],
    nav_wall_cells: set[int],
) -> set[int]:
    """The surveyed floor cells with an unsurveyed cell beside them.

    ``surveyed`` is every cell any capture has evidence for, floor and wall alike: a floor cell
    whose neighbours are all accounted for leads nowhere new, whether what is beside it is more
    floor or a wall.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    out: set[int] = set()
    for cell in floor_cells:
        if cell in nav_wall_cells:
            continue
        row, col = _row_col(cell, width)
        for d_row, d_col in _AROUND:
            near_row, near_col = row + d_row, col + d_col
            if not (0 <= near_row < height and 0 <= near_col < width):
                continue
            if near_row * width + near_col not in surveyed:
                out.add(cell)
                break
    return out


def unhidden_frontier_cells(
    grid: dict[str, float | int],
    edge: set[int],
    surveyed: set[int],
    hidden: set[int],
    radius_m: float,
) -> set[int]:
    """The cells of ``edge`` whose unsurveyed neighbours lead past a pocket.

    ``hidden`` is the sensor's shadow less its sightlines: unsurveyed space within the view
    radius that a body-height depth return hid from every capture ray reaching toward it. A
    cell keeps its frontier where one unsurveyed neighbour is not hidden. Where all are hidden,
    unsurveyed space floods 4-connected from them within ``radius_m`` of the cell, stopping at
    surveyed cells. A flood that closes inside that disk is a pocket one look from the cell
    covers, such as the floor behind an open door leaf, and the cell leaves the frontier. A
    flood reaching the disk's rim or the grid's border continues past the sensor's reach, as
    unseen space past a doorway seen only beside its jamb does, and the cell stays.

    Args:
        edge: Frontier cells from `frontier_cells`.
        surveyed: The cell set `frontier_cells` tested neighbours against.
        hidden: ``shadow_cells - sight_cells`` of `agent.state.SurveyEvidence`.
        radius_m: The sensor's horizontal reach.
    """
    if not hidden:
        return set(edge)
    from scipy import ndimage  # noqa: PLC0415

    width, height = int(grid["gw"]), int(grid["gh"])
    unknown = np.ones(width * height, dtype=bool)
    if surveyed:
        unknown[np.fromiter(surveyed, dtype=np.int64)] = False
    unknown = unknown.reshape(height, width)
    reach = int(radius_m / float(grid["voxel_m"]))
    offsets = np.arange(-reach, reach + 1)
    distance = np.hypot(offsets[:, None], offsets[None, :])
    disk = distance <= reach
    rim = disk & (distance > reach - 1)

    def opens_past(row: int, col: int, seeds: list[tuple[int, int]]) -> bool:
        top, left = row - reach, col - reach
        rows = slice(max(top, 0), min(row + reach + 1, height))
        cols = slice(max(left, 0), min(col + reach + 1, width))
        crop = (slice(rows.start - top, rows.stop - top), slice(cols.start - left, cols.stop - left))
        labels, _count = ndimage.label(unknown[rows, cols] & disk[crop])
        reached = {int(labels[r - rows.start, c - cols.start]) for r, c in seeds} - {0}
        ends = rim[crop].copy()
        if rows.start == 0:
            ends[0, :] = True
        if rows.stop == height:
            ends[-1, :] = True
        if cols.start == 0:
            ends[:, 0] = True
        if cols.stop == width:
            ends[:, -1] = True
        return bool(reached & set(np.unique(labels[ends]).tolist()))

    kept: set[int] = set()
    for cell in edge:
        row, col = _row_col(cell, width)
        seeds = []
        for d_row, d_col in _AROUND:
            near_row, near_col = row + d_row, col + d_col
            if not (0 <= near_row < height and 0 <= near_col < width):
                continue
            near = near_row * width + near_col
            if near in surveyed:
                continue
            if near not in hidden:
                kept.add(cell)
                break
            seeds.append((near_row, near_col))
        else:
            if seeds and opens_past(row, col, seeds):
                kept.add(cell)
    return kept


def blind_pockets(
    grid: dict[str, float | int],
    surveyed: set[int],
    poses: list[list[float]],
    radius_m: float,
) -> set[int]:
    """Unsurveyed cells a camera's blind floor around its poses left, enclosed by the survey.

    Unsurveyed cells form 4-connected components bounded by ``surveyed``. A component that
    stays off the grid's border and lies wholly within ``radius_m`` of one of ``poses``, the
    floor positions captures stood at, is the floor below the view at those poses, such as the
    patch a level camera never shows around the body. It leads nowhere the survey has not
    already closed off.
    """
    if radius_m <= 0 or not poses:
        return set()
    from scipy import ndimage  # noqa: PLC0415

    width, height = int(grid["gw"]), int(grid["gh"])
    voxel = float(grid["voxel_m"])
    unknown = np.ones(width * height, dtype=bool)
    if surveyed:
        unknown[np.fromiter(surveyed, dtype=np.int64)] = False
    unknown = unknown.reshape(height, width)
    away = np.ones((height, width), dtype=bool)
    for x, _y, z in poses:
        row = int((z - float(grid["min_z"])) // voxel)
        col = int((x - float(grid["min_x"])) // voxel)
        if 0 <= row < height and 0 <= col < width:
            away[row, col] = False
    if away.all():
        return set()
    near = ndimage.distance_transform_edt(away) * voxel <= radius_m
    labels, _count = ndimage.label(unknown)
    open_labels = set(np.unique(np.concatenate([
        labels[0], labels[-1], labels[:, 0], labels[:, -1], labels[unknown & ~near],
    ])).tolist())
    pockets = unknown & ~np.isin(labels, list(open_labels))
    return set(np.flatnonzero(pockets).tolist())


def clusters(grid: dict[str, float | int], cells: set[int]) -> list[list[int]]:
    """``cells`` grouped into 8-connected components, largest first."""
    width = int(grid["gw"])
    left = set(cells)
    found: list[list[int]] = []
    while left:
        seed = left.pop()
        group = [seed]
        pending = [seed]
        while pending:
            cell = pending.pop()
            row, col = _row_col(cell, width)
            for d_row, d_col in _AROUND:
                near = (row + d_row) * width + (col + d_col)
                # Row bounds exclude wrap-around neighbours.
                if 0 <= col + d_col < width and near in left:
                    left.discard(near)
                    group.append(near)
                    pending.append(near)
        found.append(sorted(group))
    found.sort(key=len, reverse=True)
    return found


_OCTANTS = (
    (1, 0, 0, 1), (0, 1, 1, 0), (0, -1, 1, 0), (-1, 0, 0, 1),
    (-1, 0, 0, -1), (0, -1, -1, 0), (0, 1, -1, 0), (1, 0, 0, -1),
)


def _map_visibility(
    width: int,
    height: int,
    origin_row: int,
    origin_col: int,
    radius: int,
    blocked: frozenset[int],
    octants: tuple[tuple[int, int, int, int], ...] = _OCTANTS,
) -> set[int]:
    """Visible cells from one point on a 2D occupancy map, with ``blocked`` cell indices.

    Octants cast independently, so ``octants`` limits the result to their wedges.
    """
    visible = {origin_row * width + origin_col}
    radius_squared = radius * radius

    def cast(
        depth: int,
        start_slope: float,
        end_slope: float,
        xx: int,
        xy: int,
        yx: int,
        yy: int,
    ) -> None:
        if start_slope < end_slope:
            return
        next_start = start_slope
        for distance in range(depth, radius + 1):
            delta_col = -distance - 1
            delta_row = -distance
            shadowed = False
            while delta_col <= 0:
                delta_col += 1
                col = origin_col + delta_col * xx + delta_row * xy
                row = origin_row + delta_col * yx + delta_row * yy
                left_slope = (delta_col - 0.5) / (delta_row + 0.5)
                right_slope = (delta_col + 0.5) / (delta_row - 0.5)
                if start_slope < right_slope:
                    continue
                if end_slope > left_slope:
                    break
                inside = 0 <= row < height and 0 <= col < width
                if inside and delta_col * delta_col + delta_row * delta_row <= radius_squared:
                    visible.add(row * width + col)
                opaque = not inside or row * width + col in blocked
                if shadowed:
                    if opaque:
                        next_start = right_slope
                        continue
                    shadowed = False
                    start_slope = next_start
                elif opaque and distance < radius:
                    shadowed = True
                    cast(
                        distance + 1, start_slope, left_slope,
                        xx, xy, yx, yy,
                    )
                    next_start = right_slope
            if shadowed:
                break

    for octant in octants:
        cast(1, 1.0, 0.0, *octant)
    return visible


def _cone_octants(
    headings: tuple[float, ...], half_fov: float,
) -> tuple[tuple[int, int, int, int], ...]:
    """The octants whose 45-degree wedge meets a camera cone."""
    found = []
    for xx, xy, yx, yy in _OCTANTS:
        # The wedge's middle offset is delta_col -0.5 and delta_row -1 in octant coordinates.
        middle = math.atan2(-0.5 * xx - xy, -0.5 * yx - yy)
        if any(
            abs((middle - heading + math.pi) % (2 * math.pi) - math.pi)
            <= half_fov + math.pi / 8 + 1e-9
            for heading in headings
        ):
            found.append((xx, xy, yx, yy))
    return tuple(found)


def _inside_headings(
    row: int, col: int, origin_row: int, origin_col: int,
    headings: tuple[float, ...], half_fov: float,
) -> bool:
    """Whether one map cell falls inside any requested camera cone."""
    bearing = math.atan2(col - origin_col, row - origin_row)
    return any(
        abs((bearing - heading + math.pi) % (2 * math.pi) - math.pi) <= half_fov
        for heading in headings
    )


#: Evidence states whose casts `visible_map_cells` keeps.
SIGHT_CACHE_STATES = 4

_SIGHTS: OrderedDict[tuple, dict[tuple, frozenset[int]]] = OrderedDict()


def visible_map_cells(
    grid: dict[str, float | int],
    wall_cells: set[int],
    nav_wall_cells: set[int],
    position: tuple[float, float, float],
    headings: tuple[float, ...],
    radius_m: float,
    horizontal_fov_degrees: float,
) -> set[int]:
    """Cells visible through the walls on a 2D occupancy map."""
    return visible_map_views(
        grid, wall_cells, nav_wall_cells, [(position, headings)],
        radius_m, horizontal_fov_degrees,
    )[0]


def visible_map_views(
    grid: dict[str, float | int],
    wall_cells: set[int],
    nav_wall_cells: set[int],
    poses: list[tuple[tuple[float, ...] | list[float], tuple[float, ...]]],
    radius_m: float,
    horizontal_fov_degrees: float,
) -> list[set[int]]:
    """`visible_map_cells` for each ``(position, headings)`` pose against one set of walls.

    Casts are kept per grid and blocked-cell set for the `SIGHT_CACHE_STATES` most recent
    evidence states, so a pose repeated against unchanged walls is cast once.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    voxel = float(grid["voxel_m"])
    blocked = frozenset(wall_cells | nav_wall_cells)
    state = (width, height, voxel, float(grid["min_x"]), float(grid["min_z"]), blocked)
    cast = _SIGHTS.get(state)
    if cast is None:
        cast = _SIGHTS[state] = {}
        while len(_SIGHTS) > SIGHT_CACHE_STATES:
            _SIGHTS.popitem(last=False)
    else:
        _SIGHTS.move_to_end(state)
    half_fov = math.radians(horizontal_fov_degrees) / 2
    views = []
    for position, headings in poses:
        origin_col = int((position[0] - float(grid["min_x"])) // voxel)
        origin_row = int((position[2] - float(grid["min_z"])) // voxel)
        if not (0 <= origin_row < height and 0 <= origin_col < width):
            views.append(set())
            continue
        pose = (origin_row, origin_col, tuple(headings), radius_m, horizontal_fov_degrees)
        found = cast.get(pose)
        if found is None:
            visible = _map_visibility(
                width, height, origin_row, origin_col, math.ceil(radius_m / voxel), blocked,
                _cone_octants(tuple(headings), half_fov),
            )
            found = cast[pose] = frozenset(_in_cones(
                visible, width, origin_row, origin_col, headings, radius_m / voxel, half_fov,
            ))
        views.append(set(found))
    return views


def _in_cones(
    cells: set[int], width: int, origin_row: int, origin_col: int,
    headings: tuple[float, ...], radius: float, half_fov: float,
) -> list[int]:
    """``cells`` within ``radius`` cells of the origin and inside any camera cone."""
    if half_fov >= math.pi / 2:
        return [
            cell for cell in cells
            for row, col in [divmod(cell, width)]
            if math.hypot(row - origin_row, col - origin_col) <= radius
            if _inside_headings(row, col, origin_row, origin_col, headings, half_fov)
        ]
    # A cone narrower than a half-plane holds an offset whose dot product with the heading's
    # unit vector is positive and at least its length times cos(half_fov).
    axes = [(math.cos(heading), math.sin(heading)) for heading in headings]
    cos_squared = math.cos(half_fov) ** 2
    reach = radius * radius
    found = []
    for cell in cells:
        row, col = divmod(cell, width)
        d_row, d_col = row - origin_row, col - origin_col
        length = d_row * d_row + d_col * d_col
        if length > reach:
            continue
        if not length:
            if _inside_headings(row, col, origin_row, origin_col, headings, half_fov):
                found.append(cell)
            continue
        bound = length * cos_squared
        for axis_row, axis_col in axes:
            dot = d_row * axis_row + d_col * axis_col
            if dot > 0 and dot * dot >= bound:
                found.append(cell)
                break
    return found


def visible_fog_cells(
    grid: dict[str, float | int],
    surveyed_cells: set[int],
    wall_cells: set[int],
    nav_wall_cells: set[int],
    position: tuple[float, float, float],
    headings: tuple[float, ...],
    radius_m: float,
    horizontal_fov_degrees: float,
) -> set[int]:
    """Unsurveyed cells a prospective camera sweep may reveal."""
    known = surveyed_cells | wall_cells | nav_wall_cells
    return visible_map_cells(
        grid, wall_cells, nav_wall_cells, position, headings,
        radius_m, horizontal_fov_degrees,
    ) - known


def middle_cell(cells: list[int], width: int) -> int:
    """The cell of ``cells`` nearest their mean row and column, the first of them on a tie."""
    row = sum(cell // width for cell in cells) / len(cells)
    col = sum(cell % width for cell in cells) / len(cells)
    return min(cells, key=lambda cell: (cell // width - row) ** 2 + (cell % width - col) ** 2)


def span_m(cells: set[int] | list[int], width: int, voxel: float) -> float:
    """The diagonal of the cells' bounding box, in metres: an opening's or seam's width."""
    rows = [cell // width for cell in cells]
    cols = [cell % width for cell in cells]
    return math.hypot(max(rows) - min(rows) + 1, max(cols) - min(cols) + 1) * voxel


def near_cells(grid: dict[str, float | int], cells: set[int] | list[int], steps: int) -> set[int]:
    """The grid cells at most ``steps`` rows and columns from one of ``cells``."""
    width, height = int(grid["gw"]), int(grid["gh"])
    out: set[int] = set()
    for cell in cells:
        row, col = _row_col(cell, width)
        for near_row in range(max(0, row - steps), min(height, row + steps + 1)):
            start = near_row * width
            out.update(range(start + max(0, col - steps), start + min(width, col + steps + 1)))
    return out


def seam_cells(width: int, near: list[int], far: list[int]) -> tuple[list[int], list[int]]:
    """``near``'s cells sharing an edge with one of ``far``'s, and the ``far`` cells they touch,
    on a grid ``width`` cells wide."""
    beyond = set(far)
    seam, across = [], []
    for cell in near:
        col = cell % width
        touching = [
            neighbour for neighbour in (
                cell - width, cell + width,
                *((cell - 1,) if col > 0 else ()), *((cell + 1,) if col < width - 1 else ()),
            )
            if neighbour in beyond
        ]
        if touching:
            seam.append(cell)
            across.extend(touching)
    return seam, across


def world_of(grid: dict[str, float | int], cell: int) -> list[float]:
    """The world position of one cell's centre, ``[x, y, z]``."""
    width = int(grid["gw"])
    row, col = _row_col(cell, width)
    voxel = float(grid["voxel_m"])
    return [
        float(grid["min_x"]) + (col + 0.5) * voxel,
        float(grid.get("floor_y", 0.0)),
        float(grid["min_z"]) + (row + 0.5) * voxel,
    ]


def merge_boundary_groups(
    grid: dict[str, float | int],
    groups: list[list[int]],
    surveyed: set[int],
    partitions: list[str] | None = None,
) -> list[list[int]]:
    """Merge frontier clusters facing the same connected component of fog.

    The flood crosses only unsurveyed cells. Observed floor, walls, and obstructors divide fog,
    while the optional partitions keep frontiers from different segmented areas distinct.
    """
    if len(groups) < 2:
        return groups
    width, height = int(grid["gw"]), int(grid["gh"])
    parents = list(range(len(groups)))
    if partitions is not None and len(partitions) != len(groups):
        raise ValueError("one partition is required for each frontier group")
    keys = partitions if partitions is not None else [""] * len(groups)

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    def join(left: int, right: int) -> None:
        left, right = root(left), root(right)
        if left != right:
            parents[max(left, right)] = min(left, right)

    partitioned: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        partitioned.setdefault(key, []).append(index)
    for members in partitioned.values():
        if len(members) < 2:
            continue
        claims: dict[int, int] = {}
        pending: deque[int] = deque()
        for index in members:
            for cell in groups[index]:
                row, col = _row_col(cell, width)
                for d_row, d_col in _AROUND:
                    near_row, near_col = row + d_row, col + d_col
                    if not (0 <= near_row < height and 0 <= near_col < width):
                        continue
                    near = near_row * width + near_col
                    if near in surveyed:
                        continue
                    previous = claims.get(near)
                    if previous is not None:
                        join(index, previous)
                        continue
                    claims[near] = index
                    pending.append(near)
        while pending and len({root(index) for index in members}) > 1:
            cell = pending.popleft()
            owner = claims[cell]
            row, col = _row_col(cell, width)
            for d_row, d_col in _CARDINAL:
                near_row, near_col = row + d_row, col + d_col
                if not (0 <= near_row < height and 0 <= near_col < width):
                    continue
                near = near_row * width + near_col
                if near in surveyed:
                    continue
                previous = claims.get(near)
                if previous is not None:
                    join(owner, previous)
                    continue
                claims[near] = owner
                pending.append(near)

    merged: dict[int, set[int]] = {}
    for index, group in enumerate(groups):
        merged.setdefault(root(index), set()).update(group)
    return [sorted(group) for _root, group in sorted(merged.items())]

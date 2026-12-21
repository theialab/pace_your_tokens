"""Project IPA Voronoi regions into persistent live areas."""

from __future__ import annotations

import ctypes
from collections import deque
from functools import lru_cache
from typing import Any

import a11

from agent import state
from agent.state import LiveArea


@lru_cache(maxsize=1)
def _library(path: str) -> Any:
    """Load the optional native segmenter when live evidence requires it."""
    try:
        library = ctypes.CDLL(path)
        library.ipa_voronoi_frontier
    except (OSError, AttributeError) as error:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message="IPA Voronoi is unavailable; run python scripts/build_ipa_voronoi.py",
        ).to_exception() from error
    library.ipa_voronoi_frontier.argtypes = [
        ctypes.POINTER(ctypes.c_ubyte), ctypes.POINTER(ctypes.c_ubyte),
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.POINTER(ctypes.c_int),
        ctypes.POINTER(ctypes.c_char), ctypes.c_int,
    ]
    library.ipa_voronoi_frontier.restype = ctypes.c_int
    return library


AREA_PREFIX = "area_"


def segment(
    grid: dict[str, Any], floor_index: int, floor_cells: set[int],
    wall_cells: set[int], known: list[LiveArea] | None = None,
    passable: set[int] = frozenset(),
) -> list[LiveArea]:
    """Segment observed support using IPA Voronoi's upstream default parameters.

    Unknown cells and observed walls are occupied in the binary input. ``passable``
    cells are free in that input without joining any area: open space without a
    floor return, such as the edge of a step the body walked across. Native
    cuts require observed wall support. Labels cover measured support only;
    upstream unassigned cells remain outside areas. Previous geometry matches
    region ids by overlap without seeding or
    constraining the new segmentation. ``core`` stores one measured anchor cell.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    open_cells = {c for c in floor_cells - wall_cells if 0 <= c < width * height}
    if not open_cells:
        return []
    free_cells = open_cells | {
        c for c in passable - wall_cells if 0 <= c < width * height
    }
    rows, cols = zip(*(divmod(cell, width) for cell in free_cells))
    row0, col0 = min(rows) - 4, min(cols) - 4
    native_width, native_height = max(cols) - col0 + 5, max(rows) - row0 + 5
    size = native_width * native_height
    source = (ctypes.c_ubyte * size)()
    walls = (ctypes.c_ubyte * size)()
    target = (ctypes.c_int * size)()
    error = ctypes.create_string_buffer(1024)
    native_cells = {}
    for cell in sorted(free_cells):
        row, col = divmod(cell, width)
        native = (row - row0) * native_width + col - col0
        source[native] = 255
        if cell in open_cells:
            native_cells[cell] = native
    for cell in wall_cells:
        if not 0 <= cell < width * height:
            continue
        row, col = divmod(cell, width)
        row, col = row - row0, col - col0
        if 0 <= row < native_height and 0 <= col < native_width:
            walls[row * native_width + col] = 255
    library = _library(str(state.DATA_ROOT / "native/libipa_voronoi.so"))
    result = library.ipa_voronoi_frontier(source, walls, native_width, native_height,
                                 float(grid["voxel_m"]), target, error, len(error))
    if result:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL,
            message="IPA Voronoi failed: " + error.value.decode(errors="replace"),
        ).to_exception()
    groups: dict[int, list[int]] = {}
    for cell, native in native_cells.items():
        label = target[native]
        if 0 < label < 65280:
            groups.setdefault(label, []).append(cell)
    held = sorted(groups.values(), key=lambda cells: cells[0])
    cores = [[cells[len(cells) // 2]] for cells in held]
    found = _identify(grid, floor_index, cores, held, list(known or []), open_cells, AREA_PREFIX)
    return sorted((area for area in found if area is not None), key=lambda area: area.id)


def _identify(
    grid: dict[str, Any],
    floor_index: int,
    cores: list[list[int]],
    held: list[list[int]],
    known: list[LiveArea],
    open_cells: set[int],
    prefix: str,
) -> list[LiveArea | None]:
    """One record per core, each known id kept by the new region holding most of its cells.

    A known area passes its id to the region its cells overlap most, ties going to the
    region holding more of its core. A region several known areas pass to keeps the id of
    the one it overlaps most, ties going to the lower id, and the others end there. A region
    no known area passes to takes a new id. ``None`` stands at the index of a core that
    holds no measured floor.
    """
    taken = {area.id for area in known}
    regions = [set(cells) for cells in held]
    offers: dict[int, list[tuple[int, int, str, LiveArea]]] = {}
    for area in known:
        old_cells, old_core = set(area.cells or area.core), set(area.core)
        best = max(
            (
                (len(cells & old_cells), len(set(cores[index]) & old_core), -index)
                for index, cells in enumerate(regions)
            ),
            default=(0, 0, 0),
        )
        if best[0]:
            offers.setdefault(-best[2], []).append((-best[0], -best[1], area.id, area))
    matched = {index: min(offered)[3] for index, offered in offers.items()}

    found: list[LiveArea | None] = []
    for index, core in enumerate(cores):
        cells = sorted(held[index])
        if not cells:
            found.append(None)
            continue
        previous = matched.get(index)
        identifier = previous.id if previous is not None else ""
        if not identifier:
            middle = core[len(core) // 2]
            identifier = f"{prefix}{middle}"
            while identifier in taken:
                middle += 1
                identifier = f"{prefix}{middle}"
        taken.add(identifier)
        found.append(
            LiveArea(
                id=identifier,
                cells=cells,
                core=sorted(set(core) & open_cells) or cells,
                position=_centroid(grid, cells or core),
                floor_index=floor_index,
            )
        )
    return found


def _centroid(grid: dict[str, Any], cells: list[int]) -> list[float]:
    """The world position of ``cells``' centre of mass, ``[x, y, z]``."""
    if not cells:
        return []
    width = int(grid["gw"])
    rows = sum(cell // width for cell in cells) / len(cells)
    cols = sum(cell % width for cell in cells) / len(cells)
    voxel = float(grid["voxel_m"])
    return [
        float(grid["min_x"]) + (cols + 0.5) * voxel,
        float(grid.get("floor_y", 0.0)),
        float(grid["min_z"]) + (rows + 0.5) * voxel,
    ]


#: How far from an area's own floor a thing can stand and still be in that room, in cells. An
#: object's centre often lands on a wall cell, above the floor, or on furniture the navmesh
#: excludes, so an exact lookup misses it by a little. At 0.04 m a cell, 25 reaches 1 m.
NEAR_REACH_CELLS = 25


def holding(
    grid: dict[str, Any], cell_area: dict[int, str], cell: int, reach: int = NEAR_REACH_CELLS
) -> str:
    """The area whose floor is nearest ``cell``, searched out to ``reach`` cells.

    A thing standing further than that from every surveyed floor cell is in no room this
    episode holds: it was rendered across a threshold into ground the survey has not reached.
    It stays an observation until the floor under it is surveyed, rather than being filed in
    whichever room happens to be closest.
    """
    if cell < 0:
        return ""
    here = cell_area.get(cell)
    if here:
        return here
    width = int(grid["gw"])
    row, col = divmod(cell, width)
    best, best_distance = "", reach * reach + 1
    for d_row in range(-reach, reach + 1):
        for d_col in range(-reach, reach + 1):
            distance = d_row * d_row + d_col * d_col
            if distance >= best_distance:
                continue
            near_col = col + d_col
            if not 0 <= near_col < width:
                continue
            found_id = cell_area.get((row + d_row) * width + near_col)
            if found_id:
                best, best_distance = found_id, distance
    return best


def containment_index(
    grid: dict[str, Any], cell_area: dict[int, str], wall_cells: set[int]
) -> dict[int, str]:
    """Area ownership extended from surveyed floor to its observed wall boundary.

    The flood travels only through observed wall cells. It cannot cross a wall or bridge an
    unknown gap, so semantic evidence disconnected from surveyed floor remains unplaced.
    Where two areas meet one wall component, the nearest area reaches each cell first.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    valid_walls = {
        cell for cell in wall_cells
        if 0 <= cell < width * height and cell not in cell_area
    }
    seeds: set[tuple[int, str]] = set()
    for cell in valid_walls:
        row, col = divmod(cell, width)
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            near_row, near_col = row + d_row, col + d_col
            if not (0 <= near_row < height and 0 <= near_col < width):
                continue
            owner = cell_area.get(near_row * width + near_col)
            if owner:
                seeds.add((cell, owner))

    claimed: dict[int, str] = {}
    pending = deque(sorted(seeds, key=lambda item: (item[1], item[0])))
    while pending:
        cell, owner = pending.popleft()
        if cell in claimed:
            continue
        claimed[cell] = owner
        row, col = divmod(cell, width)
        for d_row, d_col in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            near_row, near_col = row + d_row, col + d_col
            if not (0 <= near_row < height and 0 <= near_col < width):
                continue
            near = near_row * width + near_col
            if near in valid_walls and near not in claimed:
                pending.append((near, owner))
    return {**cell_area, **claimed}


def index(areas: list[LiveArea]) -> dict[int, str]:
    """Every assigned cell mapped to the id of the area holding it.

    A fold resolves many positions against one segmentation, so the caller builds this once.
    """
    return {cell: area.id for area in areas for cell in area.cells}

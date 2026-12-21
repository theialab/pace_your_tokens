"""Turn a depth and semantic buffer pair into world points, voxel votes and instance counts.

Pure numpy. The sensor render and the scene's own lookup tables belong to
`agent.sim.sim`; everything here takes arrays and returns values, so the geometry is
checkable without a simulator or a scene.

The unprojection is a standard pinhole against habitat-sim's own depth convention: the camera
looks down its own -Z, `fx` derives from the horizontal field of view and serves as `fy` too on
the square-pixel assumption, and the resulting camera-space points rotate by the agent's own
rotation matrix and translate by its position.

Three products come off one scan:

- **Geometry points.** Depth endpoints near the current floor reveal walkable cells. Endpoints in
  the body's height band reveal obstacles and establish floor beneath the observed surface when
  the capture folds. Neither consults the navmesh or semantic classes.
- **Voxel class votes.** Each distinct (voxel, semantic instance) pair once, with its real
  pixel count, keyed on the scene's raw semantic id. That id is the object instance, so the
  same real object seen again from any pose resolves to the same key. Ceiling and unclassified
  background are dropped: overhead geometry projected top-down smears a room's whole floor with
  a class nothing there has.
- **Instance pixel counts.** Per node id, for the aggregated scene graph. An instance enters
  at `MIN_INSTANCE_PIXELS` across the capture, so a stray edge pixel names no node.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from agent.sim import AGENT_HEIGHT_M

#: Voxel edge in metres for the semantic projection. One projected voxel is one map grid cell,
#: so binning here loses nothing the map would not quantize away itself.
VOXEL_M = 0.04

#: Depth below which a sample is dropped, habitat-lab's challenge ``min_depth``.
MIN_DEPTH_M = 0.5

#: How far above the capturing floor a wall sample has to sit to obstruct. The top is the
#: body's height, so an archway or door header above it leaves its cells walkable. `body_band`
#: gives another body's.
BODY_BAND_M = (0.15, AGENT_HEIGHT_M)


def body_band(height_m: float) -> tuple[float, float]:
    """`BODY_BAND_M` for a body ``height_m`` tall."""
    return BODY_BAND_M[0], height_m

#: Radius around a body-height depth return that the occupancy projection covers. A wall
#: surface occupies more than one 4 cm map cell even when its depth endpoints quantize sparsely.
OBSTACLE_FOOTPRINT_M = 0.08

#: Vertical tolerance for a depth endpoint to count as observed floor. This admits small rugs
#: and raster noise without treating furniture surfaces as walkable ground.
FLOOR_BAND_M = (-0.08, 0.08)

#: Height above the floor, in metres, where an undetected return marks its cell as wall when a
#: detector names the objects: above most furniture and below most ceilings.
WALL_BAND_M = (1.5, 2.1)

#: Heights about the body's floor, in metres, where `undetected_kinds` looks for the floor's own
#: surface. The navmesh can sit several centimetres above the mesh floor it was built on.
FLOOR_SEARCH_M = (-0.3, 0.15)

#: `undetected_kinds` codes.
NOT_CLASSED, FLOOR_KIND, WALL_KIND, OBSTACLE_KIND = 0, 1, 2, 3

#: Pixels an instance needs across a capture before it enters the scene graph.
MIN_INSTANCE_PIXELS = 24

#: Fraction of an instance's depth samples a capture's bounds leave out at each end of each
#: axis. A stray labelled pixel off the object stays outside its box.
BOUNDS_TRIM = 0.005

#: Bearing one sight ray covers. At the 5 m view radius, 0.5 degrees spans 4.4 cm, one map
#: cell.
FREE_RAY_DEGREES = 0.5


class VoxelVote(BaseModel):
    """One voxel's evidence for one semantic instance, from one capture."""

    x: float = Field(description="Voxel centre in world metres.")
    z: float = Field(description="Voxel centre in world metres.")
    klass: int = Field(description="Index into the scene's own class order.")
    pixels: int = Field(description="Pixels of this instance that landed in this voxel.")
    node_id: str | None = Field(
        default=None,
        description=(
            "The materialized tree node behind the instance. Absent where HM3D gives a surface a"
            " semantic id with no node behind it, which still paints but names no instance."
        ),
        exclude_if=lambda v: v is None,
    )


class InstanceSeen(BaseModel):
    """How much of one object instance a capture actually rendered, and where it stands.

    The position is the mean of the instance's own depth samples, so it is observed rather than
    annotated: an instance names no room until the survey says which area holds that point.
    """

    node_id: str = Field(description="The materialized tree node this instance is.")
    category: str = Field(description="The scene's own raw category text.")
    labels: list[str] = Field(
        default_factory=list,
        description=(
            "Every class the detector's views of this object gave it, most frequent first, as"
            " the latest capture showing it read them; empty under no detector perception."
        ),
        exclude_if=lambda v: not v,
    )
    position: list[float] = Field(
        default_factory=list,
        description="Where its rendered pixels unproject to, ``[x, y, z]`` in world metres.",
        exclude_if=lambda v: not v,
    )
    aabb_min: list[float] = Field(
        default_factory=list,
        description="Lowest corner of this capture's own depth samples, ``[x, y, z]``.",
        exclude_if=lambda v: not v,
    )
    aabb_max: list[float] = Field(
        default_factory=list,
        description="Highest corner of this capture's own depth samples, ``[x, y, z]``.",
        exclude_if=lambda v: not v,
    )
    pixels: int = Field(description="Pixels the capture rendered of it.")
    box: list[int] = Field(
        default_factory=list,
        description="``[left, top, right, bottom]`` frame pixels its rendered samples span.",
        exclude_if=lambda v: not v,
    )


class Capture(BaseModel):
    """What one capture observed, in world coordinates.

    ``wall_cells`` and ``floor_cells`` are grid cell indices rather than points: the caller
    already knows the grid a capture was taken against, and a cell index is what both the
    occupancy map and the fog read.
    """

    position: list[float] = Field(description="Where the capture was taken, ``[x, y, z]``.")
    heading: float = Field(
        description="Direction of view in radians, in the world's own XZ plane."
    )
    pitch_degrees: float = Field(
        default=0.0, description="Camera tilt the capture was taken at, up positive, from level."
    )
    floor_index: int = Field(description="Which grid the cells below index into.")
    wall_cells: list[int] = Field(
        default_factory=list,
        description="Cells wall geometry was found in. These draw.",
        exclude_if=lambda v: not v,
    )
    nav_wall_cells: list[int] = Field(
        default_factory=list,
        description="Cells carrying body-height obstacle geometry. These obstruct.",
        exclude_if=lambda v: not v,
    )
    floor_cells: list[int] = Field(
        default_factory=list,
        description="Cells established as floor by a sensor return.",
        exclude_if=lambda v: not v,
    )
    free_cells: list[int] = Field(
        default_factory=list,
        description=(
            "Obstacle cells along bearings with no depth return, from records captured before"
            " a missing return stopped marking space. No capture sets it now."
        ),
        exclude_if=lambda v: not v,
    )
    sight_cells: list[int] = Field(
        default_factory=list,
        description="Cells the depth sensor saw across at body height, from `sight_cells`.",
        exclude_if=lambda v: not v,
    )
    shadow_cells: list[int] = Field(
        default_factory=list,
        description="Cells within the view radius a body-height return hid, from `sight_cells`.",
        exclude_if=lambda v: not v,
    )
    votes: list[VoxelVote] = Field(
        default_factory=list,
        description="One entry per distinct voxel and instance pair.",
        exclude_if=lambda v: not v,
    )
    instances: list[InstanceSeen] = Field(
        default_factory=list,
        description="Instances rendered above the pixel floor.",
        exclude_if=lambda v: not v,
    )
    eye: list[float] = Field(
        default_factory=list,
        description="The depth sensor's world position, ``[x, y, z]``.",
        exclude_if=lambda v: not v,
    )
    rotation: list[list[float]] = Field(
        default_factory=list,
        description="The depth sensor's 3 x 3 world-from-camera rotation, by row.",
        exclude_if=lambda v: not v,
    )


def focal_length(width: int, hfov_deg: float) -> float:
    """Pinhole focal length in pixels for a horizontal field of view."""
    return (width / 2) / math.tan(math.radians(hfov_deg) / 2)


def unproject(
    depth: np.ndarray,
    position: np.ndarray,
    rotation_matrix: np.ndarray,
    hfov_deg: float,
    stride: int = 1,
    maximum_range_m: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points for every sampled pixel carrying real depth.

    Args:
        depth: ``(h, w)`` metres, habitat-sim's own depth sensor output.
        position: ``(3,)`` the camera's world position.
        rotation_matrix: ``(3, 3)`` the agent's rotation, world from camera.
        hfov_deg: The sensor's horizontal field of view.
        stride: Sample every ``stride``'th pixel in both axes.
        maximum_range_m: Furthest horizontal distance to retain in world metres.

    Returns:
        The world points ``(n, 3)``, and the row and column each came from, so a caller can
        index its own semantic buffer with them.
    """
    height, width = depth.shape[:2]
    fx = focal_length(width, hfov_deg)
    rows, cols = np.meshgrid(
        np.arange(0, height, stride), np.arange(0, width, stride), indexing="ij"
    )
    rows, cols = rows.ravel(), cols.ravel()
    d = depth[rows, cols]
    real = np.isfinite(d) & (d >= MIN_DEPTH_M)
    rows, cols, d = rows[real], cols[real], d[real]
    x_cam = (cols + 0.5 - width / 2) / fx * d
    y_cam = -(rows + 0.5 - height / 2) / fx * d
    z_cam = -d
    camera = np.stack([x_cam, y_cam, z_cam], axis=-1)
    points = camera @ rotation_matrix.T + np.asarray(position, dtype=np.float32)
    if maximum_range_m is not None:
        origin = np.asarray(position, dtype=np.float32)
        within_range = np.linalg.norm(points[:, [0, 2]] - origin[[0, 2]], axis=1) <= (
            maximum_range_m
        )
        points, rows, cols = points[within_range], rows[within_range], cols[within_range]
    return points, rows, cols


def cell_index(grid: dict[str, Any], x: float | np.ndarray, z: float | np.ndarray) -> Any:
    """Row-major cell index into ``grid`` for a world XZ position.

    ``grid`` is one entry of `agent.sim.world.live_map_grids`: its ``min_x``/``min_z`` are
    the real world origin of cell (0, 0), so this is an exact affine, not a fit.
    """
    col = np.floor((np.asarray(x) - grid["min_x"]) / grid["voxel_m"]).astype(np.int64)
    row = np.floor((np.asarray(z) - grid["min_z"]) / grid["voxel_m"]).astype(np.int64)
    inside = (row >= 0) & (row < grid["gh"]) & (col >= 0) & (col < grid["gw"])
    return np.where(inside, row * grid["gw"] + col, -1)


def blocked_cells(
    grid: dict[str, Any],
    points: np.ndarray,
    wall_mask: np.ndarray,
    band: tuple[float, float] = BODY_BAND_M,
    cells: np.ndarray | None = None,
) -> tuple[list[int], list[int]]:
    """Wall cells and all obstructing cells inside a body-height band above the floor.

    Geometry determines obstruction. ``wall_mask`` only determines which of those obstacles
    draw as walls, so furniture remains blocked without acquiring wall semantics. ``cells`` is
    `cell_index` of ``points``, where the caller holds it already.
    """
    if not len(points):
        return [], []
    if len(wall_mask) != len(points):
        raise ValueError("wall_mask must carry one value per depth point")
    if cells is None:
        cells = cell_index(grid, points[:, 0], points[:, 2])
    above = points[:, 1] - grid["floor_y"]
    in_band = (cells >= 0) & (above >= band[0]) & (above <= band[1])
    endpoints = {int(c) for c in cells[in_band].tolist()}
    wall_endpoints = {int(c) for c in cells[in_band & wall_mask].tolist()}
    radius = max(0, round(OBSTACLE_FOOTPRINT_M / float(grid["voxel_m"])))
    width, height = int(grid["gw"]), int(grid["gh"])

    def footprint(found: set[int]) -> list[int]:
        covered = set()
        for cell in found:
            row, col = divmod(cell, width)
            for d_row in range(-radius, radius + 1):
                for d_col in range(-radius, radius + 1):
                    if d_row * d_row + d_col * d_col > radius * radius:
                        continue
                    near_row, near_col = row + d_row, col + d_col
                    if 0 <= near_row < height and 0 <= near_col < width:
                        covered.add(near_row * width + near_col)
        return sorted(covered)

    return footprint(wall_endpoints), footprint(endpoints)


def floor_level(
    grid: dict[str, Any], points: np.ndarray, mask: np.ndarray | None = None,
) -> float:
    """The floor's own surface, as an offset from ``grid["floor_y"]``.

    The offset is the most common height, to the centimetre, of the returns inside
    `FLOOR_SEARCH_M`, those ``mask`` keeps where given, and 0 where none lies there.
    """
    if not len(points):
        return 0.0
    above = points[:, 1] - grid["floor_y"]
    low = (above >= FLOOR_SEARCH_M[0]) & (above <= FLOOR_SEARCH_M[1])
    if mask is not None:
        low &= mask
    if not np.any(low):
        return 0.0
    bins = np.round((above[low] - FLOOR_SEARCH_M[0]) * 100).astype(np.int64)
    return FLOOR_SEARCH_M[0] + int(np.bincount(bins).argmax()) / 100


def undetected_kinds(
    grid: dict[str, Any], points: np.ndarray, undetected: np.ndarray,
    band: tuple[float, float] = BODY_BAND_M, cells: np.ndarray | None = None,
) -> np.ndarray:
    """Floor, wall or obstacle for each depth return no detection covers, from height alone.

    The floor level is `floor_level` over the undetected returns; a return inside
    `FLOOR_BAND_M` of that level is floor. A cell
    holding undetected returns both inside
    ``band``, the body's height band, and inside `WALL_BAND_M`, a surface rising through both,
    is wall, and so is every undetected return above the floor band in it. Any
    other undetected return inside ``band`` is an obstacle. Codes are `FLOOR_KIND`,
    `WALL_KIND`, `OBSTACLE_KIND`, and `NOT_CLASSED` for a detected return or one outside
    every band, a ceiling's among them. ``cells`` is `cell_index` of ``points``, where the caller
    holds it already.
    """
    kinds = np.full(len(points), NOT_CLASSED, dtype=np.int8)
    if not len(points):
        return kinds
    if cells is None:
        cells = cell_index(grid, points[:, 0], points[:, 2])
    above = points[:, 1] - grid["floor_y"]
    undetected = undetected & (cells >= 0)
    level = floor_level(grid, points, undetected)
    floor = (
        undetected
        & (above - level >= FLOOR_BAND_M[0]) & (above - level <= FLOOR_BAND_M[1])
    )
    body = undetected & (above >= band[0]) & (above <= band[1])
    high = undetected & (above >= WALL_BAND_M[0]) & (above <= WALL_BAND_M[1])
    rising = np.intersect1d(cells[body], cells[high])
    wall = undetected & ~floor & (above > FLOOR_BAND_M[1]) & np.isin(cells, rising)
    obstacle = body & ~wall
    kinds[floor] = FLOOR_KIND
    kinds[wall] = WALL_KIND
    kinds[obstacle] = OBSTACLE_KIND
    return kinds


def floor_cells(
    grid: dict[str, Any], points: np.ndarray, band: tuple[float, float] = FLOOR_BAND_M,
    cells: np.ndarray | None = None,
) -> list[int]:
    """Cells depth endpoints reveal at the current floor level.

    ``cells`` is `cell_index` of ``points``, where the caller holds it already.
    """
    if not len(points):
        return []
    if cells is None:
        cells = cell_index(grid, points[:, 0], points[:, 2])
    above = points[:, 1] - grid["floor_y"]
    on_floor = (cells >= 0) & (above >= band[0]) & (above <= band[1])
    return sorted({int(c) for c in cells[on_floor].tolist()})


def floor_view_cells(
    grid: dict[str, Any],
    points: np.ndarray,
    origin: list[float] | np.ndarray,
    heading: float,
    hfov_deg: float,
    cells: np.ndarray | None = None,
) -> list[int]:
    """Measured floor returns inside the camera's horizontal view.

    ``cells`` is `cell_index` of ``points``, where the caller holds it already.
    """
    found = np.array(floor_cells(grid, points, cells=cells), dtype=np.int64)
    voxel = float(grid["voxel_m"])
    rows, cols = np.divmod(found, int(grid["gw"]))
    x = float(grid["min_x"]) + (cols + 0.5) * voxel
    z = float(grid["min_z"]) + (rows + 0.5) * voxel
    bearing = np.arctan2(x - float(origin[0]), z - float(origin[2]))
    offset = (bearing - heading + math.pi) % (2 * math.pi) - math.pi
    return found[np.abs(offset) <= math.radians(hfov_deg) / 2].tolist()


def sight_cells(
    grid: dict[str, Any],
    depth: np.ndarray,
    eye: np.ndarray,
    rotation_matrix: np.ndarray,
    hfov_deg: float,
    maximum_range_m: float,
    band: tuple[float, float] = BODY_BAND_M,
    stride: int = 2,
) -> tuple[list[int], list[int]]:
    """Cells the depth sensor saw across at body height, and cells an obstacle hid from it.

    Pixels bin by horizontal bearing into ``FREE_RAY_DEGREES`` rays.
    A ray's reach is its nearest return inside ``band`` above ``grid["floor_y"]`` within
    ``maximum_range_m``. The sightline runs from the eye to that reach, or to the radius where
    the ray has no such return and holds a pixel at or above the horizon; a ray of descending
    pixels alone, as in a downward look, sees no body-height space past its returns. The shadow
    runs from past the reach to the radius, and only a ray with an obstacle return casts one.

    Returns:
        ``(sightline, shadow)``, each sorted cell indices.
    """
    height, width = depth.shape[:2]
    fx = focal_length(width, hfov_deg)
    rows, cols = np.meshgrid(
        np.arange(0, height, stride), np.arange(0, width, stride), indexing="ij"
    )
    rows, cols = rows.ravel(), cols.ravel()
    d = depth[rows, cols].astype(np.float64)
    camera = np.stack([
        (cols + 0.5 - width / 2) / fx,
        -(rows + 0.5 - height / 2) / fx,
        -np.ones(len(rows)),
    ], axis=-1)
    direction = camera @ np.asarray(rotation_matrix, dtype=np.float64).T
    flat = np.hypot(direction[:, 0], direction[:, 2])
    keep = flat > 1e-9
    direction, flat, d = direction[keep], flat[keep], d[keep]
    returned = np.isfinite(d) & (d > 0)
    reached = np.where(returned, d, 0.0)
    horizontal = flat * reached
    above = float(eye[1]) + direction[:, 1] * reached - float(grid["floor_y"])
    obstacle = (
        returned & (d >= MIN_DEPTH_M) & (above >= band[0]) & (above <= band[1])
        & (horizontal <= maximum_range_m)
    )

    heading = heading_of(np.asarray(rotation_matrix))
    bearing = np.arctan2(direction[:, 0], direction[:, 2])
    offset = (bearing - heading + math.pi) % (2 * math.pi) - math.pi
    step = math.radians(FREE_RAY_DEGREES)
    bins = np.floor((offset + math.pi) / step).astype(np.int64)
    count = int(math.ceil(2 * math.pi / step)) + 1
    sampled_bins = np.zeros(count, dtype=bool)
    sampled_bins[bins] = True
    level = np.zeros(count, dtype=bool)
    level[bins[direction[:, 1] >= 0]] = True
    nearest = np.full(count, np.inf)
    np.minimum.at(nearest, bins[obstacle], horizontal[obstacle])
    # A bin between two sampled bins takes the nearer one's rays, so pixel columns sparser
    # than `FREE_RAY_DEGREES` leave no gaps in the fan.
    sampled = np.flatnonzero(sampled_bins)
    if len(sampled):
        span = np.arange(sampled[0], sampled[-1] + 1)
        right = np.clip(np.searchsorted(sampled, span), 0, len(sampled) - 1)
        left = np.clip(right - 1, 0, len(sampled) - 1)
        closer = np.where(
            np.abs(sampled[left] - span) <= np.abs(sampled[right] - span),
            sampled[left], sampled[right],
        )
        nearest[span] = nearest[closer]
        level[span] = level[closer]
        sampled_bins[span] = True

    blocked = np.isfinite(nearest)
    sight_end = np.where(blocked, nearest, np.where(level, maximum_range_m, 0.0))
    sight = _bearing_cells(
        grid, eye, heading, step, np.flatnonzero(sampled_bins & (sight_end > 0)),
        np.zeros(count), sight_end,
    )
    shadow = _bearing_cells(
        grid, eye, heading, step, np.flatnonzero(blocked & (nearest < maximum_range_m)),
        nearest + float(grid["voxel_m"]), np.full(count, maximum_range_m),
    )
    return sorted(sight), sorted(shadow - sight)


def _bearing_cells(
    grid: dict[str, Any],
    eye: np.ndarray,
    heading: float,
    step: float,
    rays: np.ndarray,
    begin: np.ndarray,
    end: np.ndarray,
) -> set[int]:
    """Cells along each ray of ``rays`` from ``begin`` to ``end`` metres, half a cell apart."""
    if not len(rays):
        return set()
    voxel = float(grid["voxel_m"])
    angles = heading + (rays + 0.5) * step - math.pi
    start_m = begin[rays]
    samples = np.maximum(np.floor((end[rays] - start_m) / (voxel / 2)).astype(np.int64) + 1, 0)
    ray_of = np.repeat(np.arange(len(rays)), samples)
    start = np.repeat(np.cumsum(samples) - samples, samples)
    t = start_m[ray_of] + (np.arange(len(ray_of)) - start) * (voxel / 2)
    found = cell_index(
        grid,
        float(eye[0]) + np.sin(angles[ray_of]) * t,
        float(eye[2]) + np.cos(angles[ray_of]) * t,
    )
    cells = {int(cell) for cell in np.unique(found).tolist()}
    cells.discard(-1)
    return cells


def voxel_votes(
    points: np.ndarray,
    semantic_ids: np.ndarray,
    class_by_id: np.ndarray,
    node_id_by_id: dict[int, str],
    voxel_m: float = VOXEL_M,
) -> list[VoxelVote]:
    """One vote per distinct (voxel, semantic instance) pair, with its real pixel count.

    ``class_by_id`` maps a raw semantic id to a class index, or -1 to drop the sample.
    """
    if not len(points):
        return []
    classes = class_by_id[np.clip(semantic_ids, 0, len(class_by_id) - 1)]
    keep = classes >= 0
    if not np.any(keep):
        return []
    kept, kept_ids = points[keep], semantic_ids[keep].astype(np.int64)
    vx = np.round(kept[:, 0] / voxel_m).astype(np.int64)
    vz = np.round(kept[:, 2] / voxel_m).astype(np.int64)
    triples = np.stack([vx, vz, kept_ids], axis=1)
    unique, counts = np.unique(triples, axis=0, return_counts=True)
    votes = []
    for (cell_x, cell_z, raw_id), pixels in zip(unique.tolist(), counts.tolist(), strict=True):
        klass = int(class_by_id[min(max(int(raw_id), 0), len(class_by_id) - 1)])
        if klass < 0:
            continue
        votes.append(
            VoxelVote(
                x=round(cell_x * voxel_m, 3),
                z=round(cell_z * voxel_m, 3),
                klass=klass,
                pixels=int(pixels),
                node_id=node_id_by_id.get(int(raw_id)),
            )
        )
    return votes


def instances_seen(
    semantic_ids: np.ndarray,
    points: np.ndarray,
    node_id_by_id: dict[int, str],
    category_by_id: dict[int, str],
    minimum: int = MIN_INSTANCE_PIXELS,
    mapped_node_ids: set[str] | None = None,
    pixel_rows: np.ndarray | None = None,
    pixel_cols: np.ndarray | None = None,
    labels_by_id: dict[int, list[str]] | None = None,
) -> list[InstanceSeen]:
    """Every mapped instance rendered at least ``minimum`` pixels, and where it stands.

    Args:
        semantic_ids: The scene's own raw id per sampled pixel, parallel to ``points``.
        points: ``(n, 3)`` world positions those pixels unproject to.
        node_id_by_id: The materialized tree node behind each raw id.
        category_by_id: The scene's own category text behind each raw id.
        minimum: Pixels an instance needs across the capture before it counts.
        mapped_node_ids: Nodes represented by the capture's top-down map evidence. ``None``
            keeps every node, for callers that do not construct a map.
        pixel_rows, pixel_cols: The frame pixel each sample came from, parallel to
            ``points``; with them each instance carries its frame box.
        labels_by_id: Every class a detector gave each raw id, most frequent first.

    Returns:
        One `InstanceSeen` per instance, each carrying the mean of its own depth samples and
        their bounds between the `BOUNDS_TRIM` and ``1 - BOUNDS_TRIM`` quantiles. An instance
        whose raw id names no tree node is dropped.
    """
    if not len(semantic_ids):
        return []
    ids, counts = np.unique(semantic_ids.astype(np.int64), return_counts=True)
    seen = []
    for raw_id, pixels in zip(ids.tolist(), counts.tolist(), strict=True):
        if pixels < minimum:
            continue
        node_id = node_id_by_id.get(int(raw_id))
        if node_id is None or (
            mapped_node_ids is not None and node_id not in mapped_node_ids
        ):
            continue
        own = semantic_ids.astype(np.int64) == int(raw_id)
        mine = points[own]
        box = (
            [int(pixel_cols[own].min()), int(pixel_rows[own].min()),
             int(pixel_cols[own].max()) + 1, int(pixel_rows[own].max()) + 1]
            if pixel_rows is not None and pixel_cols is not None else []
        )
        low, high = (
            np.quantile(mine, [BOUNDS_TRIM, 1 - BOUNDS_TRIM], axis=0) if len(mine) else ([], [])
        )
        seen.append(
            InstanceSeen(
                node_id=node_id,
                category=category_by_id.get(int(raw_id), "unknown"),
                labels=list((labels_by_id or {}).get(int(raw_id), [])),
                position=[float(v) for v in mine.mean(axis=0)] if len(mine) else [],
                aabb_min=[float(v) for v in low],
                aabb_max=[float(v) for v in high],
                pixels=int(pixels),
                box=box,
            )
        )
    return seen


def heading_of(rotation_matrix: Any) -> float:
    """The direction the camera looks, as an angle in the world's XZ plane.

    ``rotation_matrix`` is a world-from-camera rotation, an array or nested rows. The camera
    looks down its own -Z, so the third column of the rotation matrix negated is the forward
    vector.
    """
    return float(math.atan2(-rotation_matrix[0][2], -rotation_matrix[2][2]))

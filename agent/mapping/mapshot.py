"""Render one floor of a live episode's survey as a PNG a reader can point at.

The renderer matches the layers, order, and colours in `frontend/src/lib/live/render.ts`.
Models and people therefore use the same map state. Cells are painted at one pixel per grid
cell, then scaled to the requested width before fixed-size labels and markers are drawn.

Four layers, bottom up:

1. The navmesh: walkable and unwalkable cells from grid materialization. Walkable cells are
   valid body positions and walking targets.
2. The survey: no-return obstacle cells, 2D-cone-only floor in slate over them, then each
   camera-frustum class in `wire.LiveMap.palette`'s order, with wall geometry painted over all.
   A no-return cell lies on a bearing where depth returned nothing, such as past a window or
   through a mesh hole; it is an obstacle and covers the navmesh colour.
3. The fog: an opaque tint over every cell no capture has covered. The navmesh remains hidden
   until sensor evidence reaches it.
4. What the episode did: the trajectory, the agent, each observed frontier, and a label per room
   on the graph.

A room is labelled only where the episode's graph already holds it -- entered, seen into, or
carrying a frontier. Other region counts and locations remain under fog of war.

Given the class names beside the palette, a legend band naming every colour this render drew
sits under the floor. `MapLegend.legend_px` is its height, and the affine above covers the
floor alone.

`legend` carries the cell-to-world affine and every label position. It converts selected pixels
or cells back to metres.

`episode_map` draws the model's map instead: the whole explored floor at a fixed scale, north-up
in the episode frame, each area filled in its `area_hues` colour and frontier cells edged, with
an `EpisodeMapLegend` carrying the affine onto the episode frame.
"""

from __future__ import annotations

import io
import math
from typing import Any

import a11
import numpy as np
from pydantic import BaseModel, Field

from agent.mapping import nav
from agent import sim as sim_package
from agent import state as models
from agent.episode import points
from agent.mapping import object_category
from agent.sim import sim

#: Cells the navmesh calls unwalkable, and cells a body can stand in.
#: `frontend/src/lib/live/render.ts`'s own two constants.
BLOCKED_RGB = (10, 25, 46)
WALKABLE_RGB = (31, 76, 122)

#: Walkable floor reached by the horizontal 2D cone but not classified by the camera frustum.
#: `frontend/src/lib/live/render.ts` carries the same colour.
CONE_FLOOR_RGB = (52, 76, 96)

#: Obstacle: bearings where depth returned nothing, as past a window or a mesh hole.
#: `frontend/src/lib/live/render.ts` carries the same colour.
NO_RETURN_RGB = (72, 48, 60)

#: Cells with no capture evidence are fully hidden; navmesh geometry is earned by seeing it.
UNSEEN_RGB = (4, 10, 20)
UNSEEN_ALPHA = 1.0

#: Colours for the trail and the agent, one red. The agent's is `--color-player` in
#: `frontend/src/app/globals.css`.
AGENT_RGB = (255, 106, 82)
TRAIL_RGB = AGENT_RGB

#: A closed subtask's stop: a gold star, its points' and notches' radii in pixels, and the ink
#: of the number inside a filled one; the dashboard map's ``MARKS.stop`` star.
STOP_RGB = (255, 215, 0)
STOP_OUTER_PX = 11.0
STOP_INNER_PX = 5.5
STOP_TEXT_RGB = (10, 28, 52)

#: Cells a collision kept the body's centre out of, drawn over the survey.
CONTACT_RGB = (255, 0, 255)
CONTACT_LABEL = "collision point"

#: Pixels a marker measures at the rendered scale.
AGENT_RADIUS_PX = 10

#: How far past the survey the picture reaches, in metres, and the smallest span it draws.
#: The window is the evidence plus this margin, so the picture's edge says how far the survey
#: has been widened rather than where the floor ends.
SURVEY_MARGIN_M = 3.0
MIN_SPAN_M = 8.0

#: The legend band under the floor: one swatch and its name per colour drawn, wrapped into rows.
LEGEND_SWATCH_PX = 9
LEGEND_ROW_PX = 15
LEGEND_GAP_PX = 12
LEGEND_PAD_PX = 6
LEGEND_TEXT_PX = 11
LEGEND_TEXT_RGB = (219, 228, 236)
LEGEND_BG_RGB = (10, 16, 28)

#: What the fixed layers are called in the band. The semantic classes carry their own names.
UNSEEN_LABEL = "unseen"
WALKABLE_LABEL = "walkable"
CONE_FLOOR_LABEL = "floor, 2D cone only"
NO_RETURN_LABEL = "obstacle, no depth return"
TRAIL_LABEL = "path walked"
AGENT_LABEL = "you, facing the arrow"

#: Pixel coordinate lines: their colour, and their labels' text and backing colours.
GRID_LINE_RGB = (150, 160, 172)
GRID_TEXT_RGB = (236, 240, 244)
GRID_TEXT_BG_RGB = (10, 16, 28)


class LabelledRoom(BaseModel):
    """One room drawn on the map, and where its label sits."""

    room: str = Field(description="Raw region id, which is the label as well.")
    cell: list[int] = Field(
        default_factory=list, description="``[col, row]`` the label is anchored at."
    )
    pixel: list[int] = Field(
        default_factory=list, description="``[x, y]`` in the returned image."
    )
    position: list[float] = Field(
        default_factory=list, description="The same point in world metres, ``[x, y, z]``."
    )


class MapColour(BaseModel):
    """One colour a render drew, and what it marks."""

    label: str = Field(description="What it marks: a layer, a class, or a node's graph label.")
    colour: str = Field(description="HTML colour, such as ``#e6194b``.")


class MapLegend(BaseModel):
    """How to read a point off the image, and what is drawn on it.

    Every field describes the window the picture draws, which is the whole floor or the survey
    plus a margin. ``min_x``/``min_z`` are the world position of the window's own cell (0, 0),
    so ``x = min_x + (col + 0.5) * voxel_m`` and ``z = min_z + (row + 0.5) * voxel_m`` are
    exact for a column and row of the returned image. ``scale`` is pixels per cell.
    """

    floor_index: int = Field(description="Which of the house's floors is drawn.")
    width_px: int = Field(description="The image's width.")
    height_px: int = Field(description="The floor's height, above the legend band.")
    gw: int = Field(description="Cells across the window.")
    gh: int = Field(description="Cells down the window.")
    scale: float = Field(description="Pixels per cell.")
    min_x: float = Field(description="World x of the window's cell (0, 0), in metres.")
    min_z: float = Field(description="World z of the window's cell (0, 0), in metres.")
    voxel_m: float = Field(description="Cell edge in metres.")
    floor_y: float = Field(description="World height of this floor's walkable surface.")
    rooms: list[LabelledRoom] = Field(
        default_factory=list,
        description="Every room drawn, with its label's own position.",
        exclude_if=lambda v: not v,
    )
    agent: list[int] = Field(
        default_factory=list,
        description="``[col, row]`` the agent stands on, where it stands on this floor.",
        exclude_if=lambda v: not v,
    )
    surveyed_cells: int = Field(
        default=0, description="Cells any capture has evidence for on this floor."
    )
    colours: list[MapColour] = Field(
        default_factory=list,
        description="Every colour drawn, in painting order: the fixed layers, then each class.",
        exclude_if=lambda v: not v,
    )
    legend_px: int = Field(
        default=0,
        description=(
            "Height of the legend band under the floor. ``height_px`` covers the floor alone,"
            " so the returned image is ``height_px + legend_px`` tall."
        ),
    )

    def key(self) -> str:
        """The colour key as one line of text, each label with its HTML colour."""
        return colour_key(self.colours)


def colour_key(colours: list[MapColour]) -> str:
    """``colours`` as one line of text, each label with its HTML colour."""
    return "Map colours: " + "; ".join(f"{entry.label} {entry.colour}" for entry in colours)


def require() -> None:
    """Refuse the render where pillow is absent, naming what provides it."""
    try:
        import PIL  # noqa: F401, PLC0415
    except ImportError as exc:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message="pillow is not installed. Install it with `pip install -e '.[live]'`.",
        ).to_exception() from exc


def _blocked_at(blocked: list[list[bool]], row: int, col: int) -> bool:
    """Whether the navmesh calls one cell unwalkable, out of the raw materialized rows."""
    if row >= len(blocked):
        return True
    line = blocked[row]
    return True if col >= len(line) else bool(line[col])


def render(
    grid: dict[str, Any],
    floor_index: int,
    semantic: dict[int, int],
    wall_cells: set[int],
    floor_cells: set[int],
    surveyed: set[int],
    palette: list[tuple[int, int, int]],
    width_px: int,
    trajectory: list[list[float]] | None = None,
    agent: list[float] | None = None,
    heading: float = 0.0,
    rooms: dict[str, list[float]] | None = None,
    classes: list[str] | None = None,
    margin_m: float | None = None,
    frame_anchor: list[float] | None = None,
    grid_px: int | None = None,
    free_cells: set[int] | None = None,
    contact_cells: set[int] | None = None,
    window: tuple[int, int, int, int] | None = None,
    band: bool = True,
) -> tuple[bytes, MapLegend]:
    """One floor as PNG bytes, and the legend for reading a point back off it.

    ``semantic``, ``wall_cells``, ``floor_cells`` and ``surveyed`` are cell indices against
    ``grid``; the caller has already dropped whatever belongs to another floor. ``floor_cells``
    distinguishes ground revealed by the horizontal cone from pixels classified by the camera
    frustum. ``free_cells`` holds no-return cells; `no_return` selects the cells drawn in
    `NO_RETURN_RGB`, under floor, walls and classes. ``heading`` is the direction the body
    faces, in radians, which orients the arrow.

    ``rooms`` maps each room to its own anchor in world metres. Nothing is drawn for it: the
    anchors reach ``legend.rooms``, and the picture stays the survey, the trail and the body.

    ``classes`` names each entry of ``palette``. Given, `MapLegend.colours` names every colour
    this render drew, and with ``band`` a legend band under the floor carries one swatch per
    colour, `MapLegend.legend_px` being its height.

    ``margin_m`` crops the picture to the cells carrying evidence plus that many metres of
    unseen ground on every side. Omitted, the picture covers the whole floor, whose edges say
    how large the house is. ``frame_anchor`` keeps that world position at the picture's centre
    while the evidence window expands, so successive episode maps share a stable frame.

    ``grid_px`` draws a line every that many pixels across the floor, labelled with its pixel
    coordinate along the top and left edges. The lines sit on top of the picture and change
    no position the legend describes.

    ``window`` is a `survey_window` result that replaces the one computed from this render's
    evidence, so successive renders of one floor share a frame and a scale.
    """
    require()
    from PIL import Image, ImageDraw  # noqa: PLC0415 -- gated by require

    grid_w, grid_h = int(grid["gw"]), int(grid["gh"])
    voxel = float(grid["voxel_m"])
    blocked = grid.get("blocked") or []
    free_cells = set(free_cells or ())
    col0, row0, width, height = window or survey_window(
        grid, surveyed | set(floor_cells) | set(wall_cells) | set(semantic) | free_cells,
        agent, margin_m,
        frame_anchor,
    )
    window_min_x = float(grid["min_x"]) + col0 * voxel
    window_min_z = float(grid["min_z"]) + row0 * voxel

    def placed(cell: int) -> tuple[int, int] | None:
        """One grid cell as a column and row of the window, where the window covers it."""
        row, col = divmod(cell, grid_w)
        col, row = col - col0, row - row0
        return (col, row) if 0 <= col < width and 0 <= row < height else None

    base = Image.new("RGB", (width, height), BLOCKED_RGB)
    pixels = base.load()
    for row in range(height):
        for col in range(width):
            grid_row, grid_col = row + row0, col + col0
            inside = 0 <= grid_row < grid_h and 0 <= grid_col < grid_w
            if inside and not _blocked_at(blocked, grid_row, grid_col):
                pixels[col, row] = WALKABLE_RGB
    unreturned = no_return(
        grid, free_cells, set(floor_cells) | set(wall_cells) | set(semantic)
    )
    for cell in unreturned:
        if (at := placed(cell)) is not None:
            pixels[at] = NO_RETURN_RGB
    for cell in floor_cells:
        if (at := placed(cell)) is not None:
            pixels[at] = CONE_FLOOR_RGB
    for cell in wall_cells:
        if (at := placed(cell)) is not None:
            pixels[at] = object_category.WALL_RGB
    for cell, klass in semantic.items():
        if 0 <= klass < len(palette) and (at := placed(cell)) is not None:
            pixels[at] = palette[klass]
    contact_cells = set(contact_cells or ())
    for cell in contact_cells:
        if (at := placed(cell)) is not None:
            pixels[at] = CONTACT_RGB
    for row in range(height):
        for col in range(width):
            grid_row, grid_col = row + row0, col + col0
            covered = (
                0 <= grid_row < grid_h
                and 0 <= grid_col < grid_w
                and grid_row * grid_w + grid_col in surveyed
            )
            if covered:
                continue
            was = pixels[col, row]
            pixels[col, row] = tuple(
                round(channel * (1 - UNSEEN_ALPHA) + tint * UNSEEN_ALPHA)
                for channel, tint in zip(was, UNSEEN_RGB, strict=True)
            )

    scale = width_px / width
    out_width, out_height = max(1, round(width * scale)), max(1, round(height * scale))
    image = base.resize((out_width, out_height), Image.NEAREST)
    if grid_px:
        _pixel_grid(image, grid_px)
    draw = ImageDraw.Draw(image)

    def to_pixel(position: list[float]) -> tuple[float, float]:
        """One world point as a pixel of the rendered image."""
        col = (position[0] - window_min_x) / voxel
        row = (position[2] - window_min_z) / voxel
        return col * scale, row * scale

    def to_cell(position: list[float]) -> list[int]:
        col = int((position[0] - window_min_x) // voxel)
        row = int((position[2] - window_min_z) // voxel)
        return [col, row]

    draw_route(draw, scale, window_min_x, window_min_z, voxel, trajectory, None, heading)
    labelled: list[LabelledRoom] = []
    for room, anchor in sorted((rooms or {}).items()):
        if len(anchor) < 3:
            continue
        x, y = to_pixel(anchor)
        labelled.append(
            LabelledRoom(
                room=room,
                cell=to_cell(anchor),
                pixel=[round(x), round(y)],
                position=[float(value) for value in anchor[:3]],
            )
        )
    standing: list[int] = []
    if agent and len(agent) >= 3:
        draw_route(draw, scale, window_min_x, window_min_z, voxel, None, agent, heading)
        standing = to_cell(agent)

    entries = _entries(
        semantic=semantic,
        wall_cells=wall_cells,
        floor_cells=floor_cells,
        free_cells=unreturned,
        palette=palette,
        classes=classes,
        trailed=bool(trajectory and len(trajectory) > 1),
        standing=bool(standing),
        contact_cells=contact_cells,
    ) if classes else []
    image, band_px = _with_legend(image, entries) if band else (image, 0)

    legend = MapLegend(
        floor_index=floor_index,
        width_px=out_width,
        height_px=out_height,
        legend_px=band_px,
        gw=width,
        gh=height,
        scale=scale,
        min_x=window_min_x,
        min_z=window_min_z,
        voxel_m=voxel,
        floor_y=float(grid.get("floor_y", 0.0)),
        rooms=labelled,
        agent=standing,
        colours=[
            MapColour(label=label, colour=object_category.hex_of(rgb)) for rgb, label in entries
        ],
        surveyed_cells=len(surveyed),
    )
    return _png(image), legend


def draw_route(
    draw: Any,
    scale: float,
    min_x: float,
    min_z: float,
    voxel: float,
    trajectory: list[list[float]] | None,
    agent: list[float] | None,
    heading: float,
    arrow_px: float = AGENT_RADIUS_PX,
    colours: list[str] | None = None,
    trail_px: int | None = None,
) -> None:
    """The trail and the body's arrow, onto a floor `render` drew.

    ``draw`` is an ``ImageDraw`` over the floor; ``scale``, ``min_x``, ``min_z`` and ``voxel``
    are the `MapLegend` fields of that render. The arrow points along ``heading`` and reaches
    ``arrow_px`` from its centre to its nose. ``colours``, parallel to ``trajectory``, draws
    each leg in the colour of the pose it reaches, as a chained episode's subtasks do. The
    trail is ``trail_px`` wide, or one cell when None.
    """

    def to_pixel(position: list[float]) -> tuple[float, float]:
        return (position[0] - min_x) / voxel * scale, (position[2] - min_z) / voxel * scale

    if trajectory and len(trajectory) > 1:
        poses = [
            (pose, colours[index] if colours else TRAIL_RGB)
            for index, pose in enumerate(trajectory) if len(pose) >= 3
        ]
        # One polyline per run of legs sharing a colour; leg i ends at pose i.
        first = 1
        for last in range(1, len(poses)):
            if last + 1 < len(poses) and poses[last + 1][1] == poses[first][1]:
                continue
            draw.line(
                [to_pixel(pose) for pose, _colour in poses[first - 1:last + 1]],
                fill=poses[first][1], width=trail_px or max(1, round(scale)), joint="curve",
            )
            first = last + 1
    if agent and len(agent) >= 3:
        _arrow(draw, *to_pixel(agent), math.pi / 2 - heading, arrow_px)


def draw_stops(
    draw: Any,
    scale: float,
    min_x: float,
    min_z: float,
    voxel: float,
    stops: list[tuple[list[float], int, bool]],
    font: Any,
) -> None:
    """Each closed subtask's stop, ``(pose, number, succeeded)``: a gold five-point star holding
    its number, filled for a success and outlined otherwise."""
    for pose, number, succeeded in stops:
        x = (pose[0] - min_x) / voxel * scale
        y = (pose[2] - min_z) / voxel * scale
        star = [
            (
                x + radius * math.cos(-math.pi / 2 + point * math.pi / 5),
                y + radius * math.sin(-math.pi / 2 + point * math.pi / 5),
            )
            for point in range(10)
            for radius in [STOP_OUTER_PX if point % 2 == 0 else STOP_INNER_PX]
        ]
        if succeeded:
            draw.polygon(star, fill=STOP_RGB)
        else:
            draw.polygon(star, outline=STOP_RGB, width=2)
        draw.text(
            (x, y), str(number), fill=STOP_TEXT_RGB if succeeded else STOP_RGB, font=font,
            anchor="mm",
        )


def survey_window(
    grid: dict[str, Any],
    evidence: set[int],
    agent: list[float] | None,
    margin_m: float | None,
    frame_anchor: list[float] | None = None,
) -> tuple[int, int, int, int]:
    """The cells the picture covers: ``(col, row, width, height)`` in the floor's own grid.

    ``margin_m`` omitted, the whole floor. Given, the cells carrying evidence and the body,
    widened by that margin and by whatever `MIN_SPAN_M` asks for. The window reaches outside
    the grid where the margin does, and those cells paint as unseen, so the picture's edge is
    a constant distance past the survey rather than the floor's own boundary.

    ``frame_anchor`` makes the window symmetric about one observed position. Every dimension
    remains a function of evidence, so no size the caller has not surveyed reaches the picture.
    """
    grid_w, grid_h = int(grid["gw"]), int(grid["gh"])
    if margin_m is None:
        return 0, 0, grid_w, grid_h
    voxel = float(grid["voxel_m"])
    columns = [cell % grid_w for cell in evidence]
    rows = [cell // grid_w for cell in evidence]
    if agent and len(agent) >= 3:
        columns.append(int((agent[0] - float(grid["min_x"])) // voxel))
        rows.append(int((agent[2] - float(grid["min_z"])) // voxel))
    least = max(1, round(MIN_SPAN_M / voxel))
    if not columns:
        # Nothing surveyed and no body placed: the smallest span over the floor's middle, which
        # draws as unseen throughout and keeps the frame a constant.
        left, right = _widened(grid_w // 2, grid_w // 2, least)
        top, bottom = _widened(grid_h // 2, grid_h // 2, least)
        return left, top, right - left + 1, bottom - top + 1
    margin = max(1, round(margin_m / voxel))
    left, right = min(columns) - margin, max(columns) + margin
    top, bottom = min(rows) - margin, max(rows) + margin
    if frame_anchor and len(frame_anchor) >= 3:
        anchor_col = int((frame_anchor[0] - float(grid["min_x"])) // voxel)
        anchor_row = int((frame_anchor[2] - float(grid["min_z"])) // voxel)
        radius = max(
            anchor_col - left,
            right - anchor_col,
            anchor_row - top,
            bottom - anchor_row,
            math.ceil((least - 1) / 2),
        )
        return anchor_col - radius, anchor_row - radius, radius * 2 + 1, radius * 2 + 1
    left, right = _widened(left, right, least)
    top, bottom = _widened(top, bottom, least)
    return left, top, right - left + 1, bottom - top + 1


def _widened(low: int, high: int, least: int) -> tuple[int, int]:
    """``(low, high)`` grown about its middle until it spans ``least`` cells."""
    short = least - (high - low + 1)
    if short <= 0:
        return low, high
    return low - short // 2, high + (short - short // 2)


def no_return(grid: dict[str, Any], free_cells: set[int], painted: set[int]) -> set[int]:
    """Free cells with no ``painted`` cell among their eight neighbours or in their own place.

    ``painted`` is the floor, wall and class cells. Distant floor returns land up to 6 cm apart
    on a 4 cm raster; the one-cell margin keeps the gaps between them out of this layer.
    `frontend/src/lib/live/render.ts`'s ``paintSemantic`` applies the same margin.
    """
    width, height = int(grid["gw"]), int(grid["gh"])
    out = set()
    for cell in free_cells - painted:
        row, col = divmod(cell, width)
        if not any(
            0 <= row + d_row < height and 0 <= col + d_col < width
            and (row + d_row) * width + col + d_col in painted
            for d_row in (-1, 0, 1)
            for d_col in (-1, 0, 1)
        ):
            out.add(cell)
    return out


def _entries(
    semantic: dict[int, int],
    wall_cells: set[int],
    floor_cells: set[int],
    palette: list[tuple[int, int, int]],
    classes: list[str] | None,
    trailed: bool,
    standing: bool,
    free_cells: set[int] | None = None,
    contact_cells: set[int] | None = None,
) -> list[tuple[tuple[int, int, int], str]]:
    """Every colour this render drew, with the name to read it by, in painting order.

    The fixed layers come first, then one entry per semantic class the floor carries. A colour
    already named is dropped, so a wall cell and the ``wall`` class share one swatch.
    """
    names = list(classes or [])
    entries: list[tuple[tuple[int, int, int], str]] = [
        (UNSEEN_RGB, UNSEEN_LABEL),
        (WALKABLE_RGB, WALKABLE_LABEL),
    ]
    if floor_cells:
        entries.append((CONE_FLOOR_RGB, CONE_FLOOR_LABEL))
    if free_cells:
        entries.append((NO_RETURN_RGB, NO_RETURN_LABEL))
    for klass in sorted(set(semantic.values())):
        if 0 <= klass < len(palette) and klass < len(names):
            entries.append((palette[klass], names[klass].replace("_", " ")))
    if wall_cells:
        entries.append((object_category.WALL_RGB, "wall"))
    if contact_cells:
        entries.append((CONTACT_RGB, CONTACT_LABEL))
    entries.extend(_route_entries(trailed, standing))
    seen: set[tuple[int, int, int]] = set()
    kept: list[tuple[tuple[int, int, int], str]] = []
    for colour, label in entries:
        if colour in seen:
            continue
        seen.add(colour)
        kept.append((colour, label))
    return kept


def _route_entries(trailed: bool, standing: bool) -> list[tuple[tuple[int, int, int], str]]:
    """The trail's and the body's entries, as one where they share a colour."""
    if trailed and standing and TRAIL_RGB == AGENT_RGB:
        return [(AGENT_RGB, f"{TRAIL_LABEL} and {AGENT_LABEL}")]
    return [
        *([(TRAIL_RGB, TRAIL_LABEL)] if trailed else []),
        *([(AGENT_RGB, AGENT_LABEL)] if standing else []),
    ]


def _with_legend(
    image: Any, entries: list[tuple[tuple[int, int, int], str]]
) -> tuple[Any, int]:
    """``image`` with the legend band under it, and the band's height.

    Entries wrap into as many rows as the image is wide enough for. An empty list returns the
    floor alone and a band of zero.
    """
    if not entries:
        return image, 0
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415 -- gated by require

    font = ImageFont.load_default(size=LEGEND_TEXT_PX)
    width = image.width
    rows: list[list[tuple[tuple[int, int, int], str, float]]] = [[]]
    used = float(LEGEND_PAD_PX)
    for colour, label in entries:
        span = LEGEND_SWATCH_PX + 4 + font.getlength(label)
        if rows[-1] and used + span > width - LEGEND_PAD_PX:
            rows.append([])
            used = float(LEGEND_PAD_PX)
        rows[-1].append((colour, label, used))
        used += span + LEGEND_GAP_PX
    band = LEGEND_PAD_PX + len(rows) * LEGEND_ROW_PX

    out = Image.new("RGB", (width, image.height + band), LEGEND_BG_RGB)
    out.paste(image, (0, 0))
    draw = ImageDraw.Draw(out)
    for index, row in enumerate(rows):
        top = image.height + LEGEND_PAD_PX // 2 + index * LEGEND_ROW_PX
        for colour, label, left in row:
            draw.rectangle(
                [left, top + 2, left + LEGEND_SWATCH_PX, top + 2 + LEGEND_SWATCH_PX],
                fill=colour,
                outline=LEGEND_TEXT_RGB,
            )
            draw.text(
                (left + LEGEND_SWATCH_PX + 4, top),
                label,
                fill=LEGEND_TEXT_RGB,
                font=font,
            )
    return out, band


def _pixel_grid(image: Any, step: int) -> None:
    """Draw a line every ``step`` pixels and label each with its coordinate at the edge."""
    from PIL import ImageDraw, ImageFont  # noqa: PLC0415 -- gated by require

    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=LEGEND_TEXT_PX)
    for x in range(step, image.width, step):
        draw.line([(x, 0), (x, image.height - 1)], fill=GRID_LINE_RGB, width=1)
    for y in range(step, image.height, step):
        draw.line([(0, y), (image.width - 1, y)], fill=GRID_LINE_RGB, width=1)
    for x in range(step, image.width, step):
        _label(draw, font, x + 2, 1, str(x))
    for y in range(step, image.height, step):
        _label(draw, font, 2, y + 1, str(y))


def _label(draw: Any, font: Any, x: float, y: float, text: str) -> None:
    """One coordinate label on a dark backing box."""
    left, top, right, bottom = draw.textbbox((x, y), text, font=font)
    draw.rectangle([left - 1, top - 1, right + 1, bottom + 1], fill=GRID_TEXT_BG_RGB)
    draw.text((x, y), text, fill=GRID_TEXT_RGB, font=font)


def _area_tag(
    draw: Any, font: Any, x: float, y: float, text: str, width: int, height: int,
) -> tuple[float, float, float, float]:
    """An area's tag centred on ``(x, y)``, kept inside a ``width`` by ``height`` picture:
    its id ``text``, black on a white box. Returns the box."""
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    box_w = (right - left) + 2 * AREA_TAG_PAD_PX
    box_h = (bottom - top) + 2 * AREA_TAG_PAD_PX
    x0 = min(max(x - box_w / 2, 0), max(width - box_w, 0))
    y0 = min(max(y - box_h / 2, 0), max(height - box_h, 0))
    draw.rectangle([x0, y0, x0 + box_w, y0 + box_h], fill=AREA_TAG_BG_RGB,
                   outline=AREA_TAG_INK_RGB)
    draw.text((x0 + AREA_TAG_PAD_PX - left, y0 + AREA_TAG_PAD_PX - top), text,
              fill=AREA_TAG_INK_RGB, font=font)
    return x0, y0, x0 + box_w, y0 + box_h


def _arrow(
    draw: Any, x: float, y: float, angle: float, radius: float,
    fill: tuple[int, int, int] = AGENT_RGB, outline: tuple[int, int, int] | None = None,
    width: int = 0,
) -> None:
    """The body as the arrow `drawPlayer` draws, its nose along ``angle`` on screen.

    ``angle`` is in radians from the image's +x towards its +y. On a picture whose rows run the
    way world z does, a heading ``h`` reads ``pi / 2 - h``, the reduction the canvas makes.
    ``outline`` edges the arrow ``width`` pixels thick, over its fill.
    """
    # Nose, back corner, notch, back corner, in the arrow's own frame rotated onto `angle`.
    corners = [
        (radius, 0.0),
        (-radius * 0.7, radius * 0.75),
        (-radius * 0.3, 0.0),
        (-radius * 0.7, -radius * 0.75),
    ]
    points = [
        (
            x + across * math.cos(angle) - along * math.sin(angle),
            y + across * math.sin(angle) + along * math.cos(angle),
        )
        for across, along in corners
    ]
    draw.polygon(points, fill=fill)
    if outline is not None and width:
        draw.line([*points, points[0], points[1]], fill=outline, width=width, joint="curve")


def _png(image: Any) -> bytes:
    """One image as PNG bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def world_to_pixel(legend: MapLegend, position: list[float]) -> tuple[float, float]:
    """One world point as a pixel of the image `legend` describes."""
    col = (position[0] - legend.min_x) / legend.voxel_m
    row = (position[2] - legend.min_z) / legend.voxel_m
    return col * legend.scale, row * legend.scale


# ── The model's map ─────────────────────────────────────────────────────────
# The picture a playing model reads each round: the whole explored floor at a fixed scale,
# north-up in the episode frame, bounded by observed cells alone.

#: Metres one pixel of the model's map covers by default: one survey cell.
MODEL_MAP_METRES_PER_PX = 0.04

#: Unseen floor drawn beyond the outermost bounding cell, in metres.
MODEL_MAP_MARGIN_M = 0.25

#: Light area fills, each with the name the area line reads it by. No class, frontier or goal
#: colour is among them, and every class mark is darker than all of them.
AREA_HUES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("blue", (150, 182, 240)),
    ("orange", (250, 190, 130)),
    ("green", (160, 220, 140)),
    ("purple", (200, 165, 235)),
    ("yellow", (245, 228, 120)),
    ("teal", (115, 205, 190)),
    ("pink", (245, 178, 212)),
    ("brown", (205, 170, 130)),
    ("red", (240, 130, 125)),
)

#: Areas whose nearest cells lie this close touch, across a wall or a strip of fog, and
#: share no hue while another is free.
TOUCH_M = 0.5

#: The model map's fixed layers and mark colours.
MODEL_FOG_RGB = (70, 76, 88)
MODEL_WALL_RGB = (22, 22, 26)
MODEL_FLOOR_RGB = (200, 202, 206)
FRONTIER_RGB = (225, 0, 150)
ADDED_RGB = object_category.CATEGORY_RGB[object_category.ADDED_WORD]
ADDED_OUTLINE_RGB = (0, 0, 0)

#: The body on the model's map: a black arrow edged in white, a look no other mark has, over
#: a trail in `MODEL_TRAIL_RGB`, a saturated orange-red no area fill takes.
MODEL_ARROW_RGB = (0, 0, 0)
MODEL_ARROW_OUTLINE_RGB = (255, 255, 255)
MODEL_ARROW_OUTLINE_PX = 3
MODEL_ARROW_RADIUS_PX = 13
MODEL_TRAIL_PX = 3
MODEL_TRAIL_RGB = (235, 60, 20)

#: Share of fog an observed cell out of view blends in: it keeps its hue, darker.
MODEL_OUT_OF_VIEW_DIM = 0.55

#: Class marks are the `object_category` palette scaled by this, darker than any area fill.
CLASS_SHADE = 0.6

#: Ruler lines, drawn only on request, one per metre of the episode frame.
RULER_RGB = (120, 126, 134)

#: An area's tag on the model's map: its id, black on a white box, in
#: the spot of its visible fill farthest from anything else.
AREA_TAG_TEXT_PX = 11
AREA_TAG_PAD_PX = 2
AREA_TAG_BG_RGB = (255, 255, 255)
AREA_TAG_INK_RGB = (0, 0, 0)

_FOG, _FLOOR, _WALL, _FRONTIER, _OUTLINE, _ADDED = range(6)
_HUE0 = 8
_CLASS0 = _HUE0 + len(AREA_HUES)


def class_mark_rgb(klass: int) -> tuple[int, int, int]:
    """The model map's mark for a `sim.SEMANTIC_CLASSES` index, the same in every episode.

    An added word's class marks as an other object; the model's map draws its cells in
    `ADDED_RGB` instead.
    """
    name = sim.SEMANTIC_CLASSES[klass]
    if name == object_category.ADDED_WORD:
        name = object_category.OTHER_OBJECT
    red, green, blue = object_category.class_rgb(name)
    return round(red * CLASS_SHADE), round(green * CLASS_SHADE), round(blue * CLASS_SHADE)


class EpisodeMapLegend(BaseModel):
    """How to read the model's map: its affine onto the episode frame, and its colours.

    The episode frame has its origin at ``origin``, +y along ``facing`` and +x to its right.
    Pixel ``(u, v)``'s centre is ``x = left_m + (u + 0.5) * metres_per_px`` and
    ``y = top_m - (v + 0.5) * metres_per_px``.
    """

    floor_index: int = Field(description="Which of the house's floors is drawn.")
    width_px: int = Field(description="The image's width.")
    height_px: int = Field(description="The image's height.")
    metres_per_px: float = Field(description="Metres one pixel covers along either axis.")
    left_m: float = Field(description="Episode-frame x of the image's left edge.")
    top_m: float = Field(description="Episode-frame y of the image's top edge.")
    origin: list[float] = Field(description="World ``[x, y, z]`` of the frame's origin.")
    facing: float = Field(description="World heading of the frame's +y, in radians.")
    areas: dict[str, str] = Field(
        default_factory=dict,
        description="Each area id drawn and its `AREA_HUES` name; empty with areas off.",
    )
    colours: list[MapColour] = Field(
        default_factory=list,
        description="Every mark colour drawn: each class, then the frontier colour, then the detected-word colour, always.",
    )

    def key(self) -> str:
        """The mark colours as one line of text, each label with its HTML colour."""
        return colour_key(self.colours)

    def point(self, u: float, v: float) -> tuple[float, float]:
        """The episode-frame point at pixel ``(u, v)``'s centre."""
        return (
            self.left_m + (u + 0.5) * self.metres_per_px,
            self.top_m - (v + 0.5) * self.metres_per_px,
        )

    def pixel(self, x: float, y: float) -> tuple[float, float]:
        """Where episode-frame point ``(x, y)`` falls on the image."""
        return (x - self.left_m) / self.metres_per_px, (self.top_m - y) / self.metres_per_px


def area_hues(
    live_state: models.LiveState, grid: dict[str, Any], floor_index: int
) -> dict[str, str]:
    """Every area of one floor and the `AREA_HUES` name it fills with.

    Areas whose cells come within `TOUCH_M` of each other touch, across a wall or a strip of
    fog, and never share a hue while one is free. An area ``live_state.area_hues`` names keeps
    its hue unless a touching area earlier in id order keeps the same one. Each other area, in
    id order, takes the first hue no area carries; with every hue in use, the hue no touching
    area carries whose nearest bearer lies farthest from it. The caller stores the result in
    ``live_state.area_hues`` so the next render keeps it.
    """
    areas = sorted(live_state.areas.get(floor_index, []), key=lambda a: (len(a.id), a.id))
    names = [name for name, _rgb in AREA_HUES]
    stored = live_state.area_hues.get(floor_index, {})
    gaps = _gaps(grid, areas)

    def touching(area_id: str) -> set[str]:
        return {other for other, metres in gaps[area_id].items() if metres <= TOUCH_M}

    hues: dict[str, str] = {}
    for area in areas:
        hue = stored.get(area.id)
        if hue in names and all(hues.get(other) != hue for other in touching(area.id)):
            hues[area.id] = hue
    for area in areas:
        if area.id in hues:
            continue
        near = touching(area.id)
        apart = {
            name: min(
                (gaps[area.id].get(other, math.inf) for other, hue in hues.items() if hue == name),
                default=math.inf,
            )
            for name in names
        }
        untouched = [name for name in names if all(hues.get(o) != name for o in near)]
        hues[area.id] = max(untouched or names, key=lambda name: apart[name])
    return {area.id: hues[area.id] for area in live_state.areas.get(floor_index, [])}


def _gaps(grid: dict[str, Any], areas: list[models.LiveArea]) -> dict[str, dict[str, float]]:
    """Metres between the nearest cells of every two areas holding cells, by area id."""
    from scipy import ndimage  # noqa: PLC0415 -- a live dependency, as in `frontier`

    width, voxel = int(grid["gw"]), float(grid["voxel_m"])
    out: dict[str, dict[str, float]] = {area.id: {} for area in areas}
    held = {area.id: np.asarray(area.cells, dtype=np.int64) for area in areas if area.cells}
    if len(held) < 2:
        return out
    every = np.concatenate(list(held.values()))
    row0, col0 = int((every // width).min()), int((every % width).min())
    shape = (int((every // width).max()) - row0 + 1, int((every % width).max()) - col0 + 1)
    for area_id, cells in held.items():
        outside = np.ones(shape, dtype=bool)
        outside[cells // width - row0, cells % width - col0] = False
        distance = ndimage.distance_transform_edt(outside)
        for other, theirs in held.items():
            if other != area_id:
                nearest = distance[theirs // width - row0, theirs % width - col0].min()
                out[area_id][other] = float(nearest) * voxel
    return out


def _grown(mask: Any, steps: int) -> Any:
    """A boolean raster dilated by ``steps`` cells along rows and columns."""
    out = mask.copy()
    rows, cols = mask.shape
    for d_row in range(-steps, steps + 1):
        for d_col in range(-steps, steps + 1):
            out[max(0, d_row):rows + min(0, d_row), max(0, d_col):cols + min(0, d_col)] |= (
                mask[max(0, -d_row):rows - max(0, d_row), max(0, -d_col):cols - max(0, d_col)]
            )
    return out


def episode_map(
    state: models.EpisodeState,
    grids: list[dict[str, Any]],
    floor_index: int | None = None,
    areas: bool = True,
    frontiers: bool = True,
    metres_per_px: float = MODEL_MAP_METRES_PER_PX,
    rulers: bool = False,
    in_view: set[int] | None = None,
) -> tuple[bytes, EpisodeMapLegend]:
    """The model's map of one floor as PNG bytes, and the legend reading it.

    The picture covers the floor's floor, wall, object and frontier cells plus
    `MODEL_MAP_MARGIN_M`; free-only ray cells draw where they fall inside it. North-up in
    the episode frame (`agent.episode.points.frame`), at ``metres_per_px``. Of the floor's
    grid only ``gw``, ``min_x``, ``min_z`` and ``voxel_m`` are read: its extent sets nothing,
    and a pixel past it draws as fog. ``floor_index`` defaults to the episode's floor.

    Layers, bottom up: fog, neutral floor, each area's `area_hues` fill (``areas``), walls,
    class marks (`class_mark_rgb`), frontier cells (``frontiers``), cells of the
    `object_category.ADDED_WORD` class, which words the model added with `detect` name (in
    `ADDED_RGB`, grown by a pixel and outlined), the trail, each area's tag (``areas``) and the
    body arrow. ``in_view`` names the
    cells the body sees from where it stands, `visual_memory.view_cells`; every other observed floor,
    area, wall and class pixel blends `MODEL_OUT_OF_VIEW_DIM` of fog, while frontiers and added
    marks keep their colour. An area's tag, its id ``A1`` in a white box, sits where
    its visible fill lies farthest from any other pixel. ``rulers`` adds a line every metre;
    the area tags are the default picture's only text. The caller persists ``legend.areas``
    into ``LiveState.area_hues`` so areas keep their hues.
    """
    require()
    from PIL import Image, ImageDraw, ImageFont  # noqa: PLC0415 -- gated by require
    from scipy import ndimage  # noqa: PLC0415 -- a live dependency, as in `_gaps`

    live_state = state.live
    floor = (live_state.floor_index or 0) if floor_index is None else floor_index
    grid = grids[floor]
    width, voxel = int(grid["gw"]), float(grid["voxel_m"])
    min_x, min_z = float(grid["min_x"]), float(grid["min_z"])
    evidence = live_state.evidence
    semantic = evidence.semantic.get(floor, {})
    walls = set(evidence.wall_cells.get(floor, set()))
    floor_cells = set(evidence.floor_cells.get(floor, set()))
    free = set(evidence.free_cells.get(floor, set()))
    edge = [
        cell for way_outs in live_state.openings.values() for way_out in way_outs
        if way_out.floor_index == floor for cell in way_out.cells
    ] if frontiers else []
    # Free-only cells are depth rays, some reaching metres past a window or a door; they
    # draw inside the window and never widen it.
    bounding = (
        floor_cells | walls | set(evidence.nav_wall_cells.get(floor, set())) | set(semantic)
        | set(edge)
    ) or free
    frame = points.frame(state)
    origin, facing = list(frame.position[:3]), float(frame.heading)
    hues = area_hues(live_state, grid, floor) if areas else {}
    if not bounding:
        at = live_state.position or origin
        bounding = {int((at[2] - min_z) // voxel) * width + int((at[0] - min_x) // voxel)}

    # A raster of layer codes over the bounding cells' box, in grid rows and columns.
    cells = np.fromiter(bounding, dtype=np.int64)
    pad = 4
    row0 = int((cells // width).min()) - pad
    col0 = int((cells % width).min()) - pad
    codes = np.full(
        (
            int((cells // width).max()) - row0 + pad + 1,
            int((cells % width).max()) - col0 + pad + 1,
        ),
        _FOG,
        dtype=np.uint8,
    )

    def mask_of(group: set[int] | list[int]) -> Any:
        mask = np.zeros(codes.shape, dtype=bool)
        if group:
            flat = np.fromiter(group, dtype=np.int64)
            rows, cols = flat // width - row0, flat % width - col0
            inside = (rows >= 0) & (rows < codes.shape[0]) & (cols >= 0) & (cols < codes.shape[1])
            mask[rows[inside], cols[inside]] = True
        return mask

    painted = floor_cells | walls | set(semantic)
    codes[mask_of(floor_cells | (free - no_return(grid, free, painted)))] = _FLOOR
    names = [name for name, _rgb in AREA_HUES]
    drawn_areas = live_state.areas.get(floor, []) if areas else []
    # Areas may share a hue, so a second raster tells which area each cell is.
    owner = np.zeros(codes.shape, dtype=np.int16)
    for number, area in enumerate(drawn_areas, 1):
        codes[mask_of(area.cells)] = _HUE0 + names.index(hues[area.id])
        owner[mask_of(area.cells)] = number
    codes[mask_of(walls)] = _WALL
    by_class: dict[int, list[int]] = {}
    for cell, klass in semantic.items():
        by_class.setdefault(klass, []).append(cell)
    wall_class, floor_class = sim.CLASS_INDEX["wall"], sim.CLASS_INDEX["floor"]
    added_class = sim.CLASS_INDEX[object_category.ADDED_WORD]
    for klass, group in sorted(by_class.items()):
        if klass not in (floor_class, added_class) and 0 <= klass < len(sim.SEMANTIC_CLASSES):
            codes[mask_of(group)] = _WALL if klass == wall_class else _CLASS0 + klass
    grow = max(1, round(metres_per_px / voxel))
    if frontiers:
        codes[_grown(mask_of(edge), grow)] = _FRONTIER
    # An object's cells often lie in a thin band along a wall: added marks grow by one
    # pixel and take a pixel of outline.
    added = mask_of(by_class.get(added_class, []))
    codes[_grown(added, 2 * grow)] = _OUTLINE
    codes[_grown(added, grow)] = _ADDED

    # The window in the episode frame, then each pixel's centre sampled from the raster.
    ahead_x, ahead_z = math.sin(facing), math.cos(facing)
    off_x = min_x + (cells % width + 0.5) * voxel - origin[0]
    off_z = min_z + (cells // width + 0.5) * voxel - origin[2]
    frame_x = -off_x * ahead_z + off_z * ahead_x
    frame_y = off_x * ahead_x + off_z * ahead_z
    reach = MODEL_MAP_MARGIN_M + voxel / 2
    left, top = float(frame_x.min()) - reach, float(frame_y.max()) + reach
    out_w = max(1, math.ceil((float(frame_x.max()) + reach - left) / metres_per_px))
    out_h = max(1, math.ceil((top - float(frame_y.min()) + reach) / metres_per_px))
    point_x, point_y = np.meshgrid(
        left + (np.arange(out_w) + 0.5) * metres_per_px,
        top - (np.arange(out_h) + 0.5) * metres_per_px,
    )
    rows = np.floor(
        (origin[2] + point_x * ahead_x + point_y * ahead_z - min_z) / voxel
    ).astype(np.int64) - row0
    cols = np.floor(
        (origin[0] - point_x * ahead_z + point_y * ahead_x - min_x) / voxel
    ).astype(np.int64) - col0
    inside = (rows >= 0) & (rows < codes.shape[0]) & (cols >= 0) & (cols < codes.shape[1])
    sampled = np.full((out_h, out_w), _FOG, dtype=np.uint8)
    sampled[inside] = codes[rows[inside], cols[inside]]
    table = np.zeros((_CLASS0 + len(sim.SEMANTIC_CLASSES), 3), dtype=np.uint8)
    for code, rgb in (
        (_FOG, MODEL_FOG_RGB), (_FLOOR, MODEL_FLOOR_RGB), (_WALL, MODEL_WALL_RGB),
        (_FRONTIER, FRONTIER_RGB), (_OUTLINE, ADDED_OUTLINE_RGB), (_ADDED, ADDED_RGB),
        *((_HUE0 + index, rgb) for index, (_name, rgb) in enumerate(AREA_HUES)),
        *((_CLASS0 + k, class_mark_rgb(k)) for k in range(2, len(sim.SEMANTIC_CLASSES))),
    ):
        table[code] = rgb
    rgb = table[sampled]
    if in_view is not None:
        seen = np.zeros(codes.shape, dtype=bool)
        seen[mask_of(in_view)] = True
        lit = np.zeros((out_h, out_w), dtype=bool)
        lit[inside] = seen[rows[inside], cols[inside]]
        dim = ~lit & ~np.isin(sampled, [_FOG, _FRONTIER, _OUTLINE, _ADDED])
        fog = np.array(MODEL_FOG_RGB, dtype=np.float32)
        rgb[dim] = (
            rgb[dim] * (1.0 - MODEL_OUT_OF_VIEW_DIM) + fog * MODEL_OUT_OF_VIEW_DIM
        ).astype(np.uint8)
    image = Image.fromarray(rgb, "RGB")
    draw = ImageDraw.Draw(image)

    def to_pixel(position: list[float]) -> tuple[float, float]:
        x, y = points.to_frame(frame, position)
        return (x - left) / metres_per_px, (top - y) / metres_per_px

    if rulers:
        for metre in range(math.ceil(left), math.floor(left + out_w * metres_per_px) + 1):
            u = (metre - left) / metres_per_px
            draw.line([(u, 0), (u, out_h)], fill=RULER_RGB, width=1)
        for metre in range(math.ceil(top - out_h * metres_per_px), math.floor(top) + 1):
            v = (top - metre) / metres_per_px
            draw.line([(0, v), (out_w, v)], fill=RULER_RGB, width=1)
    trail = [
        to_pixel(pose) for pose in live_state.pose_history
        if len(pose) >= 3 and sim.floor_for(grids, pose[1]) == floor
    ]
    if len(trail) > 1:
        draw.line(trail, fill=MODEL_TRAIL_RGB, width=MODEL_TRAIL_PX, joint="curve")
    body = live_state.position
    on_floor = bool(body) and len(body) >= 3 and sim.floor_for(grids, body[1]) == floor
    if drawn_areas:
        owned = np.zeros((out_h, out_w), dtype=np.int16)
        owned[inside] = owner[rows[inside], cols[inside]]
        # A tag keeps off the trail and the arrow, which draw over the fill.
        taken = Image.new("L", (out_w, out_h), 0)
        marks = ImageDraw.Draw(taken)
        if len(trail) > 1:
            marks.line(trail, fill=255, width=MODEL_TRAIL_PX, joint="curve")
        if on_floor:
            u, v = to_pixel(body)
            around = MODEL_ARROW_RADIUS_PX + MODEL_ARROW_OUTLINE_PX
            marks.ellipse([u - around, v - around, u + around, v + around], fill=255)
        free_px = np.asarray(taken) == 0
        font = ImageFont.load_default(size=AREA_TAG_TEXT_PX)
        for number, area in enumerate(drawn_areas, 1):
            hue = names.index(hues[area.id])
            open_fill = (owned == number) & (sampled == _HUE0 + hue) & free_px
            if open_fill.any():
                distance = ndimage.distance_transform_edt(open_fill)
                v, u = np.unravel_index(int(distance.argmax()), distance.shape)
                x0, y0, x1, y1 = _area_tag(
                    draw, font, float(u), float(v), nav.room_display_id(state, area.id),
                    out_w, out_h,
                )
                free_px[max(int(y0) - 1, 0):int(y1) + 2, max(int(x0) - 1, 0):int(x1) + 2] = False
    if on_floor:
        heading = (sim_package.heading_of(live_state.rotation) or 0.0) - facing
        # Turning by +t from the start facing points along (-sin t, cos t) in the
        # frame; image rows run against +y.
        # The arrow stays whole inside the picture, nudged in from an edge where needed.
        keep = MODEL_ARROW_RADIUS_PX + MODEL_ARROW_OUTLINE_PX
        u, v = to_pixel(body)
        u = min(max(u, keep), max(out_w - keep, keep))
        v = min(max(v, keep), max(out_h - keep, keep))
        _arrow(
            draw, u, v, math.atan2(-math.cos(heading), -math.sin(heading)),
            MODEL_ARROW_RADIUS_PX, MODEL_ARROW_RGB, MODEL_ARROW_OUTLINE_RGB, MODEL_ARROW_OUTLINE_PX,
        )

    drawn = set(np.unique(sampled).tolist())
    colours = [
        MapColour(
            label=sim.SEMANTIC_CLASSES[code - _CLASS0].replace("_", " "),
            colour=object_category.hex_of(class_mark_rgb(code - _CLASS0)),
        )
        for code in sorted(drawn) if code >= _CLASS0
    ]
    if _FRONTIER in drawn:
        colours.append(MapColour(label="frontier", colour=object_category.hex_of(FRONTIER_RGB)))
    # The detected-word colour is always keyed, drawn or not.
    colours.append(MapColour(label="detected word", colour=object_category.hex_of(ADDED_RGB)))
    legend = EpisodeMapLegend(
        floor_index=floor,
        width_px=out_w,
        height_px=out_h,
        metres_per_px=metres_per_px,
        left_m=left,
        top_m=top,
        origin=origin,
        facing=facing,
        areas=hues,
        colours=colours,
    )
    return _png(image), legend


#: JPEG qualities `fit_frame` tries, best first, before it halves a frame's side.
FRAME_QUALITIES = (90, 75, 60, 45, 30)


def fit_frame(
    jpeg: bytes, longest_px: int = sim_package.MODEL_FRAME_PX, max_bytes: int | None = None,
) -> bytes:
    """A JPEG frame at most ``longest_px`` on its longer side, as a playing model receives it.

    ``max_bytes`` bounds the encoding: the best of `FRAME_QUALITIES` that fits, at half the
    side while even the lowest does not.
    """
    require()
    from PIL import Image  # noqa: PLC0415 -- gated by require

    picture = Image.open(io.BytesIO(jpeg))
    if max(picture.size) <= longest_px and (max_bytes is None or len(jpeg) <= max_bytes):
        return jpeg
    picture = picture.convert("RGB")
    while True:
        picture.thumbnail((longest_px, longest_px), Image.Resampling.LANCZOS)
        for quality in FRAME_QUALITIES:
            out = io.BytesIO()
            picture.save(out, format="JPEG", quality=quality)
            if max_bytes is None or out.tell() <= max_bytes or longest_px <= 1:
                return out.getvalue()
        longest_px //= 2


def class_colours() -> list[MapColour]:
    """Every class mark the model's map can draw, each label with its HTML colour."""
    return [
        MapColour(label=name.replace("_", " "), colour=object_category.hex_of(class_mark_rgb(klass)))
        for klass, name in enumerate(sim.SEMANTIC_CLASSES)
        if klass >= 2 and name != object_category.ADDED_WORD
    ]

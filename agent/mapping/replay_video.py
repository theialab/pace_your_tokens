"""Render a live episode's replay as an MP4 video: the 2D map beside the colour camera.

Each frame folds the archived capture deltas up to one capture, draws the floor the body stands
on through `agent.mapping.mapshot`, and places the colour frame beside it,
both panels in one row of one height. Every floor keeps one window, the final survey plus
`mapshot.SURVEY_MARGIN_M`, so the map holds its scale across the video.

Given an open `sim.Scene`, the video plays every walk and turn: the body walks at `WALK_M_S`
and turns at `TURN_DEG_S`, one frame every ``frame_ms``, and the camera renders at every frame.
A route capture folds into the map once the body passes it. The survey is painted once per floor and
capture, in `MAP_WORKERS` processes beside the camera render, and each frame draws only its
trail and body over it. Without a scene, the video
draws one frame per step and the cameras hold the newest archived look.

A chained episode plays as one video. Its trail is the walker's red, the subtask in play at full
strength and each earlier one fainter (`trail_colour`), the caption names the subtask in play,
each subtask opens on a `TITLE_MS` hold naming it, and a closed subtask's stop stays pinned as a
gold numbered star, filled for a success and outlined otherwise. A subtask skipped for its floor
or for want of a route holds one card where it falls.

Frames stream to the H.264 encoder `imageio_ffmpeg` bundles as they are drawn. Requires pillow
and imageio-ffmpeg, the live extra, so callers import this module where `mapshot.require` has
passed.
"""

from __future__ import annotations

import io
import itertools
import math
import multiprocessing
import os
import re
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import imageio_ffmpeg
from PIL import Image, ImageDraw, ImageFont

from agent import sim as sim_package
from agent.records import replay
from agent.sim import world
from agent.mapping import visual_memory, mapshot, object_category
from agent.sim import sim
from agent.state import EpisodeState, episode_dir

#: Height of the caption band above the map and cameras.
CAPTION_PX = 22

#: How long the last frame holds, in milliseconds.
FINAL_HOLD_MS = 2000

#: `imageio_ffmpeg.write_frames` quality, 1 to 10; 5 is libx264 CRF 25.
VIDEO_QUALITY = 5

#: libx264 preset the encoder runs at.
VIDEO_PRESET = "veryfast"

#: Frame duration with a scene and without one, and the height of the row in pixels.
DEFAULT_FRAME_MS = 50
STEP_FRAME_MS = 600
DEFAULT_ROW_PX = 360

#: Width of the trail on the map, in pixels of the survey render.
TRAIL_PX = 4

#: A chained episode's trail opacity on its first subtask and on the one in play.
TRAIL_FIRST_ALPHA = 0.2
TRAIL_LAST_ALPHA = 0.85

#: Processes painting survey maps while the main process renders the cameras.
MAP_WORKERS = max(1, min(8, (os.cpu_count() or 2) - 2))

#: How many times faster than 1 m/s and 90 deg/s the body moves in video time, with a scene.
SPEEDUP = 4

#: How fast the body walks and turns in video time, with a scene.
WALK_M_S = 1.0 * SPEEDUP
TURN_DEG_S = 90.0 * SPEEDUP

#: How long a chained episode holds the frame opening each subtask, and each skipped card.
TITLE_MS = 1500

#: Longest instruction prefix a video's file name carries.
NAME_INSTRUCTION_CHARS = 60

#: The camera frames drawn beside the map, left to right.
CAMERAS = ("colour",)


def file_name(state: EpisodeState, method: str, model: str | None, episode_id: str) -> str:
    """``<instruction>_<method>_<model>_<episode id>.mp4``, each part safe in a file name.

    ``method`` is `store.episode_type`, such as ``agent-graph``. The instruction
    is lowercased, hyphenated and cut to `NAME_INSTRUCTION_CHARS`; an episode with none reads
    ``free-exploration``, and one with no recorded model reads ``no-model``. A benchmark episode
    names its benchmark, split and index, as ``hm3d-val-unseen-0``, in place of the instruction.
    """
    instruction = state.mission.instruction if state.mission is not None else ""
    played = state.benchmark_episode
    if played is not None:
        instruction = f"{played.benchmark} {played.split} {played.index}"
    words = re.sub(r"[^a-z0-9]+", "-", instruction.lower()).strip("-")
    words = words[:NAME_INSTRUCTION_CHARS].rstrip("-") or "free-exploration"
    tag = re.sub(r"[^A-Za-z0-9.-]+", "-", model or "").strip("-") or "no-model"
    return f"{words}_{method}_{tag}_{episode_id}.mp4"


class Shot(NamedTuple):
    """One planned video frame: its caption, the capture it folds to, and the body's pose.

    A chained episode's shot carries the trail colour of each ``trail`` pose and the stops of
    the subtasks closed by then, ``(pose, number, succeeded)``.
    """

    caption: str
    sequence: int
    pose: list[float]
    heading: float
    trail: list[list[float]]
    colours: list[str] | None = None
    stops: tuple[tuple[tuple[float, ...], int, bool], ...] = ()


class Survey:
    """The capture deltas folded forward, per floor, as the replay reaches each one."""

    def __init__(self, deltas: list[dict]) -> None:
        self.deltas = deltas
        self.folded = 0
        self.semantic: dict[int, dict[int, int]] = {}
        self.cells: dict[str, dict[int, set[int]]] = {
            name: {}
            for name in ("wall_cells", "nav_wall_cells", "floor_cells", "free_cells",
                         "contact_cells")
        }

    def fold(self, through: int) -> None:
        """Fold every delta whose sequence is at most ``through``."""
        while self.folded < len(self.deltas) and self.deltas[self.folded]["sequence"] <= through:
            delta = self.deltas[self.folded]
            floor = int(delta.get("floor_index", 0))
            classes = self.semantic.setdefault(floor, {})
            classes.update(zip(delta.get("cells") or [], delta.get("classes") or []))
            for name, per_floor in self.cells.items():
                per_floor.setdefault(floor, set()).update(delta.get(name) or [])
            self.folded += 1

    def layer(self, name: str, floor: int) -> set[int]:
        return self.cells[name].get(floor, set())

    def evidence(self, floor: int) -> set[int]:
        """The cells a map unfogs on ``floor``."""
        return (
            self.layer("floor_cells", floor) | self.layer("wall_cells", floor)
            | self.layer("nav_wall_cells", floor) | self.layer("free_cells", floor)
            | set(self.semantic.get(floor, {}))
        )


def survey_png(
    survey: Survey,
    grids: list[dict],
    floor: int,
    window: tuple[int, int, int, int],
    height_px: int,
) -> tuple[bytes, mapshot.MapLegend]:
    """One floor as the survey stands, at ``window``, with no trail or body, and its legend."""
    return mapshot.render(
        grid=grids[floor],
        floor_index=floor,
        semantic=dict(survey.semantic.get(floor, {})),
        wall_cells=survey.layer("wall_cells", floor),
        floor_cells=survey.layer("floor_cells", floor),
        free_cells=survey.layer("free_cells", floor),
        contact_cells=survey.layer("contact_cells", floor),
        surveyed=survey.evidence(floor),
        palette=[object_category.class_rgb(name) for name in sim.SEMANTIC_CLASSES],
        width_px=round(height_px * window[2] / window[3]),
        window=window,
    )


#: One map worker's episode: its deltas, its floors' grids, and the survey it last folded.
_painter: dict = {}


def _start_painter(episode_id: str, dataset: str, house: str, body: str) -> None:
    """Load one episode into a map worker."""
    deltas = visual_memory.deltas(episode_dir(episode_id))
    _painter.update(
        deltas=deltas, grids=world.live_map_grids(dataset, house, body), survey=Survey(deltas)
    )


def _paint(
    floor: int, sequence: int, window: tuple[int, int, int, int], height_px: int
) -> tuple[bytes, mapshot.MapLegend]:
    """`survey_png` in a map worker, folded to ``sequence``."""
    survey: Survey = _painter["survey"]
    if survey.folded and survey.deltas[survey.folded - 1]["sequence"] > sequence:
        survey = _painter["survey"] = Survey(_painter["deltas"])
    survey.fold(sequence)
    return survey_png(survey, _painter["grids"], floor, window, height_px)


def draw_map(
    base: tuple[Image.Image, mapshot.MapLegend],
    trail: list[list[float]],
    pose: list[float],
    heading: float,
    height_px: int,
    colours: list[str] | None = None,
    stops: list[tuple[list[float], int, bool]] | None = None,
) -> Image.Image:
    """A `survey_png` floor, decoded, with the trail, the stops and the body drawn over it, at
    ``height_px``."""
    survey, legend = base
    # The trail goes on its own layer so a faded subtask's red lets the floor through.
    layer = Image.new("RGBA", survey.size, (0, 0, 0, 0))
    mapshot.draw_route(
        ImageDraw.Draw(layer), legend.scale, legend.min_x, legend.min_z, legend.voxel_m,
        trail, None, heading, colours=colours, trail_px=TRAIL_PX,
    )
    image = Image.alpha_composite(survey.convert("RGBA"), layer).convert("RGB")
    draw = ImageDraw.Draw(image)
    if stops:
        mapshot.draw_stops(
            draw, legend.scale, legend.min_x, legend.min_z, legend.voxel_m, stops,
            ImageFont.load_default(size=9),
        )
    mapshot.draw_route(
        draw, legend.scale, legend.min_x, legend.min_z, legend.voxel_m, None, pose, heading,
    )
    if image.height == height_px:
        return image
    return image.resize((round(image.width * height_px / image.height), height_px), Image.LANCZOS)


def camera_row(frames: dict[str, bytes], height_px: int) -> Image.Image:
    """The `CAMERAS` JPEGs in ``frames`` side by side at ``height_px``, each at its own aspect,
    blank and 4:3 where absent."""
    images = [
        Image.open(io.BytesIO(frames[name])).convert("RGB") if frames.get(name) else None
        for name in CAMERAS
    ]
    widths = [
        round(height_px * (image.width / image.height if image else 4 / 3)) for image in images
    ]
    row = Image.new("RGB", (sum(widths), height_px), mapshot.LEGEND_BG_RGB)
    for left, width, image in zip(itertools.accumulate([0, *widths]), widths, images):
        if image is not None:
            row.paste(image.resize((width, height_px)), (left, 0))
    return row


def archived_cameras(where: Path, sequence: int, height_px: int, cache: dict) -> Image.Image:
    """The newest archived `CAMERAS` frames at or before ``sequence``, from a capture that kept
    them all."""
    held = next((
        seq for seq in range(sequence, 0, -1)
        if all(visual_memory.frame(where, seq, name) for name in CAMERAS)
    ), 0)
    if held not in cache:
        cache.clear()
        cache[held] = camera_row(
            {name: visual_memory.frame(where, held, name) for name in CAMERAS} if held else {},
            height_px,
        )
    return cache[held]


def along(route: list[list[float]], spacing_m: float) -> list[tuple[list[float], float, float]]:
    """Points every ``spacing_m`` of arc along ``route`` and its end, each with its travel
    heading and arc length. The spacing carries across corners."""
    out: list[tuple[list[float], float, float]] = []
    arc, target = 0.0, spacing_m
    legs = [(a, b, math.dist(a, b)) for a, b in itertools.pairwise(route)]
    legs = [leg for leg in legs if leg[2] >= 1e-6]
    for index, (start, end, length) in enumerate(legs):
        heading = math.atan2(end[0] - start[0], end[2] - start[2])
        while target < arc + length:
            share = (target - arc) / length
            out.append(([a + (b - a) * share for a, b in zip(start, end)], heading, target))
            target += spacing_m
        arc += length
        if index == len(legs) - 1:
            out.append((list(end), heading, arc))
    return out


def arc_of(route: list[list[float]], point: list[float]) -> float:
    """The arc length along ``route`` of its nearest point to ``point``."""
    best, best_arc, arc = math.inf, 0.0, 0.0
    for start, end in itertools.pairwise(route):
        length = math.dist(start, end)
        share = 0.0
        if length >= 1e-6:
            share = sum((p - a) * (b - a) for p, a, b in zip(point, start, end)) / length**2
            share = min(1.0, max(0.0, share))
        nearest = [a + (b - a) * share for a, b in zip(start, end)]
        if math.dist(nearest, point) < best:
            best, best_arc = math.dist(nearest, point), arc + length * share
        arc += length
    return best_arc


def turning(start: float, end: float, step_rad: float) -> list[float]:
    """Headings from ``start`` to ``end`` the short way, ``step_rad`` apart, ending on ``end``."""
    turn = (end - start + math.pi) % (2.0 * math.pi) - math.pi
    count = math.ceil(abs(turn) / step_rad)
    return [start + turn * index / count for index in range(1, count + 1)]


def compose(
    caption: str, map_image: Image.Image, camera_row: Image.Image, font: ImageFont.ImageFont
) -> Image.Image:
    """The caption band over the map and the cameras in one row."""
    width = map_image.width + camera_row.width
    height = CAPTION_PX + max(map_image.height, camera_row.height)
    # yuv420p video samples chroma per 2x2 block, so both sides round up to even.
    width, height = width + width % 2, height + height % 2
    out = Image.new("RGB", (width, height), mapshot.LEGEND_BG_RGB)
    out.paste(map_image, (0, CAPTION_PX))
    out.paste(camera_row, (map_image.width, CAPTION_PX))
    ImageDraw.Draw(out).text((6, 4), caption, fill=mapshot.LEGEND_TEXT_RGB, font=font)
    return out


def encode(
    state: EpisodeState,
    tape: replay.Replay,
    *,
    scene: sim.Scene | None = None,
    frame_ms: int | None = None,
    row_px: int = DEFAULT_ROW_PX,
    progress: Callable[[int, int], None] | None = None,
) -> bytes:
    """``tape`` as MP4 bytes, or empty where no step carries a pose.

    ``scene`` is ``state``'s house open in habitat-sim. Given, walks and turns play through
    at `WALK_M_S` and `TURN_DEG_S` and every frame renders its own cameras; absent, one frame
    per step reads archived looks.
    ``frame_ms`` defaults to `DEFAULT_FRAME_MS` with a scene and `STEP_FRAME_MS` without one.
    ``progress`` receives the frames drawn and the frames planned after every frame.
    """
    if frame_ms is None:
        frame_ms = STEP_FRAME_MS if scene is None else DEFAULT_FRAME_MS
    planned = shots(state, tape, frame_ms=frame_ms if scene is not None else None)
    if not planned:
        return b""
    where = episode_dir(tape.episode_id)
    deltas = visual_memory.deltas(where)
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    survey = Survey(deltas)
    survey.fold(max((one["sequence"] for one in deltas), default=0))
    windows = {
        floor: mapshot.survey_window(
            grids[floor], survey.evidence(floor), None, mapshot.SURVEY_MARGIN_M,
        )
        for floor in range(len(grids))
    }
    font = ImageFont.load_default(size=13)
    cache: dict = {}
    floors = [sim.floor_for(grids, shot.pose[1]) for shot in planned]
    with tempfile.TemporaryDirectory() as scratch:
        target = Path(scratch) / "replay.mp4"
        writer = None
        with ProcessPoolExecutor(
            MAP_WORKERS,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_start_painter,
            initargs=(tape.episode_id, state.dataset, state.house, state.body),
        ) as pool:
            painting = {
                key: pool.submit(_paint, *key, windows[key[0]], row_px)
                for key in dict.fromkeys(zip(floors, (shot.sequence for shot in planned)))
            }
            for drawn, (floor, shot) in enumerate(zip(floors, planned), start=1):
                if (floor, shot.sequence) in painting:
                    png, legend = painting.pop((floor, shot.sequence)).result()
                    base = (Image.open(io.BytesIO(png)).convert("RGB"), legend)
                image = frame(scene, where, shot, floor, grids, base, row_px, font, cache)
                if writer is None:
                    writer = imageio_ffmpeg.write_frames(
                        str(target), image.size, fps=1000.0 / frame_ms, quality=VIDEO_QUALITY,
                        macro_block_size=1,
                        output_params=["-preset", VIDEO_PRESET, "-movflags", "+faststart"],
                    )
                    writer.send(None)
                writer.send(image.tobytes())
                if progress is not None:
                    progress(drawn, len(planned))
        for _ in range(math.ceil(FINAL_HOLD_MS / frame_ms)):
            writer.send(image.tobytes())
        writer.close()
        return target.read_bytes()


def frame(
    scene: sim.Scene | None,
    where: Path,
    shot: Shot,
    floor: int,
    grids: list[dict],
    base: tuple[Image.Image, mapshot.MapLegend],
    row_px: int,
    font: ImageFont.ImageFont,
    cache: dict,
) -> Image.Image:
    """One video frame: ``shot`` over its painted ``base`` beside its cameras."""
    if scene is None:
        row = archived_cameras(where, shot.sequence, row_px, cache)
    else:
        row = camera_row(scene.sensor_frames(shot.pose, sim_package.coeffs_of(shot.heading)), row_px)
    kept = [index for index, one in enumerate(shot.trail) if sim.floor_for(grids, one[1]) == floor]
    trail = [shot.trail[index] for index in kept]
    colours = [shot.colours[index] for index in kept] if shot.colours else None
    stops = [
        (list(pose), number, succeeded) for pose, number, succeeded in shot.stops
        if sim.floor_for(grids, pose[1]) == floor
    ]
    drawn = draw_map(base, trail, shot.pose, shot.heading, row_px, colours, stops)
    caption = shot.caption if scene is None else f"{shot.caption}  ({SPEEDUP}x speed)"
    return compose(caption, drawn, row, font)


def shots(state: EpisodeState, tape: replay.Replay, *, frame_ms: int | None) -> list[Shot]:
    """Every video frame of one live episode, planned in replay order.

    ``frame_ms`` given, each walked route and turn adds a frame every ``frame_ms`` of motion at
    `WALK_M_S` and `TURN_DEG_S`; absent, a step draws one frame. A chained episode adds the
    holds the module docstring names, `TITLE_MS` long, or one frame each without ``frame_ms``.
    """
    sampled = frame_ms is not None
    hold = max(1, math.ceil(TITLE_MS / frame_ms)) if frame_ms else 1
    chain = _Chain(state)
    spacing_m = WALK_M_S * (frame_ms or 0) / 1000.0
    step_rad = math.radians(TURN_DEG_S) * (frame_ms or 0) / 1000.0
    captures = {one["sequence"]: one for one in visual_memory.deltas(episode_dir(tape.episode_id))}
    out: list[Shot] = []
    trail: list[list[float]] = []
    pose: list[float] | None = None
    heading = sim_package.heading_of(list(state.live.rotation or [])) or 0.0

    def emit(caption: str, sequence: int, repeat: int = 0) -> None:
        if pose is None:
            return
        shot = Shot(
            caption, sequence, list(pose), heading, list(trail),
            chain.colours(len(trail)), chain.stops(),
        )
        if not repeat and out and out[-1][1:] == shot[1:]:
            return
        out.extend([shot] * max(repeat, 1))

    def turn_to(caption: str, target: float, sequence: int) -> None:
        nonlocal heading
        if not sampled:
            heading = target
            return
        for one in turning(heading, target, step_rad):
            heading = one
            emit(caption, sequence)

    last = len(tape.steps) - 1
    before = 0
    walked: list[list[float]] = []
    for step in tape.steps:
        caption = chain.prefix(step.subtask) + f"step {step.step}/{last}  {step.action or 'start'}"
        cards = chain.enter(step.subtask, trail)
        if pose is not None:
            for card in cards:
                emit(card, before, hold)
            cards = []
        route = ([pose] if pose is not None else []) + [list(one) for one in step.poses]
        if sampled and len(route) > 1:
            passed = before
            reached = [
                (arc_of(route, captures[seq]["position"]), seq)
                for seq in range(before + 1, step.capture + 1)
                if len((captures.get(seq) or {}).get("position") or []) >= 3
            ]
            corners = [0.0]
            for start, end in itertools.pairwise(route):
                corners.append(corners[-1] + math.dist(start, end))
            for point, travel, arc in along(route, spacing_m):
                passed = max([passed, *(seq for at, seq in reached if at <= arc)])
                turn_to(caption, travel, passed)
                pose = point
                trail = [*walked, *(one for one, at in zip(route, corners) if at < arc), point]
                emit(caption, passed)
        walked.extend(step.poses)
        chain.walk(step.subtask, len(walked))
        trail = list(walked)
        if step.pose is not None:
            pose = list(step.pose)
        # The opening step's cards wait for the spawn pose the step itself carries.
        for card in cards:
            emit(card, step.capture, hold)
        if step.heading is not None:
            turn_to(caption, step.heading, before)
        emit(caption, step.capture)
        before = max(before, step.capture)
    for card in chain.enter(len(state.subtasks), trail):
        emit(card, before, hold)
    return out


class _Chain:
    """A chained episode's subtasks as `shots` meets them: captions, cards, colours and stops.

    Every method is inert on a single-task episode.
    """

    def __init__(self, state: EpisodeState) -> None:
        self.subtasks = state.subtasks
        self.played = [
            index for index, subtask in enumerate(self.subtasks)
            if not subtask.unplayed
        ]
        self.current: int | None = None
        self.by_pose: list[int] = []
        self.closed: list[tuple[tuple[float, ...], int, bool]] = []

    def _label(self, index: int) -> str:
        position = self.played.index(index) + 1 if index in self.played else 0
        number = f"{position}/{len(self.played)}" if position else "-"
        return f"{number} · {self.subtasks[index].mission.instruction}"

    def prefix(self, subtask: int | None) -> str:
        return f"{self._label(subtask)}  " if subtask is not None and self.subtasks else ""

    def enter(self, subtask: int | None, trail: list[list[float]]) -> list[str]:
        """The cards opening ``subtask``: every skipped one before it, then its own title.

        Entering past the last subtask closes the final one and returns the trailing skips.
        """
        if subtask is None or not self.subtasks or subtask == self.current:
            return []
        if self.current is not None and trail:
            score = self.subtasks[self.current].navigation_metrics
            self.closed.append((
                tuple(trail[-1]),
                self.played.index(self.current) + 1,
                bool(score and score.sr == 1.0),
            ))
        begin = 0 if self.current is None else self.current + 1
        cards = []
        for index in range(begin, min(subtask, len(self.subtasks))):
            reason = self.subtasks[index].skipped
            if reason is not None:
                cards.append(f"{self._label(index)}  skipped: {SKIPPED[reason]}")
        if subtask < len(self.subtasks):
            cards.append(f"{self._label(subtask)}  begins")
        self.current = subtask
        return cards

    def walk(self, subtask: int | None, length: int) -> None:
        """Record ``subtask`` behind every trail pose up to ``length``."""
        if subtask is not None and self.subtasks:
            self.by_pose.extend([subtask] * (length - len(self.by_pose)))

    def colours(self, length: int) -> list[str] | None:
        """Each trail pose's colour, `trail_colour` of the subtask that walked it."""
        if not self.subtasks:
            return None
        owners = self.by_pose[:length] + [self.current or 0] * (length - len(self.by_pose))
        return [trail_colour(owner, owners[0], owners[-1]) for owner in owners] if owners else []

    def stops(self) -> tuple[tuple[tuple[float, ...], int, bool], ...]:
        return tuple(self.closed)


def trail_colour(index: int, first: int, last: int) -> str:
    """Subtask ``index``'s trail colour, ``#rrggbbaa`` in the walker's red: the subtask in play,
    ``last``, at `TRAIL_LAST_ALPHA` and each earlier one fainter by how far back it is, the
    first, ``first``, at `TRAIL_FIRST_ALPHA`; the dashboard map's ``subtaskColour``."""
    share = (index - first) / (last - first) if last > first else 1.0
    alpha = TRAIL_FIRST_ALPHA + (TRAIL_LAST_ALPHA - TRAIL_FIRST_ALPHA) * share
    red, green, blue = mapshot.TRAIL_RGB
    return f"#{red:02x}{green:02x}{blue:02x}{round(alpha * 255):02x}"


#: A skipped subtask's card text, by `Subtask.skipped`.
SKIPPED = {
    "other_floor": "goal on another floor",
    "unreachable": "no route to the goal",
}

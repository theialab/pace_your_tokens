"""The floor image, plan, crop and goal footprints a clip's map panel draws.

The captures a run took vote into the floor's 4 cm cells (wall, floor, object), drawn as a
light floor with every wall or object cell in one grey, over the faint plan of every run's
surveyed floor. The goals' footprints come from the HM3D semantic mesh.
"""

from __future__ import annotations

import io
import json
import struct
from pathlib import Path

import numpy as np
from matplotlib.colors import to_rgb
from PIL import Image, ImageDraw
from scipy import ndimage

from agent.mapping import projection
from agent.sim import assets

import records

#: The paper's agent route colour.
TRAIL = "#eb3c14"
DATASET = "HM3D-Live"
FLOOR_RGB = (232, 233, 236)
#: Walls and objects, whatever their class.
OBSTACLE_RGB = (158, 160, 165)
#: The map's pixels per 4 cm cell.
UPSAMPLE = 3
#: Closing iterations over the voted cells, in 4 cm cells, and the fewest votes an object cell
#: needs to read as an obstacle.
CLOSE, MIN_OBJECT_VOTES = 3, 3
#: The start ring's diameter in points on a card, and its stroke against its diameter.
MARKER_PT = (3, 1.8)
RING_WIDTH = .28
#: The star of a target the run answered: the paper's ``medalgold``.
FOUND_GOAL = (242 / 255, 199 / 255, 68 / 255)
#: The distance of a shared target's stars from its centre, against their size.
STAR_STEP = .42
#: Corner-cutting passes over a trajectory's recorded poses.
SMOOTHING = 3
#: The start ring and unsolved targets' stars: the paper palette's ``ink``.
INK = (64 / 255, 67 / 255, 74 / 255)
#: The share of the largest explored region a separate region needs to widen the crop.
MIN_PART = .05
#: Line width in points and opacity at the start and end of the trail, the start ring's size and the
#: target star's size against the base marker.
TEASER_LINE_PT, TEASER_OPACITY = 1.1, (.15, 1.0)
TEASER_START_SCALE = 1.8
STAR_SCALE = 3.4
#: The strength of the faint floor plan under a card's own map, against full tone.
PLAN_TONE = .2


def background(
    grid: dict, ids: list[str], floor: int, tasks: int
) -> tuple[np.ndarray, np.ndarray]:
    """The floor image the runs' captures through their first ``tasks`` subtasks vote for,
    at `UPSAMPLE` pixels per cell, and its surveyed-space mask in cells."""
    gw, gh = grid["gw"], grid["gh"]
    # Bins: 0 wall, 1 floor, 2 any object class.
    votes = np.zeros((gh, gw, 3), np.int32)
    for episode_id in ids:
        last = records.load(episode_id).subtasks[tasks - 1].end.capture
        for path in (records.episode_dir(episode_id) / "dashboard" / "captures").glob("*.json"):
            if not path.stem.isdigit() or int(path.stem) > last:
                continue
            capture = json.loads(path.read_text())
            if capture.get("floor_index") not in (None, floor) or "cells" not in capture:
                continue
            cells = np.asarray(capture["cells"])
            np.add.at(votes, (cells // gw, cells % gw, np.minimum(capture["classes"], 2)), 1)
    return vote_image(votes)


def vote_image(votes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The floor image ``votes``, wall, floor and object counts per cell, stand for, at
    `UPSAMPLE` pixels per cell, and its surveyed-space mask in cells."""
    space = ndimage.binary_fill_holes(
        ndimage.binary_closing(votes.sum(2) > 0, iterations=CLOSE)
    )
    obstacle = (votes[:, :, 2] >= MIN_OBJECT_VOTES) | (votes[:, :, 0] > votes[:, :, 1])
    # Upsampled, softened masks draw smooth edges instead of 4 cm blocks.
    floor_a = soft(space)[..., None]
    obstacle_a = soft(space & obstacle)[..., None]
    image = np.ones(3) * (1 - floor_a) + np.array(FLOOR_RGB) / 255 * floor_a
    image = image * (1 - obstacle_a) + np.array(OBSTACLE_RGB) / 255 * obstacle_a
    return image, space



def floor_plan(grid: dict, episode_ids: list[str], floor: int,
               tasks: int) -> tuple[np.ndarray, np.ndarray]:
    """The floor every run in ``episode_ids`` that reached ``tasks`` subtasks surveyed: its image
    at `PLAN_TONE` and its surveyed-space mask in cells."""
    reached = [one for one in sorted(set(episode_ids)) if sum(
        subtask.end is not None for subtask in records.load(one).subtasks) >= tasks]
    image, space = background(grid, reached, floor, tasks)
    return 1 - PLAN_TONE * (1 - image), space


def over_plan(image: np.ndarray, space: np.ndarray,
              plan: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    """``image`` with its surveyed ``space`` laid over the faint ``plan`` image."""
    alpha = soft(space)[..., None]
    return image * alpha + plan[0] * (1 - alpha)




def soft(mask: np.ndarray) -> np.ndarray:
    """``mask`` upsampled by `UPSAMPLE` as an alpha with smooth edges."""
    upsampled = ndimage.zoom(mask.astype(float), UPSAMPLE, order=1)
    return np.clip((ndimage.gaussian_filter(upsampled, UPSAMPLE / 3) - .35) * 4, 0, 1)



GLTF_TYPES = {5126: np.float32, 5121: np.uint8, 5123: np.uint16, 5125: np.uint32}
GLTF_WIDTHS = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def semantic_triangles(house: str, semantic_ids: set[int]) -> dict[int, np.ndarray]:
    """The triangles of the HM3D semantic mesh whose texture carries each of
    ``semantic_ids``' instance colours, as habitat-frame vertices, shape ``(n, 3, 3)``.

    Each triangle reads the texel under its centroid's texture coordinate. The mesh is Z-up;
    habitat's frame is ``(x, z, -y)`` of it.
    """
    paths = assets.scene_paths(house)
    colours = {}
    for line in Path(paths["semantic_txt"]).read_text().splitlines()[1:]:
        index, hex_rgb = line.split(",")[:2]
        if int(index) in semantic_ids:
            colours[int(index)] = [int(hex_rgb[at:at + 2], 16) for at in (0, 2, 4)]
    blob = Path(paths["semantic_glb"]).read_bytes()
    size = struct.unpack_from("<I", blob, 12)[0]
    gltf = json.loads(blob[20:20 + size])
    binary = blob[28 + size:]

    def accessor(index: int) -> np.ndarray:
        spec = gltf["accessors"][index]
        view = gltf["bufferViews"][spec["bufferView"]]
        dtype = np.dtype(GLTF_TYPES[spec["componentType"]])
        width = GLTF_WIDTHS[spec["type"]] * dtype.itemsize
        stride = view.get("byteStride") or width
        start = view.get("byteOffset", 0) + spec.get("byteOffset", 0)
        raw = np.frombuffer(binary, np.uint8, stride * (spec["count"] - 1) + width, start)
        rows = np.lib.stride_tricks.as_strided(raw, (spec["count"], width), (stride, 1))
        return rows.copy().view(dtype).reshape(spec["count"], -1)

    textures: dict[int, np.ndarray] = {}
    ids = list(colours)
    wanted = np.array([colours[one] for one in ids])
    found: dict[int, list[np.ndarray]] = {one: [] for one in ids}
    for mesh in gltf["meshes"]:
        for primitive in mesh["primitives"]:
            material = gltf["materials"][primitive["material"]]["pbrMetallicRoughness"]
            source = gltf["textures"][material["baseColorTexture"]["index"]]["source"]
            if source not in textures:
                view = gltf["bufferViews"][gltf["images"][source]["bufferView"]]
                start = view.get("byteOffset", 0)
                png = binary[start:start + view["byteLength"]]
                textures[source] = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
            texture = textures[source]
            faces = accessor(primitive["indices"]).reshape(-1, 3)
            uv = accessor(primitive["attributes"]["TEXCOORD_0"])[faces].mean(1) % 1
            texel = texture[
                (uv[:, 1] * texture.shape[0]).astype(int).clip(0, texture.shape[0] - 1),
                (uv[:, 0] * texture.shape[1]).astype(int).clip(0, texture.shape[1] - 1),
            ].astype(int)
            match = (texel[:, None, :] == wanted[None]).all(2)
            if match.any():
                positions = accessor(primitive["attributes"]["POSITION"])
                for column in np.flatnonzero(match.any(0)):
                    found[ids[column]].append(positions[faces[match[:, column]]])
    return {
        one: np.stack([mesh[..., 0], mesh[..., 2], -mesh[..., 1]], axis=-1)
        for one, parts in found.items() if parts for mesh in [np.concatenate(parts)]
    }



def target_masks(
    house: str, played, tasks: int, grid: dict
) -> tuple[dict[int, np.ndarray], list[list[int]]]:
    """Each target object of the first ``tasks`` subtasks by semantic id, as upsampled floor
    pixels, and each subtask's accepted target ids."""
    accepted = [
        [int(target.node_id.rsplit("_", 1)[1])
         for target in (subtask.mission.goal.targets or []) + (subtask.mission.goal.also_accepted or [])]
        if subtask.mission.goal else []
        for subtask in played.subtasks[:tasks]
    ]
    masks = {}
    for semantic_id, triangles in semantic_triangles(
            house, {one for ids in accepted for one in ids}).items():
        # Each triangle covers the map cells `projection.cell_index` gives its points, as the
        # semantic map bins what the sensors see; cells draw at `UPSAMPLE` pixels each.
        canvas = Image.new("L", (grid["gw"], grid["gh"]))
        pen = ImageDraw.Draw(canvas)
        for triangle in triangles:
            cells = projection.cell_index(grid, triangle[:, 0], triangle[:, 2])
            corners = [(int(cell) % grid["gw"], int(cell) // grid["gw"]) for cell in cells
                       if cell >= 0]
            if len(corners) >= 2:
                pen.polygon(corners, fill=255, outline=255)
        cells = np.asarray(canvas) > 0
        masks[semantic_id] = cells.repeat(UPSAMPLE, 0).repeat(UPSAMPLE, 1)
    return masks, accepted



def faded(colour: str, weight: float | np.ndarray) -> np.ndarray:
    """``colour`` blended towards the floor, opaque, as though drawn at opacity ``weight``."""
    return np.array(FLOOR_RGB) / 255 * (1 - weight) + np.array(to_rgb(colour)) * weight


def smooth(points: np.ndarray) -> np.ndarray:
    """``points`` with its corners cut `SMOOTHING` times by Chaikin's quarter rule, its ends
    kept."""
    for _ in range(SMOOTHING):
        if len(points) < 3:
            break
        cut = np.empty((2 * (len(points) - 1), 2))
        cut[0::2] = .75 * points[:-1] + .25 * points[1:]
        cut[1::2] = .25 * points[:-1] + .75 * points[1:]
        points = np.vstack([points[:1], cut, points[-1:]])
    return points


def crop(space: np.ndarray, targets: np.ndarray) -> tuple[float, float, float, float]:
    """The cell bounds, left, right, top and bottom, around the surveyed ``space`` and the
    upsampled ``targets``."""
    # Patches seen apart from the house, through a window or a door, fall outside the crop.
    parts, count = ndimage.label(space)
    sizes = ndimage.sum(space, parts, range(1, count + 1))
    main = np.isin(parts, 1 + np.flatnonzero(sizes >= MIN_PART * sizes.max()))
    space_rows, space_cols = np.nonzero(main)
    target_rows, target_cols = np.nonzero(targets)
    rows_in = np.concatenate([space_rows, target_rows / UPSAMPLE])
    cols_in = np.concatenate([space_cols, target_cols / UPSAMPLE])
    return cols_in.min() - 4, cols_in.max() + 4, rows_in.min() - 4, rows_in.max() + 4


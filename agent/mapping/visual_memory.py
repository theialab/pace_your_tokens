"""Keep each capture beside the episode as visual memory, so a replay opens the walk's own map.

A live episode's frames and per-cell evidence were process-local: the survey kept the winning
class per cell and nothing kept how it got there, so a replay could only draw the final survey
under a fog swept by the trail. A step early in the episode showed classes later captures had
settled.

Each capture writes two things under the episode's ``dashboard/captures/``:

- ``<sequence>.json`` -- the `agent.mapping.wire.CaptureDelta` for that capture, the same
  value the live stream sends. Folding every delta up to a step's capture count rebuilds the
  survey as that step left it.
- ``<sequence>.colour.jpg``, ``.depth.jpg`` -- the two sensor frames, where the capture
  rendered them. A walk's own captures along a route keep the colour frame alone.
- ``<sequence>.view.json`` -- beside rendered frames, the sensor's pose and field of view and
  each rendered instance's frame box, by which `reveal` picks the frame showing a target.

The deltas are small: a capture touches a few thousand cell indices, and one episode's whole
set reaches a page in one read.

A map QA turn's picture is also kept byte-for-byte under ``dashboard/model_maps/``. The
debugging page reads that PNG rather than redrawing the survey.

An image task's goal picture is kept under ``dashboard/goal_images/<subtask>.jpg`` as the playing
model receives it; `agent.state.Subtask.goal_image` names it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from pydantic import BaseModel, Field

from agent.mapping import projection, wire
from agent.state import EpisodeState, Subtask, dashboard_dir, write_atomic

#: The two frames a capture renders, by the name each is stored and served under.
FRAME_NAMES = ("colour", "depth")


def model_maps_dir(path: Path) -> Path:
    """The directory holding exact map images sent to the playing model."""
    return dashboard_dir(path) / "model_maps"


def keep_model_map(path: Path, step: int, action: str, image: bytes) -> None:
    """Atomically store one model-facing map once its turn is built."""
    where = model_maps_dir(path)
    where.mkdir(parents=True, exist_ok=True)
    target = where / f"{step:06d}.{action}.png"
    temporary = target.with_suffix(".png.part")
    temporary.write_bytes(image)
    temporary.replace(target)


def model_maps(path: Path) -> list[tuple[int, str, bytes]]:
    """Every exact model-facing map, in episode-step order."""
    where = model_maps_dir(path)
    if not where.is_dir():
        return []
    out = []
    for file in sorted(where.glob("*.png")):
        step, separator, action = file.stem.partition(".")
        if not separator or not step.isdigit():
            continue
        out.append((int(step), action, file.read_bytes()))
    return out


def keep_goal_image(path: Path, subtask: int, image: bytes) -> str:
    """Atomically store subtask ``subtask``'s goal picture; return the path
    `agent.state.Subtask.goal_image` records."""
    relative = f"goal_images/{subtask}.jpg"
    target = dashboard_dir(path) / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".jpg.part")
    temporary.write_bytes(image)
    temporary.replace(target)
    return relative


def goal_image(path: Path, subtask: Subtask) -> bytes:
    """``subtask``'s stored goal picture, or empty where it keeps none."""
    if not subtask.goal_image:
        return b""
    file = dashboard_dir(path) / subtask.goal_image
    return file.read_bytes() if file.is_file() else b""


def captures_dir(path: Path) -> Path:
    """The directory holding one episode's captures, created where it is absent."""
    out = dashboard_dir(path) / "captures"
    out.mkdir(parents=True, exist_ok=True)
    return out


def keep(
    path: Path,
    sequence: int,
    capture: projection.Capture,
    state: EpisodeState,
    grid: dict[str, float | int],
    frames: dict[str, bytes] | None = None,
    resegmented: bool = False,
) -> None:
    """Write one capture's cells, and its frames where it rendered any.

    ``sequence`` is `agent.state.LiveState.captures` after the fold, so the numbers
    run from 1 and a step's own count names every capture up to and including its own. A
    ``resegmented`` capture also writes its floor's area partition as the fold left it.
    """
    where = captures_dir(path)
    delta = wire.capture_delta(capture, state, grid)
    if resegmented:
        delta.areas = list(state.live.areas.get(capture.floor_index) or [])
    write_atomic(where / f"{sequence}.json", json.dumps(delta.model_dump(), separators=(",", ":")))
    for name in FRAME_NAMES:
        _write_frame(where, sequence, name, (frames or {}).get(name) or b"")
    if (frames or {}).get("colour") and capture.eye:
        view = CaptureView(
            eye=capture.eye,
            rotation=capture.rotation,
            hfov_deg=delta.hfov_deg or 0.0,
            boxes={seen.node_id: seen.box for seen in capture.instances if seen.box},
        )
        write_atomic(where / f"{sequence}.view.json", view.model_dump_json())


def _write_frame(where: Path, sequence: int, name: str, raw: bytes) -> None:
    """Atomically write one capture's ``name`` frame, where it rendered one."""
    if not raw:
        return
    file = where / f"{sequence}.{name}.jpg"
    temporary = file.with_suffix(".jpg.part")
    temporary.write_bytes(raw)
    temporary.replace(file)


def deltas(path: Path) -> list[dict]:
    """Every capture's cells, in the order they were taken.

    Each entry carries its own ``sequence`` beside the delta's fields, so a caller folds them
    forward and stops at the count a step recorded.
    """
    where = dashboard_dir(path) / "captures"
    if not where.is_dir():
        return []
    out = []
    kept = (file for file in where.glob("*.json") if file.stem.isdigit())
    for file in sorted(kept, key=lambda one: int(one.stem)):
        try:
            value = json.loads(file.read_text())
        except ValueError:  # a half-written capture is skipped, not fatal
            continue
        value["sequence"] = int(file.stem)
        out.append(value)
    return out


class CaptureView(BaseModel):
    """Where one rendered capture's camera stood, and the frame box of each instance in it."""

    eye: list[float] = Field(description="The depth sensor's world position, ``[x, y, z]``.")
    rotation: list[list[float]] = Field(
        description="The depth sensor's 3 x 3 world-from-camera rotation, by row."
    )
    hfov_deg: float = Field(description="The rig's horizontal field of view.")
    boxes: dict[str, list[int]] = Field(
        default_factory=dict,
        description=(
            "Node id to ``[left, top, right, bottom]`` pixels of the full sensor frame"
            " the detector read, before the stored frame shrinks."
        ),
    )
    frame_only: bool = Field(
        default=False,
        description="Whether the capture ran no perception and kept no cells.",
    )
    floor_index: int | None = Field(
        default=None,
        description="The floor a frame-only capture stood on, which no delta records.",
    )



def view(path: Path, sequence: int) -> CaptureView | None:
    """One rendered capture's `CaptureView`, or None where it kept none."""
    file = dashboard_dir(path) / "captures" / f"{sequence}.view.json"
    if not file.is_file():
        return None
    try:
        return CaptureView.model_validate_json(file.read_text())
    except ValueError:
        return None


def frame(path: Path, sequence: int, name: str) -> bytes:
    """One stored sensor frame, or empty where that capture rendered none."""
    file = dashboard_dir(path) / "captures" / f"{sequence}.{name}.jpg"
    return file.read_bytes() if file.is_file() else b""


def delta(path: Path, sequence: int) -> dict | None:
    """One capture's cells as `keep` wrote them, or None where it kept none."""
    file = dashboard_dir(path) / "captures" / f"{sequence}.json"
    if not file.is_file():
        return None
    try:
        return json.loads(file.read_text())
    except ValueError:  # a half-written capture reads as none
        return None


def view_cells(path: Path, captures: int, floor_index: int, heading: float) -> set[int]:
    """The cells on ``floor_index`` the body sees where it stands, facing ``heading``.

    Of the latest capture and every one before it at the same position, up to count
    ``captures``, the one facing nearest ``heading`` names them. A sweep that ends on a heading
    it already captured takes no new capture there, so the latest one may face elsewhere.
    """
    best: dict | None = None
    gap = math.inf
    standing: list[float] | None = None
    for sequence in range(captures, 0, -1):
        one = delta(path, sequence)
        if one is None:
            continue
        if standing is None:
            standing = one.get("position") or []
        elif (one.get("position") or []) != standing:
            break
        turn = abs(math.remainder(float(one.get("heading") or 0.0) - heading, math.tau))
        if turn < gap:
            best, gap = one, turn
    if best is None or best.get("floor_index") != floor_index:
        return set()
    return {
        cell
        for key in ("cells", "floor_cells", "wall_cells", "nav_wall_cells", "free_cells")
        for cell in best.get(key) or []
    }


def latest_frame(path: Path, captures: int) -> bytes:
    """The colour frame of the latest of ``captures`` captures that rendered one, or empty."""
    for sequence in range(captures, 0, -1):
        found = frame(path, sequence, "colour")
        if found:
            return found
    return b""

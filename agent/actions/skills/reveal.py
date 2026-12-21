"""Declare and run `reveal`: show the player the archived frames of up to four targets.

Each target is one of the shared set, resolved by `agent.episode.points.resolve`, or a
camera pose ``@(x,y) facing=θ``. An object's frame is the archived capture that shows its frame
box largest, the camera nearest it breaking ties. A frontier's, an area's, a link's or a
point's is the capture whose cells reach the target's own and whose view holds the target's
point nearest the image centre, the most cells reached breaking ties. A pose's is the capture
taken nearest it, a 60° turn weighing as a metre.

The frames, whole, unmarked, at most `sim.MODEL_FRAME_PX` on their longer side and each within
its `frame_budget` share of the tool result's byte limit, ride the tool result into the player's conversation after the report: a caption per target, in the
frames' order, then `results.QUESTION`. One behaviour serves every target and every goal kind;
the goal is already in the conversation. `engine.record_reveal` marks each object shown.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import a11
from a11 import status as a11_status
from a11.sdk.llm_tools import runner
from pydantic import BaseModel, Field, model_validator

from agent import engine, sim, types
from agent.actions import turn
from agent.episode import points, queries, results
from agent.mapping import frontier, mapshot, projection, visual_memory
from agent.state import EpisodeState

#: Metres a 60-degree turn weighs as when a pose target picks its nearest capture.
TURN_WEIGHT_M = 1.0 / 60.0


class RevealRequest(BaseModel):
    """The targets to see, and why."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    targets: list[str] = Field(
        min_length=1,
        max_length=4,
        description=(
            "Up to 4, each a target as the system prompt's Points read it, or a camera pose"
            " `@(-2.2,1.3) facing=135`."
        ),
    )
    reason: str = Field(min_length=1, description="What the frames should settle.")

    @model_validator(mode="before")
    @classmethod
    def _lone_target(cls, data: Any) -> Any:
        return types.lone_target(data, "targets")


REVEAL_SCHEMA = a11.ActionSchema(
    name="reveal",
    description=(
        "See the archived camera frame that shows each target best, or the frame taken"
        " nearest a camera pose, each captioned with where the camera stood and faced, and"
        " judge which is better to reach the goal."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{RevealRequest.__module__}.{RevealRequest.__qualname__}",
            typeinfo=RevealRequest,
            required=True,
            unary=True,
            description="The targets to reveal.",
        ),
    },
    outputs={
        "frames": a11.ActionPortSchema(
            name="frames", type="image/jpeg",
            description="One JPEG frame per target that has one, in request order.",
        ),
        "result": a11.ActionPortSchema(
            name="result",
            type="agent.types.Revealed",
            typeinfo=types.Revealed,
            required=True,
            unary=True,
            description="The capture chosen for each target.",
        ),
        "report": a11.ActionPortSchema(
            name="report", type="text/plain", required=True, unary=True,
            description="A caption per target, in the frames' order, then the question.",
        ),
    },
    # Unlike every other action, frames reach the playing model beside the report.
    output_to_json_field={"report": "report", "frames": "frames"},
)


@turn.in_order
async def reveal(action: a11.Action) -> None:
    """Show the player the frame of each target the request names, with the question."""
    request = await action["request"].consume(RevealRequest)
    engine.count_tool_call(request.episode_id, engine.call_key("reveal", request))
    episode_id = request.episode_id
    state = engine.load_state(episode_id)
    try:
        require_frames(state)
    except a11_status.StatusException as refused:
        await action["frames"].close()
        engine.record_refusal(episode_id, "reveal", refused.status.message, request.reason)
        await action.logf("reveal %s: refused: %s", episode_id, refused.status.message)
        raise
    frames, report = show(episode_id, request.targets, request.reason)
    await send(action["frames"], episode_id, frames, report)
    await action.logf(
        "reveal %s: %d of %d shown", episode_id,
        sum(1 for frame in frames.frames if frame.capture), len(frames.frames),
    )
    await action["result"].finalize(frames)
    await action["report"].finalize(report, mimetype="text/plain")


def require_frames(state: EpisodeState) -> None:
    """Refuse an episode whose captures keep no detector frames to reveal."""
    if not queries.verifies(state):
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message="reveal shows detector frames on an agent-graph episode",
        ).to_exception()


def show(episode_id: str, targets: list[str], reason: str) -> tuple[types.Revealed, str]:
    """Choose each target's frame, record the reveal, and return the frames with their captions
    and `results.QUESTION`."""
    state = engine.load_state(episode_id)
    where = engine.episode_dir(episode_id)
    chosen = [choose(state, where, text) for text in targets]
    frames = types.Revealed(
        frames=[frame.model_copy(update={"node": node}) for frame, node in chosen],
    )
    report = results.reveal(frames)
    shown = {node_id: frame.capture for frame, node_id in chosen if node_id and frame.capture}
    engine.record_reveal(
        episode_id, shown, "reveal " + "; ".join(map(results.frame_caption, frames.frames)),
        reason, frames, report,
    )
    return frames, report


async def send(node: a11.AsyncNode, episode_id: str, frames: types.Revealed, report: str) -> None:
    """Put each shown frame on ``node``, within its share beside ``report`` of one tool
    result, and finalise it."""

    where = engine.episode_dir(episode_id)
    share = frame_budget(report, sum(1 for frame in frames.frames if frame.capture))
    try:
        for frame in frames.frames:
            if frame.capture:
                await node.put(
                    mapshot.fit_frame(visual_memory.frame(where, frame.capture, "colour"), max_bytes=share),
                    mimetype="image/jpeg",
                )
    finally:
        await node.finalize()


def frame_budget(report: str, count: int) -> int:
    """Bytes each of ``count`` frames may take beside ``report`` in one tool result.

    The result's limit, `runner.MAX_MODEL_TOOL_OUTPUT_BYTES`, less the report, splits into one
    share more than there are frames, so the spare share covers per-chunk overhead.
    """
    return (runner.MAX_MODEL_TOOL_OUTPUT_BYTES - len(report.encode())) // (count + 1)


def choose(state: EpisodeState, where: Path, text: str) -> tuple[types.RevealedFrame, str]:
    """The frame for one requested target among the kept captures, and the object node id it
    shows, or ""."""
    unseen = "no kept frame shows it"
    pose = points.parse_pose(text)
    if pose is not None:
        capture = _pose_frame(state, where, *pose)
        return framed(state, where, text.strip(), capture, "no frame was taken"), ""
    try:
        target = points.resolve_offered(state, text)
    except a11_status.StatusException as missing:
        return types.RevealedFrame(target=text.strip(), missing=missing.status.message), ""
    if target.kind == "object":
        capture = _object_frame(state, where, target.node_id)
        return framed(state, where, target.ref, capture, unseen, target.point), target.node_id
    capture = _place_frame(state, where, target)
    return framed(state, where, target.ref, capture, unseen, target.point), ""


def framed(
    state: EpisodeState, where: Path, name: str, capture: int | None, missing: str,
    at: list[float] | None = None,
) -> types.RevealedFrame:
    """``capture`` captioned with its camera's point and facing, and its floor distance to
    ``at``, the target's world point, where one is given."""

    view = visual_memory.view(where, capture) if capture else None
    if view is None:
        return types.RevealedFrame(target=name, missing=missing)
    return types.RevealedFrame(
        target=name, capture=capture, point=points.point_text(state, view.eye),
        facing=points.facing(state, projection.heading_of(view.rotation)),
        distance=round(math.hypot(view.eye[0] - at[0], view.eye[2] - at[2]), 1) if at else None,
    )


def _object_frame(state: EpisodeState, where: Path, node_id: str) -> int | None:
    """The archived capture showing ``node_id``'s frame box largest, the nearest camera first
    among equals; None where no kept frame shows it."""

    instance = state.live.instances[node_id]
    seen = set(instance.seen_captures)
    best: tuple[int, float, int] | None = None
    for sequence in range(1, state.live.captures + 1):
        view = visual_memory.view(where, sequence)
        if view is None:
            continue
        box = view.boxes.get(node_id) if sequence in seen else None
        if not box:
            continue
        area = (box[2] - box[0]) * (box[3] - box[1])
        near = math.hypot(view.eye[0] - instance.position[0], view.eye[2] - instance.position[2])
        ranked = (area, -near, sequence)
        if best is None or ranked > best:
            best = ranked
    return None if best is None else best[2]


def _target_cells(state: EpisodeState, grid: dict, target: types.Target) -> set[int]:
    """The cells a capture must reach to show a frontier, an area, a link or a point."""
    if target.kind == "frontier":
        return {
            cell for held in state.live.openings.values() for way_out in held
            if way_out.id == target.opening for cell in way_out.cells
        }
    held = points.areas(state)
    if target.kind == "area" and target.area in held:
        return set(held[target.area].cells)
    if target.kind == "link" and target.area in held and target.other in held:
        seam, across = frontier.seam_cells(
            int(grid["gw"]), held[target.area].cells, held[target.other].cells,
        )
        return set(seam) | set(across)
    centre = points.snap(grid, target.point)
    width, reach = int(grid["gw"]), int(queries.POINT_REACH_M / float(grid["voxel_m"]))
    row, col = divmod(centre, width)
    return {
        (row + down) * width + col + across
        for down in range(-reach, reach + 1) for across in range(-reach, reach + 1)
        if down * down + across * across <= reach * reach and 0 <= col + across < width
    }


def _place_frame(state: EpisodeState, where: Path, target: types.Target) -> int | None:
    """The archived capture reaching ``target``'s cells whose view holds its point nearest the
    image centre, a tenth of the half-diagonal apart counting as level, then the one reaching
    the most cells; None where no kept frame reaches them."""

    grid = points.floor_grid(state)
    cells = _target_cells(state, grid, target)
    if not cells or not target.point:
        return None
    rows, columns = sim.CAMERA_RIGS[state.live.camera_rig].resolution
    floor = state.live.floor_index or 0
    best: tuple[bool, float, int, int] | None = None
    for sequence in range(1, state.live.captures + 1):
        view = visual_memory.view(where, sequence)
        cast = visual_memory.delta(where, sequence) if view is not None else None
        if cast is None or cast.get("floor_index", 0) != floor:
            continue
        seen = set()
        for name in ("cells", "floor_cells", "wall_cells", "nav_wall_cells"):
            seen.update(cast.get(name) or [])
        reached = len(cells & seen)
        if not reached:
            continue
        offset = _centre_offset(view, target.point, columns, rows)
        ranked = (offset is not None, -round(offset or 0.0, 1), reached, sequence)
        if best is None or ranked > best:
            best = ranked
    return None if best is None else best[3]


def _centre_offset(view, point: list[float], columns: int, rows: int) -> float | None:
    """How far ``point`` projects from the frame's centre, as a share of its half-diagonal;
    None where it lies behind the camera or outside the frame."""
    rotation, eye = view.rotation, view.eye
    gap = [point[index] - eye[index] for index in range(3)]
    camera = [sum(rotation[row][index] * gap[row] for row in range(3)) for index in range(3)]
    if camera[2] >= -1e-6:
        return None
    focal = (columns / 2.0) / math.tan(math.radians(view.hfov_deg) / 2.0)
    across = focal * camera[0] / -camera[2]
    down = -focal * camera[1] / -camera[2]
    if abs(across) > columns / 2.0 or abs(down) > rows / 2.0:
        return None
    return math.hypot(across, down) / math.hypot(columns / 2.0, rows / 2.0)


def _pose_frame(
    state: EpisodeState, where: Path, x: float, y: float, facing: float,
) -> int | None:
    """The archived capture taken nearest the pose ``@(x,y) facing=θ``, its turn away weighed by
    `TURN_WEIGHT_M` a degree; None where no capture kept a frame."""

    spot = points.to_world(points.frame(state), x, y)
    best: tuple[float, int] | None = None
    for sequence in range(1, state.live.captures + 1):
        view = visual_memory.view(where, sequence)
        if view is None:
            continue
        turned = abs((points.facing(state, projection.heading_of(view.rotation)) - facing + 180.0) % 360.0
                     - 180.0)
        ranked = (
            math.hypot(view.eye[0] - spot[0], view.eye[2] - spot[2]) + turned * TURN_WEIGHT_M,
            -sequence,
        )
        if best is None or ranked < best:
            best = ranked
    return None if best is None else -best[1]

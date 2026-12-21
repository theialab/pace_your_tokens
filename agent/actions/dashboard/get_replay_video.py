"""Declare and run `get_replay_video`: a live episode's replay as an MP4 video.

The 2D map as the replay left it beside the colour camera, in one row. With
habitat-sim present, walks and turns play in real time in a scene of the render's own and every
frame renders its cameras; without it, one frame per step shows the newest archived look.
`agent.mapping.replay_video` draws it, and `scripts/export_replay_video.py` writes the
same render to a file under the same name.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import Callable

import a11

from agent import types
from agent.records import replay
from agent.records import store
from agent.actions import deadline
from agent.mapping import mapshot
from agent.sim import sim
from agent.state import EpisodeState, load_episode

#: Shortest interval between two progress reports, in seconds.
PROGRESS_S = 1.0

GET_REPLAY_VIDEO_SCHEMA = a11.ActionSchema(
    name="get_replay_video",
    description=(
        "A live episode's replay as an MP4 video: the surveyed floor with the walked trail\n"
        "and the body, beside the colour camera in one row. With habitat-sim,\n"
        "walks and turns play in real time; without it, one frame per step.\n\n"
        "Refused with FAILED_PRECONDITION on an episode with no live record, or where pillow\n"
        "is absent. A dashboard read, not a step."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{types.EpisodeRequest.__module__}.{types.EpisodeRequest.__qualname__}",
            typeinfo=types.EpisodeRequest,
            required=True,
            unary=True,
            description="The episode to render.",
        ),
    },
    outputs={
        "progress": a11.ActionPortSchema(
            name="progress",
            type=f"{types.RenderProgress.__module__}.{types.RenderProgress.__qualname__}",
            typeinfo=types.RenderProgress,
            description=(
                "Frames drawn out of frames planned, at most every `PROGRESS_S` seconds and"
                " once at the last frame."
            ),
        ),
        "name": a11.ActionPortSchema(
            name="name",
            type=f"{types.FileName.__module__}.{types.FileName.__qualname__}",
            typeinfo=types.FileName,
            required=True,
            unary=True,
            description=(
                "``<instruction>_<method>_<model>_<episode id>.mp4``, the name to save it"
                " under; the method is its episode type."
            ),
        ),
        "video": a11.ActionPortSchema(
            name="video",
            type="video/mp4",
            required=True,
            unary=True,
            description="The replay, H.264 MP4.",
        ),
    },
)


async def get_replay_video(action: a11.Action) -> None:
    """Render one live episode's replay and publish the video."""
    request = await action["request"].consume(
        types.EpisodeRequest, timeout=deadline.remaining(action)
    )
    mapshot.require()
    from agent.mapping import replay_video  # noqa: PLC0415 -- live extra

    episode = load_episode(request.episode_id)
    records = store.EpisodeStore()
    tape = replay.build(
        request.episode_id,
        episode.state,
        calls=await records.tool_calls(request.episode_id),
    )
    model = store.model_of(await records.conversation(request.episode_id))
    loop = asyncio.get_running_loop()
    reports: asyncio.Queue[types.RenderProgress | None] = asyncio.Queue()
    sent = [0.0]

    def report(drawn: int, total: int) -> None:
        if drawn < total and time.monotonic() - sent[0] < PROGRESS_S:
            return
        sent[0] = time.monotonic()
        loop.call_soon_threadsafe(
            reports.put_nowait, types.RenderProgress(drawn=drawn, total=total)
        )

    async def relay() -> None:
        while (one := await reports.get()) is not None:
            await action["progress"].put(one)
        await action["progress"].finalize()

    relaying = asyncio.create_task(relay())
    try:
        video = await asyncio.to_thread(render, replay_video.encode, episode.state, tape, report)
    finally:
        reports.put_nowait(None)
        await relaying
    if not video:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=f"{request.episode_id} has no posed step to draw.",
        ).to_exception()
    await action.logf(
        "get_replay_video %s: %d steps, %d bytes", request.episode_id, len(tape.steps), len(video)
    )
    await action["name"].finalize(
        types.FileName(
            name=replay_video.file_name(
                episode.state,
                store.episode_type(episode.state),
                model,
                request.episode_id,
            )
        )
    )
    # The serialization registry encodes bytes for image types only, so the MP4 goes out as
    # its own chunk.
    await action["video"].finalize(
        a11.Chunk(data=video, metadata=a11.ChunkMetadata(mimetype="video/mp4"))
    )


def render(
    encode: Callable[..., bytes],
    state: EpisodeState,
    tape: replay.Replay,
    progress: Callable[[int, int], None],
) -> bytes:
    """``tape`` through `replay_video.encode`, sampled in a scene this call opens where it can."""
    if not sim.available():
        return encode(state, tape, progress=progress)
    scene = sim.open_scene(
        state.dataset, state.house, rig_name=state.live.camera_rig, body_name=state.body
    )
    try:
        return encode(state, tape, scene=scene, progress=progress)
    finally:
        scene.close()

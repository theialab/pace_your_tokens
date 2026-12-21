"""Declare and run `get_call_frames`: the frames one tool call showed the model.

A `reveal` result carries the archived frame of each target it shows. Its `StepRecord.value`,
`Revealed`, names each frame's capture, so a replay card reads the frames from the
visual memory whatever the provider kept of the images; a call with no such record falls
back to its result's images.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import state as episode_state
from agent import types
from agent.actions import deadline, turn
from agent.mapping import visual_memory
from agent.records.store import EpisodeStore


class CallFramesRequest(BaseModel):
    """Which tool call's images to read."""

    model_config = types.STRICT

    episode_id: str = Field(min_length=1, description="The episode this call is about.")
    call_id: str = Field(
        min_length=1, description="The tool call id, as the conversation's tool run names it.",
    )


GET_CALL_FRAMES_SCHEMA = a11.ActionSchema(
    name="get_call_frames",
    description=(
        "The images one tool call's result carried to the model, in order, read from the"
        " episode's newest conversation. Empty where the result carried none.\n\n"
        "Reads no ground truth, and is a dashboard read rather than a step."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{CallFramesRequest.__module__}.{CallFramesRequest.__qualname__}",
            typeinfo=CallFramesRequest,
            required=True,
            unary=True,
            description="Which tool call's images to read.",
        ),
    },
    outputs={
        "frames": a11.ActionPortSchema(
            name="frames",
            type="image/jpeg",
            description="Each image in the order the result carried it, with its own media type.",
        ),
    },
)


async def get_call_frames(action: a11.Action) -> None:
    """Publish each image the named tool call's result carried."""
    request = await action["request"].consume(
        CallFramesRequest, timeout=deadline.remaining(action),
    )
    store = EpisodeStore()
    images = await _archived(store, request.episode_id, request.call_id) or turn.result_images(
        await store.conversation(request.episode_id), request.call_id,
    )
    frames = action["frames"]
    try:
        for media_type, data in images:
            await frames.put(data, mimetype=media_type)
    finally:
        await frames.finalize()
    await action.logf(
        "get_call_frames %s: %s, %d image(s)", request.episode_id, request.call_id, len(images),
    )


async def _archived(store: EpisodeStore, episode_id: str, call_id: str) -> list[tuple[str, bytes]]:
    """The colour frame of each capture the `reveal` record ``call_id`` wrote
    names, in order; empty where the call wrote none."""

    call = next((one for one in await store.tool_calls(episode_id) if one.id == call_id), None)
    if call is None:
        return []
    state = episode_state.load_episode(episode_id).state
    shown = next((
        frames for one in state.graph.log
        if call.started_at <= one.at <= call.ended_at and (frames := _frames_of(one.value))
    ), [])
    where = episode_state.episode_dir(episode_id)
    found = [visual_memory.frame(where, frame.capture, "colour") for frame in shown if frame.capture]
    return [("image/jpeg", data) for data in found if data]


def _frames_of(value: types.CallValue | None) -> list[types.RevealedFrame]:
    """The frames a record's value showed: a reveal's."""
    return value.frames if isinstance(value, types.Revealed) else []

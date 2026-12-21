"""Declare and run `get_frames`: the three sensor frames one capture rendered.

A capture's frames are stored beside the episode, so a replay shows what the body saw at the
step the scrubber stands on rather than only what the newest capture holds. A capture taken
along a walked route renders none, and its three ports close.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import engine, types
from agent.actions import deadline
from agent.mapping import visual_memory
from agent.state import episode_dir


class FramesRequest(BaseModel):
    """Which capture's frames to read."""

    model_config = types.STRICT

    episode_id: str = Field(min_length=1, description="The episode this call is about.")
    sequence: int = Field(
        ge=1,
        description=(
            "The capture to read, counting from 1. A step's own count is on its replay entry."
        ),
    )


GET_FRAMES_SCHEMA = a11.ActionSchema(
    name="get_frames",
    description=(
        "The colour and depth frames one capture rendered.\n\n"
        "Reads what was stored when the capture was taken, so a replay shows the view from the\n"
        "step it is standing on. A capture taken along a walk renders no frames and the ports\n"
        "close empty.\n\n"
        "Reads no ground truth, and is a dashboard read rather than a step."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{FramesRequest.__module__}.{FramesRequest.__qualname__}",
            typeinfo=FramesRequest,
            required=True,
            unary=True,
            description="Which capture's frames to read.",
        ),
    },
    outputs={
        name: a11.ActionPortSchema(
            name=name,
            type="image/jpeg",
            unary=True,
            description=f"The {name} frame of that capture. Closed where it rendered none.",
        )
        for name in ("colour", "depth")
    },
    output_to_json_field={"colour": "colour", "depth": "depth"},
)


async def get_frames(action: a11.Action) -> None:
    """Publish one capture's two frames, closing each the capture did not render."""
    request = await action["request"].consume(FramesRequest, timeout=deadline.remaining(action))

    engine.load_state(request.episode_id)
    where = episode_dir(request.episode_id)
    held = 0
    for name in ("colour", "depth"):
        raw = visual_memory.frame(where, request.sequence, name)
        if raw:
            held += 1
            await action[name].finalize(raw, mimetype="image/jpeg")
        else:
            await action[name].close()
    await action.logf(
        "get_frames %s: capture %d, %d frame(s)", request.episode_id, request.sequence, held
    )

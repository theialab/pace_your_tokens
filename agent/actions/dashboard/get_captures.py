"""Declare and run `get_captures`: every capture's cells, so a replay opens the map.

One read per episode. Each entry is the `agent.mapping.wire.CaptureDelta` that capture
wrote, with the sequence number it was taken at, and a page folds them forward to whatever step
the scrubber stands on. That is the same folding the live stream does, over the same values, so
one renderer draws a replayed survey and a live one.

A house with no simulator behind it answers with an empty list rather than an error: there is
nothing to open the map with, and the page draws the final survey it already has.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import engine, types
from agent.actions import deadline
from agent.mapping import visual_memory
from agent.state import episode_dir


class CapturesRequest(BaseModel):
    """Which episode's captures to read."""

    model_config = types.STRICT

    episode_id: str = Field(min_length=1, description="The episode this call is about.")


class Captures(BaseModel):
    """One episode's stored captures, oldest first."""

    episode_id: str = Field(description="The episode these came from.")
    deltas: list[dict] = Field(
        default_factory=list,
        description=(
            "One `agent.mapping.wire.CaptureDelta` per capture, each carrying the"
            " ``sequence`` it was taken at beside the delta's own fields."
        ),
    )


GET_CAPTURES_SCHEMA = a11.ActionSchema(
    name="get_captures",
    description=(
        "Every capture an episode stored, oldest first, as the cells each one set.\n\n"
        "Fold them up to a step's own capture count to draw the survey as that step left it,\n"
        "rather than the final survey under a fog. Empty for an episode with no captures."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{CapturesRequest.__module__}.{CapturesRequest.__qualname__}",
            typeinfo=CapturesRequest,
            required=True,
            unary=True,
            description="Which episode's captures to read.",
        ),
    },
    outputs={
        "captures": a11.ActionPortSchema(
            name="captures",
            type="application/x-msgpack",
            typeinfo=Captures,
            required=True,
            unary=True,
            description="Every stored capture's cells, oldest first.",
        ),
    },
    output_to_json_field={"captures": "$"},
)


async def get_captures(action: a11.Action) -> None:
    """Read one episode's stored captures and publish them."""
    request = await action["request"].consume(
        CapturesRequest, timeout=deadline.remaining(action)
    )
    # Deferred: reading a capture needs `mapping.wire`, and so numpy, which a base install lacks.

    engine.load_state(request.episode_id)  # raises NOT_FOUND for an episode that is not there
    found = visual_memory.deltas(episode_dir(request.episode_id))
    await action.logf("get_captures %s: %d capture(s)", request.episode_id, len(found))
    await action["captures"].finalize(
        Captures(episode_id=request.episode_id, deltas=found),
        mimetype="application/x-msgpack",
    )

"""Add object names to the detector's vocabulary, which every later capture searches for.

Offered on detector perception alone.
"""

import a11
from pydantic import BaseModel, Field

from agent import engine, types
from agent.actions import turn


class DetectRequest(BaseModel):
    """The object names to add."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    words: list[str] = Field(
        min_length=1,
        max_length=8,
        description="Up to 8 object names, each one or two words: `<name>`, `<two-word name>`.",
    )
    reason: str = Field(default="", exclude_if=lambda value: not value,
                        description="Optional explanation for these names.")


DETECT_SCHEMA = a11.ActionSchema(
    name="detect",
    description=(
        "Add object names to the detector's vocabulary. Every capture after the call also"
        " searches for them; captures taken before it did not. An object task's goal category"
        " is already added, a description or image task's is not, and a name the detector"
        " already knows is no addition. Reveals nothing new."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type="agent.actions.skills.detect.DetectRequest",
            typeinfo=DetectRequest,
            required=True,
            unary=True,
            description="The names to add.",
        ),
    },
    outputs={
        "detected": a11.ActionPortSchema(
            name="detected", type="agent.types.Detected", typeinfo=types.Detected,
            unary=True, description="What became of each name.",
        ),
        "report": a11.ActionPortSchema(
            name="report",
            type="text/plain",
            required=True,
            unary=True,
            description="One line per name: added, detector class or already added.",
        ),
    },
    output_to_json_field={"report": "$"},
)


@turn.in_order
async def detect(action: a11.Action) -> None:
    """Add the requested names and publish what became of each."""
    request = await action["request"].consume(DetectRequest)
    engine.count_tool_call(request.episode_id, engine.call_key("detect", request))
    detected = engine.detect(request.episode_id, request.words, request.reason)
    report = detected.render()
    await action.logf("detect %s: %s", request.episode_id, report.replace("\n", "; "))
    await action["detected"].finalize(detected)
    await action["report"].finalize(report, mimetype="text/plain")

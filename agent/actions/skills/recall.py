"""Read observed points, areas, frontiers, links, objects and categories back from the engine.

A recall reads the episode's state and writes nothing.
"""

import a11
from pydantic import BaseModel, Field

from agent import engine, types
from agent.actions import turn


class RecallRequest(BaseModel):
    """The entries to read."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    of: list[str] = Field(
        min_length=1,
        max_length=8,
        description=(
            "Up to 8 entries, each a target as the system prompt's Points read it, or a bare"
            " category `<category>`, or `here`, which reads as the body's own point."
        ),
    )
    radius: float = Field(
        default=1.0, gt=0.0, le=5.0, exclude_if=lambda value: value == 1.0,
        description="Metres around a point, a frontier or a link within which objects list.",
    )
    reason: str = Field(default="", exclude_if=lambda value: not value,
                        description="Optional explanation for this read.")


RECALL_SCHEMA = a11.ActionSchema(
    name="recall",
    description=(
        "Read observed state back, one block per entry. A point gives its area and the"
        " frontiers and objects within `radius`; an area its label, its objects with what each"
        " rests `on` and is `in`, its frontiers and its links; a frontier its area, the objects"
        " near it and whether a look from its stop grew the survey; a link its point and the"
        " objects either side; an object what it rests on and what it holds; a category every"
        " observed object of it, nearest first, one line each under its area with what it rests"
        " on. Reveals nothing new."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type="agent.actions.skills.recall.RecallRequest",
            typeinfo=RecallRequest,
            required=True,
            unary=True,
            description="The entries to recall.",
        ),
    },
    outputs={
        "recall": a11.ActionPortSchema(
            name="recall", type="agent.types.Recall", typeinfo=types.Recall,
            unary=True, description="What each entry read.",
        ),
        "report": a11.ActionPortSchema(
            name="report",
            type="text/plain",
            required=True,
            unary=True,
            description="What each entry read, in the `@(x,y)` point grammar.",
        ),
    },
    output_to_json_field={"report": "$"},
)


def read(episode_id: str, of: list[str], radius: float, reason: str) -> tuple[types.Recall, str]:
    """Read ``of`` back, record the read, and return it with its report."""
    found = engine.recall(episode_id, of, radius)
    report = found.render()
    engine.record_read(episode_id, found, report, reason)
    return found, report


@turn.in_order
async def recall(action: a11.Action) -> None:
    """Publish what each entry reads."""
    request = await action["request"].consume(RecallRequest)
    engine.count_tool_call(request.episode_id, engine.call_key("recall", request))
    found, report = read(request.episode_id, request.of, request.radius, request.reason)
    await action.logf("recall %s: %d entries", request.episode_id, len(found.entries))
    await action["recall"].finalize(found)
    await action["report"].finalize(report, mimetype="text/plain")

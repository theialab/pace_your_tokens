"""Declare and run `note`: write notes on areas, objects, points and frontiers.

Offered where the setting offers notes. The notes land through `engine.note` at no cost,
and the call writes one zero-step `note` record whose report is their lines.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import engine, types
from agent.actions import turn


class NoteRequest(BaseModel):
    """The notes to write, and why."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    notes: dict[str, str] = Field(min_length=1, max_length=8, description=types.NOTES)
    reason: str = Field(
        default="", exclude_if=lambda value: not value,
        description="Optional explanation for these notes.",
    )


NOTE_SCHEMA = a11.ActionSchema(
    name="note",
    description=(
        "Write a short note on an area, an object, a point or a frontier, or clear one with an"
        " empty note. Notes are memory every later task reads."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{NoteRequest.__module__}.{NoteRequest.__qualname__}",
            typeinfo=NoteRequest,
            required=True,
            unary=True,
            description="The notes to write.",
        ),
    },
    outputs={
        "report": a11.ActionPortSchema(
            name="report", type="text/plain", required=True, unary=True,
            description="One line per note: set, cleared, skipped or refused.",
        ),
    },
    output_to_json_field={"report": "$"},
)


@turn.in_order
async def note(action: a11.Action) -> None:
    """Write the requested notes and publish a line for each."""
    request = await action["request"].consume(NoteRequest)
    episode_id = request.episode_id
    engine.count_tool_call(episode_id, engine.call_key("note", request))
    with engine.call(episode_id, "note"), engine.refusals(episode_id, "note", request.reason):
        start = len(engine.load_state(episode_id).graph.log)
        report = "\n".join(engine.note(episode_id, request.notes, request.reason))
        engine.record_report(episode_id, start, report, None, request.reason)
    await action.logf("note %s: %s", episode_id, report.replace("\n", "; "))
    await action["report"].finalize(report, mimetype="text/plain")

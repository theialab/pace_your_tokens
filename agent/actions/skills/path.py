"""Declare and run the read-only `path` query: route length, links and unsurveyed stretch."""

from typing import Any

import a11
from a11 import status as a11_status
from pydantic import BaseModel, Field, model_validator

from agent import engine, types
from agent.actions import turn, repeats
from agent.episode import points, results


class PathRequest(BaseModel):
    """The targets to route to from the body."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    to: list[str] = Field(
        min_length=1,
        max_length=8,
        description=(
            "Up to 8 targets, as the system prompt's Points read them."
        ),
    )
    reason: str = Field(min_length=1, description="Why these routes matter now.")

    @model_validator(mode="before")
    @classmethod
    def _lone_target(cls, data: Any) -> Any:
        return types.lone_target(data, "to")


PATH_SCHEMA = a11.ActionSchema(
    name="path",
    description=(
        "Measure routes from the body without moving: per target the route in metres, or"
        " route=none where no route fits the body, the links it crosses, and the metres it"
        " runs over unsurveyed floor. A route may cross unsurveyed floor but no observed wall."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request", type="agent.actions.skills.path.PathRequest",
            typeinfo=PathRequest, required=True, unary=True,
            description="The targets to measure.",
        ),
    },
    outputs={
        "result": a11.ActionPortSchema(
            name="result", type="agent.types.Routes",
            typeinfo=types.Routes, required=True, unary=True,
            description="The route to each target.",
        ),
        "report": a11.ActionPortSchema(
            name="report", type="text/plain", required=True, unary=True,
            description="A line per target in the `@(x,y)` grammar.",
        ),
    },
    output_to_json_field={"report": "$"},
)


def measure(episode_id: str, to: list[str], reason: str) -> tuple[types.Routes, str]:
    """Measure the route to each target, record the read, and return it with its report."""
    state = engine.load_state(episode_id)
    lines = []
    for text in to:
        try:
            target = points.resolve(state, text)
            route = engine.visible_route(state, points.route_ref(state, target))
        except a11_status.StatusException as missing:
            lines.append(types.RouteLine(target=text.strip(), missing=missing.status.message))
            continue
        lines.append(types.RouteLine(
            target=target.ref, route=route, links=results.links_crossed(route.through),
        ))
    value = types.Routes(routes=lines)
    report = results.path(value)
    engine.record_read(episode_id, value, report, reason)
    return value, report


@turn.in_order
async def path(action: a11.Action) -> None:
    """Publish each target's route and its readable line."""
    request = await action["request"].consume(PathRequest)
    engine.count_tool_call(request.episode_id, engine.call_key("path", request))
    with repeats.once("path", request):
        value, report = measure(request.episode_id, request.to, request.reason)
    await action.logf("path %s: %d routes", request.episode_id, len(value.routes))
    await action["result"].finalize(value)
    await action["report"].finalize(report, mimetype="text/plain")

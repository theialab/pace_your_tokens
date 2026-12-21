"""Declare and run `navigation_state`: the fog-of-war view as it stands.

Three outputs expose one record. ``report`` is the rendered Markdown, and ``view`` is its
`agent.state.NavStateDoc` source. ``survey`` carries the accumulated semantic graph,
frontiers, and agent pose: the discovered graph, its connectivity a set of walked crossings and
surveyed frontiers.
"""

from __future__ import annotations

import asyncio

import a11

from agent import engine, types
from agent.actions import deadline
from agent.mapping import wire
from agent.state import NavStateDoc

NAVIGATION_STATE_SCHEMA = a11.ActionSchema(
    name="navigation_state",
    description=(
        "Read the current house graph before deciding what to observe or explore next.\n"
        "It shows every surveyed area, known contents, and unopened ways out.\n"
        "Costs no step."
    ),
    inputs={
        "request": a11.ActionPortSchema(name="request", type=f"{types.EpisodeRequest.__module__}.{types.EpisodeRequest.__qualname__}", typeinfo=types.EpisodeRequest, required=True, unary=True, description="The episode to read."),
    },
    outputs={
        "report": a11.ActionPortSchema(name="report", type="agent.types.Report", typeinfo=types.Report, required=True, unary=True, description="The complete prose report."),
        "view": a11.ActionPortSchema(
            name="view",
            type=f"{NavStateDoc.__module__}.{NavStateDoc.__qualname__}",
            typeinfo=NavStateDoc,
            required=True,
            unary=True,
            description="The same view as structure: areas, revealed nodes and edges.",
        ),
        "survey": a11.ActionPortSchema(
            name="survey",
            type="agent.mapping.wire.LiveSurvey",
            unary=True,
            description=(
                "What the episode's captures have accumulated: the semantic graph, the openings"
                " found, and the pose."
            ),
        ),
    },
)


async def navigation_state(action: a11.Action) -> None:
    """The fog-of-war view as it stands, as prose and as structure."""
    request = await action["request"].consume(types.EpisodeRequest, timeout=deadline.remaining(action))
    episode_id = request.episode_id
    state = engine.load_state(episode_id)
    view = engine.view(episode_id)
    await action.logf(
        "navigation_state %s: standing in %s, %d rooms entered",
        episode_id,
        view.location,
        len(view.rooms),
    )
    await asyncio.gather(
        action["report"].finalize(types.Report(report=view.render())),
        action["view"].finalize(view),
        _survey(action, state),
    )


async def _survey(action: a11.Action, state) -> None:
    """The live survey."""

    survey = wire.live_survey(state)
    await action.logf(
        "navigation_state %s/%s: %d captures, graph %d nodes %d edges, %d openings",
        state.dataset,
        state.house,
        survey.captures,
        len(survey.graph.nodes),
        len(survey.graph.edges),
        len(survey.openings),
    )
    await action["survey"].finalize(survey)

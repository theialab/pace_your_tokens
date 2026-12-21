"""Declare and run `evaluate`: score an episode against its goal and its own survey.

Reads the whole ground truth, so it is never offered to a playing model.
"""

from __future__ import annotations

import a11

from agent import engine, types
from agent.episode import evaluation as episode_evaluation
from agent.episode import render
from agent.actions import deadline

EVALUATE_SCHEMA = a11.ActionSchema(
    name="evaluate",
    description=(
        "Score one episode against its goal and its own survey.\n\n"
        "Reports the final answer against the goal's instances, the floor cells the survey\n"
        "covered against the floor's navigable ones, the instances revealed and placed, the\n"
        "area crossings walked, the steps and metres spent, and for a finished benchmark\n"
        "episode SR, SPL, nDTW and trajectory length against the full navmesh.\n\n"
        "Reads ground truth, so it is never offered to a playing model."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{types.EpisodeRequest.__module__}.{types.EpisodeRequest.__qualname__}",
            typeinfo=types.EpisodeRequest,
            required=True,
            unary=True,
            description="The episode to score.",
        ),
    },
    outputs={
        "report": a11.ActionPortSchema(
            name="report",
            type="agent.types.Report",
            typeinfo=types.Report,
            required=True,
            unary=True,
            description="The complete prose report.",
        ),
        "evaluation": a11.ActionPortSchema(
            name="evaluation",
            type=(
                f"{episode_evaluation.Evaluation.__module__}"
                f".{episode_evaluation.Evaluation.__qualname__}"
            ),
            typeinfo=episode_evaluation.Evaluation,
            required=True,
            unary=True,
            description=(
                "The same facts as structure: the goal tally, coverage, navigation metrics,"
                " and cost."
            ),
        ),
    },
)


async def evaluate(action: a11.Action) -> None:
    """Score the episode the request names."""
    request = await action["request"].consume(
        types.EpisodeRequest, timeout=deadline.remaining(action)
    )
    scored = engine.evaluate(request.episode_id)
    await action.logf(
        "evaluate %s: goal F1 %.2f, %d/%d cells surveyed",
        scored.episode_id, scored.goal.f1, scored.surveyed_cells, scored.navigable_cells,
    )
    await action["report"].finalize(types.Report(report=render.evaluation(scored)))
    await action["evaluation"].finalize(scored)

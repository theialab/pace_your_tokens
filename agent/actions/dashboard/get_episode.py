"""Declare and run `get_episode`: one complete episode.

The output type is `agent.records.store.Dashboard`, which `agent.records.store.EpisodeStore.dashboard`
assembles and `agent.episode.session.EpisodeSession` also returns. This action adds the
conversation's `turn.marks`, which the store cannot read without importing the turn module.
"""

from __future__ import annotations

import a11

from agent import types
from agent.actions import deadline, turn
from agent.records.store import Dashboard, EpisodeStore

GET_EPISODE_SCHEMA = a11.ActionSchema(
    name="get_episode",
    description=(
        "One complete episode: its state, fog-of-war view, steps, and model\n"
        "conversation reduced to presentation blocks."
    ),
    inputs={"request": a11.ActionPortSchema(name="request", type=f"{types.EpisodeRequest.__module__}.{types.EpisodeRequest.__qualname__}", typeinfo=types.EpisodeRequest, required=True, unary=True, description="The episode to read.")},
    outputs={
        "dashboard": a11.ActionPortSchema(
            name="dashboard",
            type=f"{Dashboard.__module__}.{Dashboard.__qualname__}",
            typeinfo=Dashboard,
            required=True,
            unary=True,
            description="The episode's record, view, steps and conversation.",
        ),
    },
)


async def get_episode(action: a11.Action) -> None:
    """One episode's record, view, steps and conversation, in one value."""
    request = await action["request"].consume(types.EpisodeRequest, timeout=deadline.remaining(action))
    episode_id = request.episode_id
    store = EpisodeStore()
    history = await store.conversation(episode_id)
    dashboard = await store.dashboard(episode_id, history)
    dashboard.marks = turn.marks(history)
    await action.logf(
        "get_episode %s: %d scored steps, %d conversation turns",
        episode_id,
        dashboard.episode.steps,
        len(dashboard.conversation),
    )
    await action["dashboard"].finalize(dashboard)

"""Declare and run `get_conversation`: the model conversation behind an episode.

The output type is `a11.sdk.presentation.PresentationTurn`, the renderer-agnostic form a
live turn and a replayed one both reduce to. `a11.sdk.presentation.present_conversation`
reduces stored interactions to the blocks a client draws, so a terminal, a webview and this
repository's frontend draw the same thing.
"""

from __future__ import annotations

import a11
from a11.sdk import presentation

from agent.records.store import EpisodeStore
from agent import types
from agent.actions import deadline

GET_CONVERSATION_SCHEMA = a11.ActionSchema(
    name="get_conversation",
    description=(
        "The model conversation behind an episode, reduced to the blocks a client draws.\n\n"
        "Empty for an episode played by hand or by the deterministic policy."
    ),
    inputs={"request": a11.ActionPortSchema(name="request", type=f"{types.EpisodeRequest.__module__}.{types.EpisodeRequest.__qualname__}", typeinfo=types.EpisodeRequest, required=True, unary=True, description="The episode to read.")},
    outputs={
        "turns": a11.ActionPortSchema(
            name="turns",
            type=f"{presentation.PresentationTurn.__module__}.{presentation.PresentationTurn.__qualname__}",
            typeinfo=presentation.PresentationTurn,
            required=True,
            description="One conversational turn each, as renderable blocks.",
        ),
    },
)


async def get_conversation(action: a11.Action) -> None:
    """One episode's conversation, one renderable turn at a time."""
    request = await action["request"].consume(types.EpisodeRequest, timeout=deadline.remaining(action))
    episode_id = request.episode_id
    rows = await EpisodeStore().presentation_turns(episode_id)
    await action.logf("get_conversation %s: %d turns", episode_id, len(rows))
    turns = action["turns"]
    try:
        for row in rows:
            await turns.put(row)
    finally:
        await turns.finalize()

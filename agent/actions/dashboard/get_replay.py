"""Declare and run `get_replay`: what an episode knew on each of its steps.

`agent.records.replay` rebuilds the fog of war from the record and the archived captures, so
each step says what the episode knew by then.
"""

from __future__ import annotations

import a11

from agent import types
from agent.records import replay
from agent.records import store
from agent.actions import deadline
from agent.state import load_episode

GET_REPLAY_SCHEMA = a11.ActionSchema(
    name="get_replay",
    description=(
        "One episode step by step: the ids that became known, the rooms identified, the\n"
        "standing guesses and where each stands. Known ids are deltas over the previous\n"
        "step, folded forward by a reader. The response records whether the model's input\n"
        "contract included structural graph state.\n"
        "Reads ground truth, so it is never offered to a playing model."
    ),
    inputs={"request": a11.ActionPortSchema(name="request", type=f"{types.EpisodeRequest.__module__}.{types.EpisodeRequest.__qualname__}", typeinfo=types.EpisodeRequest, required=True, unary=True, description="The episode to replay.")},
    outputs={
        "replay": a11.ActionPortSchema(
            name="replay",
            type=f"{replay.Replay.__module__}.{replay.Replay.__qualname__}",
            typeinfo=replay.Replay,
            required=True,
            unary=True,
            description="Every step's view of the house, plus the guessed nodes they refer to.",
        ),
    },
)


async def get_replay(action: a11.Action) -> None:
    """Every step's view of one episode's house."""
    request = await action["request"].consume(types.EpisodeRequest, timeout=deadline.remaining(action))
    episode_id = request.episode_id
    episode = load_episode(episode_id)
    tape = replay.build(
        episode_id,
        episode.state,
        calls=await store.EpisodeStore().tool_calls(episode_id),
    )
    await action.logf(
        "get_replay %s: %d steps",
        episode_id,
        len(tape.steps),
    )
    await action["replay"].finalize(tape)

"""Declare and run `new_episode`: open a fog-of-war episode in a house.

`NewEpisode` and `EpisodeOpened` live in `agent.types`: `agent.engine.open_episode` takes
and returns them, and `play_episode` takes a `NewEpisode` on its own ``house`` port.
"""

from __future__ import annotations

import a11

from agent import engine, types
from agent.actions import deadline

NEW_EPISODE_SCHEMA = a11.ActionSchema(
    name="new_episode",
    description=(
        "Open a fog-of-war episode in an HM3D-Live house.\n\n"
        "The house is a real habitat-sim scene and the episode starts unobserved. Returns the\n"
        "episode id accepted by every other action. The playing model chooses its first action\n"
        "and observation direction, and the floor remains fixed for the episode.\n\n"
        "A benchmark episode carries a goal bound to the benchmark's own goal instances; any\n"
        "other episode carries its instruction alone and is scored on coverage."
    ),
    inputs={
        "spec": a11.ActionPortSchema(
            name="spec",
            type=f"{types.NewEpisode.__module__}.{types.NewEpisode.__qualname__}",
            typeinfo=types.NewEpisode,
            required=True,
            unary=True,
            description="Which house, what the agent is asked to do, and the node that judges it.",
        ),
    },
    outputs={
        "episode": a11.ActionPortSchema(
            name="episode",
            type=f"{types.EpisodeOpened.__module__}.{types.EpisodeOpened.__qualname__}",
            typeinfo=types.EpisodeOpened,
            required=True,
            unary=True,
            description="The episode, ready to play.",
        ),
    },
)


async def new_episode(action: a11.Action) -> None:
    """Materialize a house, save a fresh episode and return its opening view."""
    spec = await action["spec"].consume(types.NewEpisode, timeout=deadline.remaining(action))
    opened = engine.open_episode(spec)
    await action.logf(
        "new_episode %s: %s/%s, %s",
        opened.episode_id,
        opened.dataset,
        opened.house,
        f"instruction {opened.mission.instruction!r}" if opened.mission else "no instruction",
    )
    await action["episode"].finalize(opened)

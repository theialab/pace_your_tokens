"""Play MSGNav on one HM3D-Live benchmark episode in its own container.

The container runs the `MSGNav` submodule's ``run_goatbench_evaluation.py`` on a
GOAT-Bench-format test set holding the episode's played subtasks, in order, with one scene
graph across them. `baselines.container` runs it, bridges its model calls and
replays its trajectory.
"""

from __future__ import annotations

from pathlib import Path

import baselines
from baselines import container
from agent import types
from agent.actions.play_episode_schema import PlaySummary

SOURCE = Path(__file__).resolve().with_name("MSGNav")
#: MSGNav's ``stop_reason`` for its own stop: the model confirmed the target it reached.
STOP_REASON = "target confirmed"

METHOD = baselines.Method(
    name="msgnav", label="MSGNav", source=SOURCE, stop_reason=STOP_REASON,
)


async def play(
    episode_id: str, headers: dict[str, str], *, msgnav_type: types.MsgnavType,
) -> PlaySummary:
    """Run MSGNav on the episode through `container.play`."""
    return await container.play(METHOD, episode_id, headers, method_type=msgnav_type)

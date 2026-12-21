"""Play 3D-Mem on one HM3D-Live benchmark episode in its own container.

The container runs the `3D-Mem` submodule's ``run_goatbench_evaluation.py`` on a
GOAT-Bench-format test set: the episode's played subtasks, in order, with one memory across
them. `baselines.container` runs it in the MSGNav image, bridges its model calls and replays its trajectory.
"""

from __future__ import annotations

from pathlib import Path

import baselines
from baselines import container
from agent import types
from agent.actions.play_episode_schema import PlaySummary

SOURCE = Path(__file__).resolve().with_name("3D-Mem")
#: 3D-Mem's ``stop_reason`` for its own stop: it reached the snapshot its model chose.
STOP_REASON = "snapshot reached"

METHOD = baselines.Method(
    name="mem3d", label="3D-Mem", source=SOURCE, stop_reason=STOP_REASON,
    caps_actions=True,
)


async def play(
    episode_id: str, headers: dict[str, str], *, mem3d_type: types.Mem3dType,
) -> PlaySummary:
    """Run 3D-Mem on the episode through `container.play`."""
    return await container.play(METHOD, episode_id, headers, method_type=mem3d_type)

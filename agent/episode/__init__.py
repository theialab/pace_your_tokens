"""Run the episode: its verbs, its creation and its scoring.

The modules split by what they do:

- `steps` -- one step end to end, and the lifecycle either side of it.
- `verbs` -- look and rotate.
- `moves` -- area entry and reveals as the body crosses the survey.
- `creation` -- creating an episode and binding its goal.
- `evaluation` -- the goal and the survey an episode reached, and what it cost.
- `render` -- the one place a domain outcome becomes text.
- `outcomes` -- the models every verb and move returns.
- `points` -- the episode frame, ``@(x,y)`` points and the shared target set.
- `recall` -- what `recall` reads back for each target.
- `results` -- what `move`, `reveal` and `path` return.
- `text_map` -- the text each round turn and the task-start object listing carry.
- `session` -- one episode bound to the actions that play it.

`agent.engine` is the façade the actions call; this package is what it calls.
"""

from __future__ import annotations

from agent.episode.evaluation import Evaluation, Tally, evaluate
from agent.episode.creation import new_episode
from agent.episode.steps import (
    episode_dir,
    finish,
    generate_house,
    open_episode,
)
from agent.episode.verbs import look

__all__ = [
    "Evaluation",
    "Tally",
    "evaluate",
    "episode_dir",
    "finish",
    "generate_house",
    "look",
    "new_episode",
    "open_episode",
]

"""An action-oriented fog-of-war exploration agent, built on A11.

The episode actions include graph ranking, `look`, `walk`, `finish`, and `new_episode`.
`agent.actions.build_episode_registry` returns them as one
`a11.ActionRegistry` bound to a single episode, which is what a model is offered as its tool
set. `play_episode` is the entry point: it opens or adopts an episode, builds that registry,
and hands it to a model.

The verbs themselves stay in ``agent.episode``; `agent.engine` calls them and reads
their results back as typed values. `agent.state` holds the episode's own state as Pydantic
models, and `agent.types` the values that cross more than one action's ports.

Run anything here from the repo root, so ``agent`` imports as a package:

```sh
python scripts/serve.py --help
pytest
```
"""

from agent import engine as engine
from agent import state as state
from agent import types as types
from agent.actions import (
    PLAYABLE as PLAYABLE,
    build_entry_registry as build_entry_registry,
    build_episode_registry as build_episode_registry,
    build_full_registry as build_full_registry,
)
from agent.episode.session import EpisodeSession as EpisodeSession
from agent.records.store import Dashboard as Dashboard, EpisodeStore as EpisodeStore

__all__ = [
    "PLAYABLE",
    "Dashboard",
    "EpisodeSession",
    "EpisodeStore",
    "build_entry_registry",
    "build_episode_registry",
    "build_full_registry",
    "engine",
    "state",
    "types",
]

"""Expose the agent's actions on a transport.

``REGISTRY`` is `agent.actions.build_full_registry`: the episode verbs, dashboard
reads, live-walk actions, and `play_episode`. Served this way, a
browser page, another process or another machine calls exactly the actions this process
registered, over the same contract a local caller uses.

```sh
a11 serve scripts/serve.py --ws --ws-port 8011
a11 serve scripts/serve.py --sse --sse-port 8012     # for a page on another origin
a11 discover ws://127.0.0.1:8011/a11                 # what is being served
```

``a11 serve`` loads this file by path, and an installed console script does not put the
repository on ``sys.path``. The insert below is what makes ``import agent`` resolve, the
same local shim every cross-directory reader in this repository uses.

The episode verbs are registered unpinned here: ``episode_id`` is a plain input a caller
writes, since one service answers for every episode.
`agent.actions.build_episode_registry` is the pinned form, and is what a model is offered
through `agent.episode.session.EpisodeSession`.

The WebSocket path is ``/a11``, so a browser connects to ``ws://<host>:<port>/a11``. That is
the whole of what ``frontend/`` needs: its client reads the same registry back through the
``__list_actions__`` builtin and builds its schemas from the answer.

``python scripts/serve.py`` prints that registry as its ``a11.actions/v1`` document, which is
what to diff when a port changes.

Importing this module turns A11's logging on, so what the actions report through
`a11.Action.log` reaches the serving process rather than being dropped at the default level.
``A11_LOG_LEVEL`` sets how loud it is, ``debug`` adding each step's own reason and the labels
a look revealed. ``A11_ACTION_LOG=0`` leaves the action lines on the native log instead.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11  # noqa: E402
from a11.actions import describe  # noqa: E402

from agent.actions import build_full_registry  # noqa: E402

#: What the served process logs at. `a11.enable_logging` installs a handler where the process
#: has none, and sets the level for A11's own logging and for the reserved log port every
#: action writes to.
LOG_LEVEL = os.environ.get("A11_LOG_LEVEL", "").strip() or "info"

a11.enable_logging(LOG_LEVEL)

#: The symbol ``a11 serve`` looks for.
REGISTRY = build_full_registry()


def main(argv: list[str] | None = None) -> int:
    """Print the served registry as its ``a11.actions/v1`` document."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--names", action="store_true", help="List the action names alone, one per line."
    )
    args = parser.parse_args(argv)
    if args.names:
        for name in sorted(REGISTRY.list_registered_actions()):
            print(name)
        return 0
    json.dump(describe.registry_to_json(REGISTRY), sys.stdout, indent=2)
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

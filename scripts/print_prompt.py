"""Print the system prompt one episode is played under.

`agent.actions.play_episode` holds the action; every word it sends the model lives in
``agent/actions/play_episode_system_instructions.md``, a jinja2 template. This prints
that template rendered as it would be sent, for reading as markdown:

```sh
python scripts/print_prompt.py --render                  # the free-play binding
python scripts/print_prompt.py --render <episode_id>     # that episode's own instruction
python scripts/print_prompt.py --render --briefing "Prefer the nearest door."
```

Playing an episode is the action's own job, not this script's: call `play_episode` over
``a11 serve scripts/serve.py``, from the frontend's play page, or from a caller building
`agent.actions.build_entry_registry`.

``a11 serve`` and an installed console script do not put the repository on ``sys.path``, so
this file inserts it, the same local shim every script here uses. Run from the repository root.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import a11

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from agent import engine  # noqa: E402
from agent import state as episode_state  # noqa: E402
from agent.actions import play_episode  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Print the system prompt as it would be sent, for reading as markdown."""
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument(
        "--render",
        nargs="?",
        const="",
        metavar="EPISODE_ID",
        help="Render the instructions. With an episode id, bind that episode's own mission.",
    )
    parser.add_argument("--briefing", default="", help="Extra instruction to append.")
    args = parser.parse_args(argv)
    if args.render is None:
        parser.print_help()
        return 2
    state = engine.load_state(args.render) if args.render else episode_state.EpisodeState(
        dataset="HM3D-Live", house="", seed=0, graph=episode_state.GraphState(location="")
    )
    sys.stdout.write(play_episode.system_instructions(state))
    if args.render:
        # The prompt is the same document for every episode of its kind. What varies -- the id,
        # the mission, the briefing, the graph -- opens the conversation instead.
        opening, _shown = play_episode.opening_turn(args.render, state, briefing=args.briefing)
        sys.stdout.write("\n\n---- the opening message ----\n\n")
        sys.stdout.write(a11.from_chunk(opening.content[0])["content"][0]["text"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Read episodes back: the actions a frontend calls.

The listing and the per-episode reads, `get_replay` behind the steps a page draws, `get_corpus`
behind its forms, `get_live_map` and `sync_state` behind a live map, and `navigation_state` for
the view as it stands.

`evaluate` scores an episode against its goal and its own survey. Each action's file holds its
contract, its models and its handler.

None of these is offered to a playing model: `evaluate` reads ground truth, and the rest answer
questions play is meant to earn.
"""

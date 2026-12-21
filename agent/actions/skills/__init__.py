"""Play an episode: the move, reveal and finish verbs, and the recall and path reads.

Each action's file holds its contract, its models and its handler. A handler reads its own
ports, sends typed commands to `agent.engine`, and finalises the result.

`move` walks to a target and turns where it stops, capturing on the way; `reveal` shows
archived frames of targets; `move` and `finish` carry notes on areas, objects, points and
frontiers. A playing model reads their concise results in the `@(x,y)` grammar and uses
`recall` for older evidence and `path` for routes.

A refused operation raises an A11 status at the engine boundary.
"""

"""Assemble the actions into the registries a caller is handed.

One module per action -- ``<topic>/<action>.py`` -- holds a hand-written `a11.ActionSchema`,
every model that action introduces, and the handler that runs it. Two topics:

- ``tools`` -- what a playing model calls: the `move`, `reveal` and `finish` verbs,
  beside the `recall` and `path` reads and `detect`, which adds detector words.
- ``dashboard`` -- the reads a frontend calls, `sync_state` for a current
  live map among them, plus `evaluate`, which reads ground truth and is offered to no
  playing model.

The entry actions and the controller sit at the top level. `new_episode` takes no
``episode_id`` because it makes one. `play_episode` plays the map agent's presets through
one controller loop: `play_episode` itself (agent-graph), `play_agent_geometric`
and `play_agent_unpaced`. ``turn``, ``provider``, ``relay``, ``stalls``, ``repeats``, ``control``
and ``deadline`` hold what the controller and the actions share.

**Every action takes one ``request`` port**, whose model's first field is ``episode_id``. A
playable request types it `types.EpisodeId`, which defaults to the episode
`agent.engine.pinned` binds, so a bound call omits it and a model's tool definitions
leave it out; an unbound caller names it. `engine.episode_dir` refuses a call naming another
episode than the bound one.

`PLAY`, `DASHBOARD` and `ENTRY` map each name to its ``(schema, handler)`` pair, one
table per group. Registration is explicit and independent of import-time decorators.

Two registries, besides the full one, because they are offered to two different callers:

- `build_episode_registry` -- the graph reads and the verbs.
  `agent.episode.session.EpisodeSession` withholds the tools its `EpisodeState.settings` leaves out,
  `REVEAL_ONLY` from an episode that does not reveal, and `DETECTOR_ONLY` from one off
  detector perception.
- `build_entry_registry` -- the model runners. What hands an episode to a model.

`build_full_registry` contains every action and is published by ``scripts/serve.py``.
"""

from __future__ import annotations

import asyncio

from collections.abc import Callable

import a11

from agent import engine
from agent.actions import relay
from agent.actions import play_episode as play_episode_module
from agent.actions import play_episode_schema
from agent.actions.dashboard import evaluate as evaluate_action
from agent.actions.dashboard import get_conversation as get_conversation_action
from agent.actions.dashboard import get_benchmark_houses as get_benchmark_houses_action
from agent.actions.dashboard import get_corpus as get_corpus_action
from agent.actions.dashboard import get_call_frames as get_call_frames_action
from agent.actions.dashboard import get_captures as get_captures_action
from agent.actions.dashboard import get_episode as get_episode_action
from agent.actions.dashboard import get_frames as get_frames_action
from agent.actions.dashboard import get_goal_image as get_goal_image_action
from agent.actions.dashboard import get_live_map as get_live_map_action
from agent.actions.dashboard import get_model_maps as get_model_maps_action
from agent.actions.dashboard import get_replay as get_replay_action
from agent.actions.dashboard import get_replay_video as get_replay_video_action
from agent.actions.dashboard import list_episodes as list_episodes_action
from agent.actions.dashboard import navigation_state as navigation_state_action
from agent.actions.dashboard import sync_state as sync_state_action
from agent.actions import new_episode as new_episode_action
from agent.actions.skills import detect as detect_action
from agent.actions.skills import finish as finish_action
from agent.actions.skills import move as move_action
from agent.actions.skills import step as step_action
from agent.actions.skills import note as note_action
from agent.actions.skills import path as path_action
from agent.actions.skills import recall as recall_action
from agent.actions.skills import reveal as reveal_action

#: One action: the contract it is registered under, and the code that runs it.
Bound = tuple[a11.ActionSchema, Callable]

#: What an episode is played through, in the order a step tends to use them.
PLAY: dict[str, Bound] = {
    "new_episode": (new_episode_action.NEW_EPISODE_SCHEMA, new_episode_action.new_episode),
    "move": (move_action.MOVE_SCHEMA, move_action.move),
    "step": (step_action.STEP_SCHEMA, step_action.step),
    "reveal": (reveal_action.REVEAL_SCHEMA, reveal_action.reveal),
    "finish": (finish_action.FINISH_SCHEMA, finish_action.finish),
    "recall": (recall_action.RECALL_SCHEMA, recall_action.recall),
    "path": (path_action.PATH_SCHEMA, path_action.path),
    "detect": (detect_action.DETECT_SCHEMA, detect_action.detect),
    "note": (note_action.NOTE_SCHEMA, note_action.note),
}

#: The read-only actions a frontend calls. `evaluate` reads ground truth and is offered to no
#: playing model.
DASHBOARD: dict[str, Bound] = {
    "list_episodes": (list_episodes_action.LIST_EPISODES_SCHEMA, list_episodes_action.list_episodes),
    "get_episode": (get_episode_action.GET_EPISODE_SCHEMA, get_episode_action.get_episode),
    "get_captures": (get_captures_action.GET_CAPTURES_SCHEMA, get_captures_action.get_captures),
    "get_frames": (get_frames_action.GET_FRAMES_SCHEMA, get_frames_action.get_frames),
    "get_call_frames": (
        get_call_frames_action.GET_CALL_FRAMES_SCHEMA,
        get_call_frames_action.get_call_frames,
    ),
    "get_goal_image": (
        get_goal_image_action.GET_GOAL_IMAGE_SCHEMA,
        get_goal_image_action.get_goal_image,
    ),
    "get_conversation": (get_conversation_action.GET_CONVERSATION_SCHEMA, get_conversation_action.get_conversation),
    "get_replay": (get_replay_action.GET_REPLAY_SCHEMA, get_replay_action.get_replay),
    "get_replay_video": (
        get_replay_video_action.GET_REPLAY_VIDEO_SCHEMA,
        get_replay_video_action.get_replay_video,
    ),
    "get_corpus": (get_corpus_action.GET_CORPUS_SCHEMA, get_corpus_action.get_corpus),
    "get_benchmark_houses": (
        get_benchmark_houses_action.GET_BENCHMARK_HOUSES_SCHEMA,
        get_benchmark_houses_action.get_benchmark_houses,
    ),
    "get_live_map": (get_live_map_action.GET_LIVE_MAP_SCHEMA, get_live_map_action.get_live_map),
    "get_model_maps": (
        get_model_maps_action.GET_MODEL_MAPS_SCHEMA,
        get_model_maps_action.get_model_maps,
    ),
    "navigation_state": (
        navigation_state_action.NAVIGATION_STATE_SCHEMA,
        navigation_state_action.navigation_state,
    ),
    "evaluate": (evaluate_action.EVALUATE_SCHEMA, evaluate_action.evaluate),
    "sync_state": (sync_state_action.SYNC_STATE_SCHEMA, sync_state_action.sync_state),
}

#: The way in.
ENTRY: dict[str, Bound] = {
    "play_episode": (
        play_episode_schema.PLAY_EPISODE_SCHEMA, play_episode_module.entry("play_episode", "agent-graph"),
    ),
    "play_agent_geometric": (
        play_episode_schema.PLAY_AGENT_GEOMETRIC_SCHEMA,
        play_episode_module.entry("play_agent_geometric", "agent-geometric"),
    ),
    "play_agent_unpaced": (
        play_episode_schema.PLAY_AGENT_UNPACED_SCHEMA,
        play_episode_module.entry("play_agent_unpaced", "agent-unpaced"),
    ),
}

#: Registered for an episode's own registry, so a model, test, or script can drive them.
#: `new_episode` is not among them -- the episode exists
#: before the model is asked to play it -- and `evaluate` reads ground truth.
#: `navigation_state` is a dashboard read: model-facing calls publish or append the compact
#: view, so a playing model already has it.
PLAYABLE = (
    "detect",
    "recall",
    "path",
    "move",
    "step",
    "reveal",
    "finish",
    "note",
)

#: Actions an episode offers only where its record turns them on: `reveal` needs
#: `LiveState.reveal`.
REVEAL_ONLY = ("reveal",)

#: Actions an episode offers only on detector perception: `detect` adds detector words.
DETECTOR_ONLY = ("detect",)

#: Actions an episode offers only where its setting offers ``notes``: `note` writes them.
NOTES_ONLY = ("note",)


def _bound(
    handler: Callable,
    episode_id: str,
    lock: asyncio.Lock | None,
    name: str,
    taking: Callable[[], list[str] | None] | None,
) -> Callable:
    """Set the episode binding and optional shared lock for one handler.

    ``taking`` answers the actions the turn in play takes, or None for every one registered;
    a call to ``name`` outside them is refused with ``FAILED_PRECONDITION``.
    """

    async def run(action: a11.Action) -> None:
        taken = taking() if taking is not None else None
        if taken is not None and name not in taken:
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message=(
                    f"this turn takes {' or '.join(taken)} alone" if taken
                    else "this turn takes no tool call"
                ),
            ).to_exception()
        with engine.pinned(episode_id):
            if lock is None:
                await handler(action)
            else:
                async with lock:
                    await handler(action)

    run.__name__ = getattr(handler, "__name__", "handler")
    run.__doc__ = handler.__doc__
    return run


def _registry(
    table: dict[str, Bound],
    names: list[str] | None,
    episode_id: str | None = None,
    topdown: bool = False,
    taking: Callable[[], list[str] | None] | None = None,
) -> a11.ActionRegistry:
    """Register the named subset of ``table``, bound to one episode where one is named, and
    gated by ``taking`` there (`_bound`)."""
    wanted = list(names if names is not None else table)
    unknown = [name for name in wanted if name not in table]
    if unknown:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT, message=f"no such action: {', '.join(unknown)}"
        ).to_exception()
    registry = a11.ActionRegistry()
    lock = asyncio.Lock() if topdown and episode_id is not None else None
    for name in wanted:
        schema, handler = table[name]
        if topdown and "view" in schema.outputs and "map" in schema.outputs:
            schema = a11.ActionSchema(
                name=schema.name,
                description=schema.description,
                inputs=schema.inputs,
                outputs=schema.outputs,
                headers=schema.headers,
                output_to_json_field={
                    name: schema.output_to_json_field.get(name, name)
                    for name in ("report",)
                    if name in schema.outputs
                },
            )
        bound = (
            handler
            if episode_id is None
            else _bound(handler, episode_id, lock, name, taking)
        )
        registry.register(name, schema, bound)
    return registry


def build_episode_registry(
    episode_id: str | None = None,
    names: list[str] | None = None,
    topdown: bool = False,
    taking: Callable[[], list[str] | None] | None = None,
) -> a11.ActionRegistry:
    """What a model plays an episode through: the verbs and the reads.

    ``names`` selects a subset of `PLAY`, defaulting to all of `PLAY`.
    ``topdown`` limits view-bearing model results to the concise outcome and map. Bound
    registries serialize model actions.

    ``episode_id`` binds every handler registered here through
    `agent.engine.pinned`, so a request naming no episode plays this one and
    `engine.episode_dir` refuses a different id with ``PERMISSION_DENIED``. ``taking``
    narrows what a turn takes without changing what the registry offers.
    """
    return _registry(PLAY, names, episode_id, topdown=topdown, taking=taking)


def build_entry_registry() -> a11.ActionRegistry:
    """Register the actions that hand one episode to a model."""
    return _registry(ENTRY, None)


def build_full_registry() -> a11.ActionRegistry:
    """Every action this repository serves, in one registry.

    Each `ENTRY` play runs in a `agent.runs.play_worker` process through `relay.relayed`,
    so a play holds its own core and simulator and the serving process keeps the dashboard.
    """
    registry = a11.ActionRegistry()
    for table in (PLAY, DASHBOARD):
        for name, (schema, handler) in table.items():
            registry.register(name, schema, handler)
    for name, (schema, _handler) in ENTRY.items():
        registry.register(name, schema, relay.relayed(name))
    return registry

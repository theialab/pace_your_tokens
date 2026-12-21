"""Hand an episode to a model and record what it did.

`play_episode` opens or adopts an episode, builds the `agent.episode.session.EpisodeSession` whose
registry is that episode's verbs, and plays it as a controller loop: each pass sends the tool
definitions and one user turn to the selected provider action, which runs the tool calls that
pass answers with against this session's registry. Each subtask of a chained episode plays in
a conversation of its own: as a subtask closes, a tool-free turn asks the model for a task note
note (`_write_task_note`), and the next subtask opens on a round turn tagged `turn.OPENS` carrying its
task, for an image task its goal picture, and that note followed by every observed object
(`text_map.with_objects`). The record keeps every subtask's interactions in one
conversation. `AgentSettings.conversation` ``episode`` plays every subtask in one conversation
with no note instead. Every turn is a round turn (`round_turn`): the semantic map of the body's
floor and the text `agent.episode.text_map.round_text` writes. No turn names the episode: the
session's binding supplies it. Once a round's context, as its provider reported it or as
`turn.context_size` estimates it, reaches `turn.summary_at` the playing model's window, a
tool-free turn asks the model for a summary that replaces the rounds before the latest
`turn.KEEP_ROUNDS` (`_write_summary`), followed by every observed object. Each round's context is
recorded as a `state.RoundContext`.
`agent.actions.turn.run` ends the pass after one observation or a bounded number of tool results, and the loop reads the
episode's own state to decide whether to ask again.

`play` runs every preset of the map agent through this one loop: `types.AgentSettings.of`
names what a preset's round turn carries and which tools it offers, and the episode records
it as `EpisodeState.settings`. `play_episode` plays agent-graph; `play_agent_geometric` and
`play_agent_unpaced` play those presets, each handler made by `entry`.

The contract is in ``play_episode_schema.py``; the system prompt is
``play_episode_system_instructions.md``, a jinja2 template so that every word sent to the
model lives in one markdown file. ``scripts/print_prompt.py --render`` prints it as it would
be sent.

The provider is chosen by header, so one registration serves Codex, Claude Code, Claude, Gemini
and Ollama. `agent.actions.provider` resolves them and passes them to the
nested call; each falls back to the environment.

`a11.sdk.llm_tools.runner` claims each nested action's log port and places the lines in its
interaction. `turn.relay_logs` relays those lines onto this action's log port for the caller.
"""

from __future__ import annotations

import asyncio
import copy
import functools
import hashlib
import traceback
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import a11
import jinja2
from a11 import status as a11_status
from a11.sdk import interact_with_llm as llm_router
from a11.sdk import llm

from agent.records.store import EpisodeStore
from agent import benchmarks, engine, mapping, sim, types
from agent.episode import text_map
from agent.records import repository
from agent.sim import session as live_session
from agent.sim import world
from agent import state as episode_state
from agent.benchmarks import chains, metrics
from agent.mapping import visual_memory, mapshot, object_category
from agent.actions import play_episode_schema, stalls
from agent.actions.skills import step
from agent.actions import turn
from agent.actions import provider as provider_headers
from agent.actions import repeats as query_repeats
from agent.records import store as episode_store

if TYPE_CHECKING:
    from agent.episode.session import EpisodeSession

INSTRUCTIONS_PATH = Path(__file__).with_name("play_episode_system_instructions.md")

#: The verbs that move the body, which a round must run for a stall to count it as a walk.
MOVING = frozenset({"move", "step"})

#: The line a round turn closes with in place of a map identical to the one before.
MAP_UNCHANGED_LINE = "map unchanged"


def _g(value: float) -> str:
    return f"{value:g}"


def _template() -> jinja2.Template:
    try:
        return jinja2.Environment(
            trim_blocks=True, lstrip_blocks=True, keep_trailing_newline=True
        ).from_string(INSTRUCTIONS_PATH.read_text())
    except (OSError, jinja2.TemplateError) as exc:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL, message=f"cannot read {INSTRUCTIONS_PATH}: {exc}"
        ).to_exception() from exc


def system_instructions(state: episode_state.EpisodeState) -> str:
    """The system prompt every episode of one kind is played under.

    Nothing about a particular episode reaches it: the id, the briefing, the instruction and
    the goal ride in the round turns instead, so a provider's prompt cache holds across
    episodes and the prompt is one document per kind of episode, not one per run. ``tasks``
    adds how a chained episode's tasks follow one another.

    The prompt quotes `agent.mapping.SURVEY_GAP_M` and `SUCCESS_RADIUS_M`, the map's
    hue names and class colours from `mapshot`, and the robot-action limit as
    `metrics.MAX_ACTIONS`. The episode's `EpisodeState.setting` selects the sections on
    the parts of the round turn and the tools it offers.
    """
    settings = state.setting
    return _template().render(
        steps=settings.steps,
        step_max_m=_g(step.MAX_DISTANCE_M),
        objects=settings.accepts("object"),
        detector="detect" in settings.tools,
        # Booleans, module constants and the limits, which one kind of episode shares, so the
        # prompt caches across episodes of that kind.
        tasks=bool(state.subtasks),
        survey_gap_m=mapping.SURVEY_GAP_M,
        success_radius_m=_g(benchmarks.SUCCESS_RADIUS_M),
        view_point_m=_g(chains.SUCCESS_DISTANCE_M),
        max_actions=metrics.MAX_ACTIONS,
        forward_step_m=_g(metrics.FORWARD_STEP_M),
        turn_angle_deg=_g(metrics.TURN_ANGLE_DEG),
        classes=", ".join(f"{colour.label} {colour.colour}" for colour in mapshot.class_colours()),
        frontier=object_category.hex_of(mapshot.FRONTIER_RGB),
        added=object_category.hex_of(mapshot.ADDED_RGB),
        trail=object_category.hex_of(mapshot.MODEL_TRAIL_RGB),
    )


def opening_turn(
    episode_id: str,
    state: episode_state.EpisodeState,
    opening: str = "",
    briefing: str | None = None,
    view: types.RoundView | None = None,
) -> tuple[llm.Interaction, text_map.Shown]:
    """The round turn that starts one run's conversation, and its area and frontier lines.

    It opens the task in play, as each later subtask's first turn does. ``opening`` is the
    opening-turn move's result where the runner took one. ``briefing`` is the run's
    briefing, which this turn alone carries. The system prompt holds none of them, so it stays
    identical across episodes and a provider caches it.

    The interaction id names a node scoped to this run. Later interactions from the same play
    use that node, while a replay receives a new node.
    """
    interaction, shown = round_turn(
        episode_id, state, view or types.RoundView(), summary=opening, briefing=briefing or "",
        task=True,
    )
    interaction.id = episode_store.conversation_id(episode_id, episode_store.new_run_id())
    return interaction, shown


def goal_image(episode_id: str, state: episode_state.EpisodeState) -> bytes:
    """The active subtask's archived goal picture, or empty where it has none."""
    if not state.subtasks:
        return b""
    return visual_memory.goal_image(
        engine.episode_dir(episode_id), state.subtasks[state.active_subtask],
    )


def round_turn(
    episode_id: str,
    state: episode_state.EpisodeState,
    view: types.RoundView,
    ask: str = text_map.MOVE,
    summary: str = "",
    briefing: str = "",
    *,
    task: bool = False,
    shown: text_map.Shown | None = None,
    task_note: str = "",
) -> tuple[llm.Interaction, text_map.Shown]:
    """A round turn at ``state``, tagged `turn.ROUND`, and its area and frontier lines.

    It carries `text_map.round_text` and, as ``view`` selects, the semantic map of the body's
    floor (`semantic_map`) and the latest colour frame. ``task`` opens the task in play and
    tags the turn `turn.TASK`; ``shown`` is what the previous turn carried, and
    ``task_note`` the previous subtask's note.

    A map identical to the one ``shown`` stood on is not sent again: the turn reads
    `MAP_UNCHANGED_LINE` and the conversation's latest map stands, which keeps the provider's cached
    prefix and spends no image tokens on a copy.
    """
    images: list[tuple[str, str, bytes]] = []
    digest, unchanged = "", False
    if view.map:
        drawn = semantic_map(episode_id, state, view)
        if drawn is not None:
            digest = hashlib.sha256(drawn[0]).hexdigest()
            unchanged = shown is not None and shown.map == digest
            if not unchanged:
                images.append(("semantic map", "image/png", drawn[0]))
    if view.frame:
        latest = visual_memory.latest_frame(engine.episode_dir(episode_id), state.live.captures)
        if latest:
            images.append(("camera frame", "image/jpeg", mapshot.fit_frame(latest)))
    text, lines = text_map.round_text(
        state, view, task=task, request=ask, summary=summary, briefing=briefing,
        task_note=task_note,
    )
    if unchanged:
        text = f"{text}\n{MAP_UNCHANGED_LINE}"
    interaction = turn.tagged(_turn_text(text, images), turn.ROUND)
    if unchanged:
        turn.tagged(interaction, turn.MAP_UNCHANGED)
    lines = lines._replace(map=digest)
    return (turn.tagged(interaction, turn.TASK) if task else interaction), lines


def detect_turn(state: episode_state.EpisodeState, briefing: str = "") -> llm.Interaction:
    """The turn opening the first task on detector perception, tagged `turn.ROUND` and
    `turn.TASK`: `text_map.detect_text`, with no map or frame. Its pass takes `detect`
    alone."""
    text = text_map.detect_text(state, briefing=briefing)
    return turn.tagged(turn.tagged(_turn_text(text, []), turn.ROUND), turn.TASK)


def semantic_map(
    episode_id: str, state: episode_state.EpisodeState, view: types.RoundView,
) -> tuple[bytes, mapshot.EpisodeMapLegend] | None:
    """The semantic map of the body's floor as ``view`` draws it, or None for a house with no
    floor grid.

    The hues it filled each area with are recorded, so an area keeps its colour, and the
    picture is archived under the episode's model maps, keyed by the round it opens.
    """
    try:
        grids = world.live_map_grids(state.dataset, state.house, state.body)
    except a11_status.StatusException:
        return None
    if not grids:
        return None
    episode_dir = engine.episode_dir(episode_id)
    image, legend = mapshot.episode_map(
        state, grids, areas=view.areas, frontiers=view.frontiers,
        in_view=visual_memory.view_cells(
            episode_dir, state.live.captures, state.live.floor_index or 0,
            sim.heading_of(state.live.rotation) or 0.0,
        ),
    )
    if view.areas:
        engine.record_area_hues(episode_id, legend.floor_index, legend.areas)
    visual_memory.keep_model_map(episode_dir, metrics.rounds_used(state), "round", image)
    return image, legend


def entry(name: str, method: types.AgentPreset) -> Callable[[a11.Action], Awaitable[None]]:
    """The handler of entry action ``name``, which opens or adopts one episode and plays it as
    ``method``."""

    async def run(action: a11.Action) -> None:
        await play(action, method)

    run.__name__ = name
    run.__doc__ = f"Open or adopt one episode and play it as {method}."
    return run


async def play(action: a11.Action, method: types.AgentPreset) -> None:
    """Play one episode with a model as ``method``, streaming its prose, reasoning and steps.

    The complete play runs inside `agent.engine.pinned`, so every action the model calls
    is bound to this episode. A tool call
    naming another one returns ``PERMISSION_DENIED``.
    """
    request = await action["request"].consume(play_episode_schema.PlayRequest)
    house = await action["house"].consume(types.NewEpisode, allow_none=True)
    session = _session_for(request, house, types.AgentSettings.of(method))
    with (
        repository.episodes.running(session.episode_id),
        engine.pinned(session.episode_id),
        query_repeats.reject_repeats(),
    ):
        await _play(action, session, functools.partial(_opening_turn_move, action, session), request)


async def _play(
    action: a11.Action,
    session: "EpisodeSession",
    opening_turn_move: Callable[[], Awaitable[str]],
    request: play_episode_schema.PlayRequest,
) -> None:
    """One play, bound to its own episode.

    ``opening_turn_move`` takes the runner's opening-turn move and returns its result. On detector
    perception the first task opens with a pass taking `detect` alone (`detect_turn`); the
    opening-turn move follows it, so its captures search for the words detect added, and the round
    turn after it carries the result. Each later task opens on a round turn taking every call,
    and the system prompt asks for `detect` beside the search's first call. Otherwise the
    opening-turn move comes first and the first round turn opens the task.

    The loop belongs here: each pass runs one provider call, ends it where that call publishes
    its round's tool results, and decides from the episode's own state whether to ask again.
    `agent.actions.turn.run` holds the round boundary and the conversation chaining.

    Each task has its own budget, `metrics.round_limit` rounds and `metrics.action_limit`
    robot actions. Spent rounds close the task in play where the body stands. Spent actions
    leave `finish` callable for one more round, whose turn asks for it, and then close the task.

    Under ``per_task`` conversations a closed subtask's task note exchange falls in its own
    conversation slice, and the next subtask's turn, tagged `turn.OPENS`, starts the provider's
    feed afresh.
    """
    state = engine.load_state(session.episode_id)
    view = state.setting.view
    per_task = state.setting.conversation == "per_task"
    mission = state.mission
    provider = provider_headers.header(action, llm.LlmHeaders.PROVIDER.value)
    provider = provider.strip().casefold().replace("-", "_")
    llm_router.load_provider(provider)
    model = provider_headers.header(action, llm.LlmHeaders.MODEL.value)
    summary_at = turn.summary_at(request.context_window)
    engine.record_persistent_conversation(session.episode_id)
    offered_names = list(session.offered)
    await action.logf(
        "play_episode %s: %s, %s, %s, tools %s",
        session.episode_id,
        state.setting.name,
        provider,
        f"instruction {mission.instruction!r}"
        if mission and mission.instruction.strip()
        else "no instruction",
        session.allowed_actions(offered_names),
    )
    if live_session.perception_pending(state):
        # The service loads its models for up to minutes; waiting off the event loop keeps the
        # server answering the dashboard, which reads these two lines as the wait's bounds.
        await action.logf("play_episode %s starting perception", session.episode_id)
        await asyncio.to_thread(live_session.ensure_perception)
        await action.logf("play_episode %s perception ready", session.episode_id)

    briefing = (request.briefing or "").strip()
    asking = "detect" in offered_names
    if asking:
        question, shown = detect_turn(state, briefing), None
        question.id = episode_store.conversation_id(
            session.episode_id, episode_store.new_run_id(),
        )
    else:
        opened = await opening_turn_move()
        # The opening-turn move changed the record, so the first turn draws the state after it.
        state = engine.load_state(session.episode_id)
        question, shown = opening_turn(session.episode_id, state, opened, briefing, view)
    question = turn.with_goal_image(question, goal_image(session.episode_id, state))
    question.system_instructions = [a11.to_chunk(system_instructions(state))]
    history: list[llm.Interaction] = []
    said: list[str] = []
    pending: dict[str, str] = {}
    stalled = stalls.Stalls()
    rounds = state.model_tool_call_rounds or 0
    stopped = ""
    asked = state.active_subtask
    finish_asked = False
    engine.record_subtask_conversation(session.episode_id, 0)
    text, thoughts = action["text"], action["thoughts"]
    try:
        while True:
            current = engine.load_state(session.episode_id)
            if current.finished:
                stopped = "finish"
                break
            current = stalls.finish_on_budget(session.episode_id, current)
            if current is None:
                stopped = "the episode budget"
                break
            if current.active_subtask != asked:
                note = (
                    await _write_task_note(action, session, provider, history, asked)
                    if per_task else ""
                )
                engine.record_subtask_conversation(session.episode_id, len(history), asked)
                asked = current.active_subtask
                stalled, finish_asked = stalls.Stalls(), False
                if per_task:
                    shown = None
                question, shown = round_turn(
                    session.episode_id, current, view, task=True, shown=shown, task_note=note,
                )
                question = turn.with_goal_image(question, goal_image(session.episode_id, current))
                if per_task:
                    turn.tagged(question, turn.OPENS)
            if metrics.rounds_spent(current):
                stopped = f"the {metrics.round_limit(current)}-round budget"
                if stalls.stop_at_budget(session.episode_id, stopped):
                    continue
                break
            session.taking = ["detect"] if asking else None
            rounds += 1
            # Recorded before the pass's first reply, so a `finish` closing a subtask counts it;
            # `turn.charge_next_reply` counts each later reply of the pass from `rounds - 1`.
            # A detect pass is recorded after the opening-turn move, which aligns the frame first.
            if not asking:
                current = _record_model_rounds(session.episode_id, current, rounds)
            reported = len(current.graph.log)
            result = await _round(
                action, session, provider,
                copy.deepcopy(session.tool_definitions(offered_names)),
                history, question, text, thoughts, pending,
                session.allowed_actions(offered_names), rounds - 1, one_round=asking,
            )
            session.taking = None
            verbs, summary = [], ""
            if asking:
                # The pass's cards first: the opening-turn move reports its own records.
                verbs = await _report_verbs(action, session.episode_id, reported, result.called)
                summary = await opening_turn_move()
            rounds += max(result.replies, 1) - 1
            _record_model_rounds(
                session.episode_id, engine.load_state(session.episode_id), rounds,
            )
            context, reported_context = turn.context_size(history, result)
            engine.record_context(session.episode_id, episode_state.RoundContext(
                round=rounds, subtask=asked, tokens=context, reported=reported_context,
            ))
            said.append(result.text)
            await _record(action, session, history)
            if not asking:
                verbs = await _report_verbs(action, session.episode_id, reported, result.called)
            latest = engine.load_state(session.episode_id)
            await action.logf(
                "play_episode %s round %d: %s, %d steps spent, %d tool calls",
                session.episode_id,
                rounds,
                ", ".join([*result.called, *verbs]) or "no action",
                latest.graph.steps,
                latest.model_tool_calls,
            )
            if asking:
                asking = False
                question, shown = round_turn(
                    session.episode_id, latest, view, summary=summary, shown=shown,
                )
                continue
            advanced = latest.live.captures > current.live.captures
            latest = stalls.finish_on_budget(session.episode_id, latest)
            if latest is None:
                stopped = "the episode budget"
                break
            if latest.finished:
                stopped = "finish"
                break
            moved = any(phase.verb in MOVING for record in latest.graph.log[reported:]
                        for phase in record.phases)
            stall = stalled.after(result.called, advanced, moved)
            if stall:
                stopped = stall
                if stalls.close_subtask(session.episode_id, latest, stopped):
                    continue
                break
            if latest.active_subtask != asked:
                continue
            if finish_asked and _actions_spent(latest):
                stopped = f"the {metrics.action_limit(latest)}-action budget"
                if stalls.stop_at_budget(session.episode_id, stopped):
                    continue
                break
            if context >= summary_at and (point := turn.summary_point(history)) is not None:
                engine.record_summary(
                    session.episode_id, *await _write_summary(action, session, provider, model, history, point),
                )
                # The summary may drop the turn that last listed every area and frontier.
                shown = None
            if _actions_spent(latest):
                ask, finish_asked = _actions_left_none("finish"), True
            elif stalled.recovering:
                ask = _recover("step" if latest.setting.steps else "move", "finish")
            else:
                ask = text_map.MOVE
            question, shown = round_turn(session.episode_id, latest, view, ask, shown=shown)
    except Exception as exc:
        # The status travels to the caller on the action's ports; this line puts it on the
        # serving process's log as well.
        await action.logf(
            "play_episode %s failed: %s\n%s", session.episode_id, exc, traceback.format_exc()
        )
        raise
    finally:
        latest = engine.load_state(session.episode_id)
        _record_model_rounds(session.episode_id, latest, rounds)
        engine.record_subtask_conversation(session.episode_id, len(history), asked)
        await asyncio.gather(text.finalize(), thoughts.finalize())
        await _archive_codex_threads(history)

    summary = await _summarise(session, "".join(said).strip())
    await action.logf(
        "play_episode %s done on %s: %d steps, %d tool calls, %d rooms visited%s",
        summary.episode_id,
        stopped,
        summary.steps,
        engine.load_state(session.episode_id).model_tool_calls,
        summary.rooms_visited,
        f", answered at step {summary.answered_step}" if summary.answered_step else "",
    )
    await action["summary"].finalize(summary)


def _actions_spent(state: episode_state.EpisodeState) -> bool:
    """Whether the task in play has spent its motion actions, only its held-back stop left
    (`metrics.actions_left`)."""
    return metrics.actions_left(state) <= 0


def _nested_call(
    action: a11.Action, session: "EpisodeSession", provider: str, allowed: str,
) -> a11.Action:
    """A provider call nested under ``action`` and bound to the session's registry, allowed
    ``allowed`` tools.

    The router replaces tool-log identities with its provider action. Direct provider
    binding retains the gameplay metadata on each streamed record.
    """
    call = (
        action.make_nested(llm_router._backend_schema(provider), propagate_io=False)
        .bind_handler(llm_router._load_handler(provider))
        .bind_registry(session.registry)
        .set_header(llm.LlmHeaders.ALLOWED_LLM_ACTIONS.value, allowed)
    )
    provider_headers.pass_down(action, call)
    return call


async def _start_call(
    call: a11.Action, provider: str, definitions: list[dict[str, Any]],
) -> None:
    """Run ``call`` and send it ``definitions`` and the provider's thinking config."""
    call.run()
    for definition in definitions:
        await call["tools"].put(definition)
    await call["tools"].finalize()
    await call["config"].finalize(provider_headers.thinking_config(provider))


async def _tool_free(
    action: a11.Action,
    session: "EpisodeSession",
    provider: str,
    history: list[llm.Interaction],
    request: llm.Interaction,
) -> turn.TurnResult:
    """Ask the model ``request``, a user turn tagged `turn.SUMMARY_EXCHANGE` that takes no tool call,
    and tag every interaction of its reply with the request's tags.

    The turn offers the session's tools, as every round does, so the provider resumes the
    conversation's thread and cached prefix; `EpisodeSession.taking` refuses any call. The
    exchange stays in the record, recorded as each interaction arrives, and no provider is fed
    it again.
    """
    tags = {
        key: value for key, value in request.backend_specific_metadata.items()
        if key in (turn.SUMMARY_EXCHANGE, turn.TASK_NOTE)
    }
    call = _nested_call(action, session, provider, session.allowed_actions())
    await _start_call(call, provider, session.tool_definitions())

    async def exchanged(interaction: llm.Interaction) -> None:
        for key, value in tags.items():
            turn.tagged(interaction, key, value)
        await _record(action, session, history)

    session.taking = []
    try:
        return await turn.run(
            call, history=history, question=request, on_interaction=exchanged,
        )
    finally:
        session.taking = None


async def _write_summary(
    action: a11.Action,
    session: "EpisodeSession",
    provider: str,
    model: str,
    history: list[llm.Interaction],
    point: int,
) -> tuple[int, int]:
    """Ask the model, in a tool-free turn, for a summary that replaces the rounds before
    ``point``, and record it as `turn.summary_turn`, followed by every observed object
    (`text_map.with_objects`). Returns the summary's estimated tokens and the context
    estimated after it, its images at ``model``'s rate.

    The request and the reply stay in the record, tagged `turn.SUMMARY_EXCHANGE`, and no provider is
    fed them again. Every provider summarises this way; no backend's own summary is relied on.
    """
    before = turn.context_tokens(history)
    result = await _tool_free(action, session, provider, history, turn.summary_request())
    summary = text_map.with_objects(result.text, engine.load_state(session.episode_id))
    turn.chain(history, turn.summary_turn(summary, point))
    await _record(action, session, history)
    after = turn.context_tokens(history)
    await action.logf(
        "play_episode %s summarised: about %d tokens to %d, from interaction %d",
        session.episode_id, before, after, point,
    )
    return text_map.estimate(summary) // turn.BYTES_PER_TOKEN, after


async def _write_task_note(
    action: a11.Action,
    session: "EpisodeSession",
    provider: str,
    history: list[llm.Interaction],
    closed: int,
) -> str:
    """Record what opens the conversation after subtask ``closed`` as `Subtask.task_note`, and
    return it: the model's own note followed by every observed object with its note and the
    point notes (`text_map.with_objects`).

    That note comes from a tool-free turn closing the subtask's conversation, tagged
    `turn.SUMMARY_EXCHANGE` and `turn.TASK_NOTE`, which falls in the closed subtask's slice.
    """
    text = (await _tool_free(action, session, provider, history, turn.task_note_request())).text
    note = text_map.with_objects(text, engine.load_state(session.episode_id))

    def update(state: episode_state.EpisodeState) -> None:
        state.subtasks[closed].task_note = note

    repository.episodes.update(session.episode_id, update, revise=False)
    await _record(action, session, history)
    await action.logf(
        "play_episode %s task note from subtask %d: %d B", session.episode_id, closed,
        text_map.estimate(note),
    )
    return note


async def _archive_codex_threads(interactions: list[llm.Interaction]) -> None:
    """Archive every Codex thread a play opened through ``codex archive``.

    The episode record keeps the conversation, so the Codex copy leaves Codex's session list.
    A missing CLI or a failed archive leaves that thread in place.
    """
    threads = {
        metadata["thread_id"].decode()
        for interaction in interactions
        if (metadata := interaction.backend_specific_metadata or {}).get(
            llm.BACKEND_METADATA_KEY
        ) == b"codex"
        and metadata.get("thread_id")
    }

    async def archive(thread: str) -> None:
        try:
            process = await asyncio.create_subprocess_exec(
                "codex", "archive", thread,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            return
        await process.wait()

    await asyncio.gather(*(archive(thread) for thread in sorted(threads)))


def _record_model_rounds(
    episode_id: str, state: episode_state.EpisodeState, count: int,
) -> episode_state.EpisodeState:
    """Persist completed rounds without advancing the revision."""
    if count == state.model_tool_call_rounds:
        return state
    engine.record_model_tool_call_rounds(episode_id, count)
    return engine.load_state(episode_id)


def _round_is_complete(
    started: episode_state.EpisodeState,
    latest: episode_state.EpisodeState,
) -> bool:
    """Return whether a provider pass reached a revision-safe controller boundary.

    Reads leave the revision as it was, so a round holds every read before the call that
    changes the episode. A `detect` that adds a word marks the map anew, so the round ends and
    the next turn carries that map.
    """
    advanced = latest.live.captures > started.live.captures
    return (
        advanced
        or latest.revision != started.revision
        or latest.live.detected != started.live.detected
        or latest.finished
    )


async def _round(
    action: a11.Action,
    session: "EpisodeSession",
    provider: str,
    definitions: list[dict[str, Any]],
    history: list[llm.Interaction],
    question: llm.Interaction,
    text: a11.AsyncNode,
    thoughts: a11.AsyncNode,
    pending: dict[str, str],
    allowed: str,
    before: int,
    one_round: bool = False,
) -> turn.TurnResult:
    """Ask the model once, run the tools it names, and return where that round left the run.

    With ``one_round`` the call ends on the first reply's tool results, as a detect pass does.

    One provider call may run planning tools and one observation. The call ends once every
    call of the reply carrying that observation has its result, or once the task in play has
    no round left for another reply: each reply
    spends one round, counted on from ``before``, the episode's rounds before the call. The
    call is fed ``history`` and ``question``, and continues that conversation.
    """
    call = _nested_call(action, session, provider, allowed)
    await action.logf(
        "play_episode %s round text: %d B turn, %d B tools, %d B instructions",
        session.episode_id, turn.text_estimate(question), text_map.estimate(str(definitions)),
        sum(text_map.estimate(str(a11.from_chunk(chunk)))
            for chunk in question.system_instructions),
        level="debug",
    )
    logs = call.get_log_node()
    await _start_call(call, provider, definitions)
    relay = asyncio.create_task(turn.relay_logs(logs, action))

    async def observe(interaction: llm.Interaction) -> None:
        # Recorded here rather than at the end of the round: the dashboard reads the
        # conversation while the round is still running its tools.
        await _observe(interaction, pending, action)
        await _record(action, session, history)

    started = engine.load_state(session.episode_id)
    first = len(history)

    def stop_after(interaction: llm.Interaction) -> bool:
        if turn.pending_calls(history[first:]):
            return False
        latest = engine.load_state(session.episode_id)
        return (
            _round_is_complete(started, latest)
            or not turn.charge_next_reply(session.episode_id, before, history[first:])
        )

    try:
        return await turn.run(
            call,
            history=history,
            question=question,
            text=text,
            thoughts=thoughts,
            on_interaction=observe,
            one_round=one_round,
            stop_after=stop_after,
        )
    finally:
        await turn.drain_logs(relay)


async def _report_verbs(
    action: a11.Action, episode_id: str, reported: int, called: list[str]
) -> list[str]:
    """Give the actions pane one card per record this round wrote that no tool call of the
    round already shows, from `GraphState.log`, one `StepRecord` per call.
    """
    entries = engine.load_state(episode_id).graph.log[reported:]
    return await turn.report_records(action, entries, reported, called)


def _turn_text(
    text: str, images: list[tuple[str, str, bytes]] | None = None,
) -> llm.Interaction:
    """One user turn carrying ``text`` and each ``(label, media type, bytes)`` image after it;
    a turn with several images labels each."""
    content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
    for label, media_type, data in images or []:
        if len(images or []) > 1:
            content.append({"type": "text", "text": f"\n\n{label}:"})
        content.append(turn.image_block(media_type, data))
    return llm.Interaction(
        role=llm.Role.USER,
        content=[a11.to_chunk({"role": "user", "content": content})],
    )


def _recover(move: str, finish: str) -> str:
    """Ask for a stationary observation after repeated moves made no capture, naming the
    setting's ``move`` and ``finish`` tools."""
    return (
        f"Repeated moves produced no new observation. Call `{move}` with "
        f"{'an angle turning' if move == 'step' else 'face left or right'}"
        f" toward remaining unseen coverage; or call `{finish}` when the target is reached."
    )


def _actions_left_none(finish: str) -> str:
    """Ask for the stop once the task in play has spent its robot actions, naming the
    setting's ``finish`` tool."""
    return (
        f"The task's robot actions are spent: call `{finish}` now, answering with the goal or the"
        " place it most likely is."
        " The next round closes the task where the body stands."
    )


async def _observe(
    interaction: llm.Interaction, pending: dict[str, str], action: a11.Action
) -> None:
    """Publish one interaction's stated reason and the completion of each call it closed."""
    explained: set[str] = set()
    reported_inputs: set[str] = set()
    named: list[tuple[str, str, Any]] = []
    # A usage-only interaction carries no content to normalise.
    parts = llm.normalize_interaction(interaction).parts if interaction.content else []
    for part in parts:
        if part.type == llm.NormalizedContentType.TOOL_CALL and part.arguments:
            named.append((part.id or "", part.name or "", part.arguments))
    for block in turn.content_blocks(interaction):
        if (
            block.get("type") == "tool_use"
            and isinstance(block.get("id"), str)
            and isinstance(block.get("name"), str)
        ):
            arguments = block.get("input")
            named.append((block["id"], block["name"], arguments if isinstance(arguments, dict) else {}))
    for call_id, name, arguments in named:
        if arguments and name and call_id and call_id not in reported_inputs:
            await action.log(
                arguments,
                channel="action-input",
                metadata={"a11-child-action": name, "a11-child-call-id": call_id},
            )
            reported_inputs.add(call_id)
        reason = types.call_fields(arguments).get("reason")
        if isinstance(reason, str) and reason.strip() and call_id not in explained:
            await action["thoughts"].put(reason.strip() + "\n\n")
            action["thoughts"].writer.flush()
            explained.add(call_id)
    calls, completed = turn.lifecycle(interaction)
    pending.update(calls)
    for call_id in completed:
        name = pending.pop(call_id, "action")
        await action.log(
            "completed",
            channel="lifecycle",
            metadata={"a11-child-action": name, "a11-child-call-id": call_id},
        )


async def _record(
    action: a11.Action, session: "EpisodeSession", history: list[llm.Interaction]
) -> None:
    """Save the conversation as it stands, leaving the play authoritative over its record."""
    try:
        await session.record(history)
    except Exception as exc:  # noqa: BLE001 -- play remains authoritative
        await action.logf("conversation record skipped: %s", exc)


def _session_for(
    request: play_episode_schema.PlayRequest, house: types.NewEpisode | None,
    settings: types.AgentSettings,
) -> "EpisodeSession":
    """The session to play under ``settings``, refusing an episode on another perception than
    the one ``settings`` fixes.

    Import `agent.episode.session` here because its registry imports this package.
    """
    from agent.episode.session import EpisodeSession  # noqa: PLC0415 -- deferred, see above

    if request.episode_id:
        episode_id = request.episode_id
    elif house is not None:
        _check_perception(house.perception, settings)
        episode_id = engine.open_episode(house).episode_id
    else:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message="play_episode needs either an episode_id or a house to open one in",
        ).to_exception()
    live = engine.load_state(episode_id).live
    _check_perception(live.perception, settings)
    engine.set_round_limit(episode_id, request.max_tool_calls)
    engine.set_settings(episode_id, settings)
    return EpisodeSession(episode_id, store=EpisodeStore(), model_views=True)


def _check_perception(perception: str, settings: types.AgentSettings) -> None:
    """Refuse an episode on another perception than the one ``settings`` fixes."""
    if settings.conflicts_with(perception):
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=f"{settings.name} plays on {settings.perception} perception",
        ).to_exception()


async def _opening_turn_move(action: a11.Action, session: "EpisodeSession") -> str:
    """`move face=around`, or two `step` half turns, for a fresh live body before the first model turn, and its report.

    Every preset takes it, so every model opens on the same survey of its start. It is the
    runner's call, so it spends no model tool call or round. An episode that already holds a
    capture takes none and reports nothing.
    """
    state = engine.load_state(session.episode_id)
    if state.live.captures:
        return ""
    logged = len(state.graph.log)
    with engine.runner_call():
        if state.setting.steps:
            # Two half turns: a step turns at most 180°, and the second leaves the start facing.
            for _ in range(2):
                ports = await session.call_ports(
                    "step", request={"angle": 180, "reason": "survey the start"},
                )
        else:
            ports = await session.call_ports(
                "move", request={"face": "around", "reason": "survey the start"},
            )
    entries = engine.load_state(session.episode_id).graph.log
    await turn.report_records(action, entries[logged:], logged)
    report = ports["report"]
    return report.decode() if isinstance(report, bytes) else str(report)


async def _summarise(session: "EpisodeSession", answer: str) -> play_episode_schema.PlaySummary:
    """The episode's cost and outcome, read back from its own state and its conversation.

    The two token sides are reported apart, since every provider prices them apart.
    `episode_store.total_usage_of` sums them off every call this run made, the finish verifier's included; a run played by a
    provider reporting no usage leaves them unset rather than zero.
    """
    episode = episode_state.load_episode(session.episode_id)
    mission = episode.state.mission
    try:
        usage = episode_store.total_usage_of(
            await session.store.conversation(session.episode_id)
        )
    except Exception:  # noqa: BLE001 -- a summary is not worth failing a finished run
        usage = episode_store.TokenUsage()
    return play_episode_schema.PlaySummary(
        episode_id=session.episode_id,
        steps=episode.steps,
        rooms_visited=len(episode.state.graph.visited_rooms),
        instruction=mission.instruction if mission else None,
        answered_step=mission.answered_step if mission else None,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        reasoning_tokens=usage.reasoning_tokens,
        output_missing_calls=usage.output_missing_calls,
        answer=answer,
    )

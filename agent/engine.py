"""Answer the actions in the types their ports carry.

The verbs, their preconditions and their scoring live in `agent.episode`. This module is the
one surface the actions call: it names an episode by id, runs the domain function, and returns
an `agent.types` value. Every failure leaves as an `a11.Status`, so a caller reading a port
observes the error rather than an exception from three modules down.

Room ids crossing this boundary are display ids. `agent.mapping.nav` holds the mapping.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import math
import re
from collections.abc import Iterator, Sequence

import a11
import pydantic

from a11 import status as a11_status

from agent import sim, types
from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent.benchmarks import metrics
from agent.sim import assets
from agent import state as episode_state
from agent.state import ClosedBy, EpisodeState, NavStateDoc
from agent.episode import evaluation as episode_evaluation
from agent.episode import points, queries, render, steps, verbs
from agent.episode import results as episode_results
from agent.episode import recall as episode_recall
from agent.episode import outcomes as episode_outcomes

def available_houses(houses: list[tuple[str, str]]) -> list[tuple[str, str]]:
    """Restrict HM3D house selection to annotated scenes under the configured asset root."""
    scenes = set(assets.available_scenes())
    return [
        (dataset, house) for dataset, house in houses
        if dataset != "HM3D-Live" or house in scenes
    ]


def record_refusal(episode_id: str, action: str, message: str, because: str) -> None:
    """Record a native action refusal without spending a step or moving the body."""
    episode_dir(episode_id)
    steps.record_refusal(episode_id, action, message, because)


def record_evaluation_outcome(
    episode_id: str,
    outcome: episode_state.EvaluationOutcome,
    *,
    max_tool_calls: int | None = None,
) -> None:
    """Record how a measured run ended and its model-call budget."""
    def update(state: EpisodeState) -> None:
        state.evaluation_outcome = outcome
        if max_tool_calls is not None:
            state.max_tool_calls = max_tool_calls

    episode_dir(episode_id)
    repository.episodes.update(episode_id, update)


def record_context(episode_id: str, context: episode_state.RoundContext) -> None:
    """Append one round's `RoundContext` to `EpisodeState.contexts`. The revision stays."""
    def update(state: EpisodeState) -> None:
        state.contexts.append(context)

    repository.episodes.update(episode_id, update, revise=False)


def record_summary(episode_id: str, summary_tokens: int, after: int) -> None:
    """Mark the latest round's `RoundContext` as followed by a summary that ran
    ``summary_tokens`` long and left ``after`` tokens of context."""
    def update(state: EpisodeState) -> None:
        if state.contexts:
            state.contexts[-1].compacted = True
            state.contexts[-1].summary_tokens = summary_tokens
            state.contexts[-1].after = after

    repository.episodes.update(episode_id, update, revise=False)


def record_model_tool_call_rounds(episode_id: str, count: int) -> None:
    """Keep completed provider rounds beside the episode's success score."""
    def update(state: EpisodeState) -> None:
        state.model_tool_call_rounds = count
        if state.navigation_metrics is not None:
            state.navigation_metrics = metrics.within_budget(
                state, state.navigation_metrics
            )

    episode_dir(episode_id)
    repository.episodes.update(episode_id, update, revise=False)


def record_persistent_conversation(episode_id: str) -> None:
    """Record that the model played the episode in one conversation across rounds."""
    def update(state: EpisodeState) -> None:
        state.persistent_conversation = True

    episode_dir(episode_id)
    repository.episodes.update(episode_id, update)


def record_area_hues(episode_id: str, floor: int, hues: dict[str, str]) -> None:
    """Record the hue each area of ``floor`` filled the model's map with, so it keeps it."""
    def update(state: EpisodeState) -> None:
        state.live.area_hues[floor] = dict(hues)

    if load_state(episode_id).live.area_hues.get(floor) != hues:
        repository.episodes.update(episode_id, update, revise=False)


def record_subtask_conversation(episode_id: str, count: int, closed: int | None = None) -> None:
    """Mark a chained episode's conversation at ``count`` interactions as a subtask boundary.

    ``count`` ends subtask ``closed`` where it has closed, and starts the active subtask where
    it is open and is not ``closed``. A single-task episode is left as it is.
    """
    def update(state: EpisodeState) -> None:
        if not state.subtasks:
            return
        if closed is not None and (end := state.subtasks[closed].end) is not None:
            end.interactions = count
        active = state.subtasks[state.active_subtask]
        if state.active_subtask != closed and active.start is not None and active.end is None:
            active.start.interactions = count

    episode_dir(episode_id)
    repository.episodes.update(episode_id, update, revise=False)


#: Set by `runner_call` while the play runner, not the model, calls a verb.
RUNNER_CALL: ContextVar[bool] = ContextVar("agent_runner_call", default=False)


@contextmanager
def runner_call() -> Iterator[None]:
    """Mark the verb calls under it as the runner's, which `count_tool_call` leaves uncounted."""
    token = RUNNER_CALL.set(True)
    try:
        yield
    finally:
        RUNNER_CALL.reset(token)


#: Per episode, the calls of its latest reply: the reply's round, the `call_key` of each call
#: since, and whether a repeat has closed the reply to further calls.
_REPLY_CALLS: dict[str, tuple[int, set[str], list[bool]]] = {}


def call_key(name: str, request: pydantic.BaseModel) -> str:
    """A play call's identity: its tool and every field of its request but the episode and the
    reason."""
    return name + request.model_dump_json(exclude={"episode_id", "reason"})


def count_tool_call(episode_id: str, call: str = "") -> None:
    """Count one play verb call as it starts, the episode's `EpisodeState.model_tool_calls`.

    A subtask's `finish` is counted before it closes the subtask, so the subtask's closing
    counters hold its own stop. A call under `runner_call` counts nothing. A call once the
    episode has finished is refused and not counted, so a reply repeating a call cannot keep
    the run busy. So is a call whose ``call`` key equals an earlier call's in the same reply,
    and every call of that reply after it: a reply that names one call twice has stopped
    planning and repeats it. Only a model-played episode, whose
    `EpisodeState.model_tool_call_rounds` is set, has replies.
    """
    if RUNNER_CALL.get():
        return

    def update(state: EpisodeState) -> None:
        if state.finished:
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message="the episode is finished; it accepts no further call",
            ).to_exception()
        if call and state.model_tool_call_rounds is not None:
            held = _REPLY_CALLS.get(episode_id)
            if held is None or held[0] != state.model_tool_call_rounds:
                held = _REPLY_CALLS[episode_id] = (state.model_tool_call_rounds, set(), [False])
            if held[2][0] or call in held[1]:
                held[2][0] = True
                raise a11.Status(
                    code=a11.StatusCode.FAILED_PRECONDITION,
                    message="this reply repeats an earlier call of its own; that call and every "
                    "later call of the reply are refused, and the earlier results stand",
                ).to_exception()
            held[1].add(call)
        state.model_tool_calls += 1

    episode_dir(episode_id)
    repository.episodes.update(episode_id, update, revise=False)


@contextmanager
def call(episode_id: str, action: str) -> Iterator[None]:
    """Hold ``action`` open as `GraphState.call` while the block runs, so every verb the call
    composes writes the one `StepRecord` it owns. The revision stays."""
    def opened(state: EpisodeState) -> None:
        state.graph.call = episode_state.OpenCall(action=action, start=len(state.graph.log))

    def closed(state: EpisodeState) -> None:
        state.graph.call = None

    repository.episodes.update(episode_id, opened, revise=False)
    try:
        yield
    finally:
        repository.episodes.update(episode_id, closed, revise=False)


@contextmanager
def refusals(episode_id: str, action: str, because: str) -> Iterator[None]:
    """Record a refusal the block raises before any verb of the open call recorded one, such
    as a refused note, and raise it on; a verb that refuses records its own."""
    try:
        yield
    except a11_status.StatusException as refused:
        state = load_state(episode_id)
        if state.graph.call is not None and len(state.graph.log) == state.graph.call.start:
            record_refusal(episode_id, action, refused.status.message, because)
        raise


def check_live_walk(state: EpisodeState, destination: str, name: str = "") -> None:
    """Require an observation after exploration and new evidence for a blocked retry.

    Two blocked attempts at one destination within half a metre require a capture or a
    different approach before another retry. Repeated stopped endpoints within 0.25 m
    require another approach unless a call adds instances or surveyed floor cells. A walk is
    the record whose `NavigationProgress` is a walk's, a `move` that walked. A refusal
    names the destination as ``name``, the target as the model wrote it, where one is given.
    """
    name = name or destination
    message = ""
    if state.live.observation_required:
        message = "Call move with face left, right, up or down before walking again."
    else:
        blocked = 0
        for entry in reversed(state.graph.log):
            if entry.refused or not _walked(entry):
                continue
            if entry.capture != state.live.captures:
                break
            if (
                entry.progress
                and entry.progress.destination == destination
                and entry.progress.status == "blocked"
                and entry.pose
                and state.live.position
                and math.dist(entry.pose, state.live.position) < 0.55
            ):
                blocked += 1
        if blocked >= 2:
            message = (
                f"The approach to {name} was blocked twice from this position."
                " Look for new evidence or move to a different approach before retrying."
            )
    if not message:
        stalled = 0
        for entry in reversed(state.graph.log):
            if entry.refused:
                continue
            progress = entry.progress
            if progress and (
                (progress.new_instances or 0) > 0 or (progress.new_surveyed_cells or 0) > 0
            ):
                break
            if not _walked(entry):
                continue
            if (
                not progress or progress.destination != destination
                or progress.status not in {"blocked", "observation_required"}
                or not entry.pose or not state.live.position
                or math.dist(entry.pose, state.live.position) >= 0.25
            ):
                break
            stalled += 1
            if stalled == 2:
                message = (
                    f"The approach to {name} made less than 0.25 m of progress"
                    " across repeated attempts and gained no evidence."
                    " Choose a different viewpoint or destination before retrying."
                )
                break
    if message:
        raise a11.Status(code=a11.StatusCode.FAILED_PRECONDITION, message=message).to_exception()


def _walked(entry: episode_state.StepRecord) -> bool:
    """Whether ``entry`` records a walk, by the progress its walk left."""
    return entry.progress is not None and entry.progress.action == "walk"


def pinned_episode() -> str | None:
    """The episode the current context is bound to, or ``None``."""
    return episode_state.PINNED.get()


@contextmanager
def pinned(episode_id: str) -> Iterator[None]:
    """Bind this context to ``episode_id``, so every call under it acts on that episode."""
    token = episode_state.PINNED.set(episode_id)
    try:
        yield
    finally:
        episode_state.PINNED.reset(token)


def episode_dir(episode_id: str) -> Path:
    """The directory holding one episode, checked to exist and to be the one in scope.

    """
    episode_id = episode_id.replace("/", "-")
    if not episode_id or episode_id.startswith("."):
        played = pinned_episode()
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=(
                f"not an episode id: {episode_id!r}."
                + (f" This episode is {played!r}." if played else "")
                + " An id is `<dataset>-<house>-<run>`; the navigation state's GT line names"
                " the house on disk and is never the id."
            ),
        ).to_exception()
    bound = episode_state.PINNED.get()
    if bound is not None and episode_id != bound:
        raise a11.Status(
            code=a11.StatusCode.PERMISSION_DENIED,
            message=(
                f"this session plays {bound!r}, so it cannot act on {episode_id!r}."
                f" Send {bound!r}."
            ),
        ).to_exception()
    path = episode_state.episode_dir(episode_id)
    if not repository.episodes.exists(episode_id):
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=(
                f"no episode {episode_id!r}"
                + (
                    f" -- this episode is {played!r}."
                    if (played := pinned_episode())
                    else ". Start one with the new_episode action."
                )
            ),
        ).to_exception()
    return path


def load_state(episode_id: str) -> EpisodeState:
    """The episode's record."""
    episode_dir(episode_id)
    try:
        return repository.episodes.read_state(episode_id)
    except Exception as exc:
        raise a11.Status(
            code=a11.StatusCode.DATA_LOSS, message=f"cannot load episode {episode_id!r}: {exc}"
        ).to_exception() from exc


def read_live(episode_id: str) -> EpisodeState:
    """The episode's record, once its house is known to carry per-floor grids.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` for a house whose per-floor grids were never
            materialized. Captures and routes use those grids for cell assignment.
    """
    state = load_state(episode_id)
    if not world.live_map_grids(state.dataset, state.house, state.body):
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=(
                f"{state.dataset}/{state.house} carries no live_map_grids. Materialize it with"
                " `python scripts/datasets/hm3d.py materialize`."
            ),
        ).to_exception()
    return state


def display_id(episode_id: str, raw_room: str | None) -> str | None:
    """A raw dataset room id as the display id a player sees."""
    if not raw_room:
        return None
    try:
        return nav.room_display_id(load_state(episode_id), raw_room)
    except Exception as exc:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL, message=f"cannot name room {raw_room!r}: {exc}"
        ).to_exception() from exc


def look(
    episode_id: str, *, record: bool = True, pitch_degrees: float = 0.0,
    direction: str = "ahead", reason: str = "", cost: int = 1,
) -> tuple[episode_outcomes.LookOutcome, NavStateDoc]:
    """Reveal one look and return its result and committed navigation view.

    ``cost`` is the steps the look spends, 0 where it closes a `move` that walked.
    """
    result = steps.apply_typed(
        episode_id,
        "look",
        reason,
        lambda state: verbs.look(
            state, episode_id=episode_id, record=record,
            pitch_degrees=pitch_degrees, direction=direction, reason=reason,
            steps=cost,
        ),
    )
    return result, view(episode_id)


def _sweep_outcome(
    parts: list[episode_outcomes.LookOutcome], captured: bool,
) -> episode_outcomes.LookOutcome:
    """Combine one body sweep's captures into its single observation result, each node named
    as the latest capture naming it does."""
    def nodes(field: str) -> list[episode_outcomes.RevealedNode]:
        unique = {}
        for part in parts:
            for node in getattr(part, field):
                unique[node.id or node.label] = node
        return list(unique.values())

    def total(field: str) -> int | None:
        values = [getattr(part, field) for part in parts]
        return sum(value for value in values if value is not None) if any(
            value is not None for value in values
        ) else None

    glimpses = [part.glimpse for part in parts if part.glimpse is not None]
    return episode_outcomes.LookOutcome(
        room=parts[-1].room,
        revealed=nodes("revealed"),
        elsewhere=nodes("elsewhere"),
        visible=nodes("visible"),
        new_instances=total("new_instances"),
        new_surveyed_cells=total("new_surveyed_cells"),
        pose_repeated=not captured and any(part.pose_repeated for part in parts),
        glimpse=glimpses[-1] if glimpses else None,
    )


def look_sweep_degrees(state: EpisodeState, direction: str) -> float:
    """Choose the sensor-derived sweep angle for a relative look."""
    return queries.look_sweep_degrees(state, direction)


def sweep_look(
    episode_id: str, turns: Sequence[float], direction: str, reason: str = "",
    *, cost: int = 1,
) -> tuple[episode_outcomes.LookOutcome, NavStateDoc, episode_outcomes.Rotated]:
    """Rotate by each of ``turns`` and capture after each, in a single episode transaction.

    A sweep that captured spends ``cost`` steps, 0 where it closes a `move` that walked.

    A capture from a pose already captured adds nothing, so a sweep may turn back over its
    own headings. The last new capture re-segments the floor and renders the preview; on an
    episode with `LiveState.reveal`, every capture renders and keeps its frames
    for `reveal` to show.
    """
    captures = len(turns)
    if captures < 1:
        raise ValueError("a look sweep needs at least one capture")
    # `agent.sim.session` imports `baselines`, which import this module.
    from agent.sim import session as live_session  # noqa: PLC0415

    rotations: list[episode_outcomes.Rotated] = []

    def apply(state: EpisodeState) -> tuple[EpisodeState, episode_outcomes.LookOutcome]:
        before_captures = state.live.captures
        stop = live_session.frontier_stop(state)
        start = sim.heading_of(state.live.rotation) or 0.0
        headings = [start + math.radians(sum(turns[:index + 1])) for index in range(captures)]
        fresh = verbs.new_headings(state, headings)
        final = max((index for index, new in enumerate(fresh) if new), default=captures - 1)
        parts: list[episode_outcomes.LookOutcome] = []
        rendered: set[str] = set()
        last: set[str] = set()
        for index, increment in enumerate(turns):
            state, rotated = verbs.rotate(state, increment)
            if rotated.status is not None and not rotated.status.is_ok():
                raise rotated.status.to_exception()
            rotations.append(rotated)
            capture_before = state.live.captures
            rebuilds = index == final
            state, outcome = verbs.look(
                state,
                episode_id=episode_id,
                record=False,
                direction=direction if index == captures - 1 else "ahead",
                reason=reason,
                rebuild_topology=rebuilds,
                preview=index == final or state.live.reveal,
            )
            parts.append(outcome)
            if state.live.captures > capture_before:
                latest = live_session.latest_capture(episode_id)
                if latest is not None and latest.sequence == state.live.captures:
                    last = set(live_session.visible_instance_ids(state, latest.capture))
                    rendered.update(last)
        captured = state.live.captures > before_captures
        result = _sweep_outcome(parts, captured)
        if captured:
            live_session.record_gain(state, stop)
        if captured:
            state.graph.spend(
                "look",
                render.look(result),
                steps=cost,
                because=reason,
                progress=episode_state.NavigationProgress(
                    action="look",
                    destination=direction,
                    new_instances=result.new_instances,
                    new_surveyed_cells=result.new_surveyed_cells,
                ),
                pose=state.live.position,
                heading=verbs.facing(state),
                in_view=live_session.nodes_for(state, rendered),
                in_view_now=live_session.nodes_for(state, last),
                capture=state.live.captures,
                trail=len(state.live.pose_history),
            )
        return state, result

    result = steps.apply_typed(
        episode_id, "look", reason, apply,
    )
    state = load_state(episode_id)
    live_session.remember_pose(
        episode_id,
        live_session.LivePose(
            position=list(state.live.position or []),
            rotation=list(state.live.rotation or []),
            heading=rotations[-1].heading,
            floor_index=state.live.floor_index or 0,
            room=state.graph.location,
            walking=False,
        ),
    )
    return result, state.view(), rotations[-1]


def look_toward(
    episode_id: str, direction: str, reason: str = "", cost: int = 1,
) -> tuple[episode_outcomes.LookOutcome, NavStateDoc, episode_outcomes.Rotated | None]:
    """One `look` facing ``direction``, with the rotation where it turned the body.

    A turn or an aim sweeps the body, capturing every `sim.TURN_CAPTURE_DEGREES`; around
    is `around_look`; up and down tilt the camera by `sim.LOOK_PITCH_DEGREES`. The look
    spends ``cost`` steps.
    """
    state = load_state(episode_id)
    if direction == "around":
        return around_look(episode_id, reason, cost=cost)
    degrees = look_sweep_degrees(state, direction)
    if degrees:
        return turn_look(episode_id, degrees, direction, reason, cost=cost, state=state)
    pitch_degrees = {
        "up": sim.LOOK_PITCH_DEGREES,
        "down": -sim.LOOK_PITCH_DEGREES,
    }.get(direction, 0.0)
    return (*look(
        episode_id, pitch_degrees=pitch_degrees, direction=direction, reason=reason, cost=cost,
    ), None)


def turn_look(
    episode_id: str, degrees: float, direction: str, reason: str = "", *, cost: int = 1,
    state: EpisodeState | None = None,
) -> tuple[episode_outcomes.LookOutcome, NavStateDoc, episode_outcomes.Rotated]:
    """`sweep_look` turning ``degrees``, left positive, capturing every
    `sim.TURN_CAPTURE_DEGREES`; a turn under half that captures once where it ends.

    A record counting `LiveState.actions` turns the nearest whole number of
    `sim.TURN_ANGLE_DEG` turns, none under half of one. ``state`` is the record the caller
    already read.
    """
    state = state or load_state(episode_id)
    if state.live.actions is not None:
        degrees = round(degrees / sim.TURN_ANGLE_DEG) * sim.TURN_ANGLE_DEG
    captures = max(1, round(abs(degrees) / sim.TURN_CAPTURE_DEGREES))
    return sweep_look(episode_id, [degrees / captures] * captures, direction, reason, cost=cost)


def face_look(
    episode_id: str, point: list[float], direction: str, reason: str = "", *, cost: int = 1,
) -> tuple[episode_outcomes.LookOutcome, NavStateDoc, episode_outcomes.Rotated]:
    """`turn_look` turning the body from its heading to face the world ``point``.

    ``direction`` names the target in the record. A point under the body keeps its heading.
    """
    state = load_state(episode_id)
    body = list(state.live.position or [])
    heading = sim.heading_of(state.live.rotation) or 0.0
    if len(body) < 3 or math.hypot(point[0] - body[0], point[2] - body[2]) < 1e-6:
        aim = heading
    else:
        aim = math.atan2(point[0] - body[0], point[2] - body[2])
    turned = (aim - heading + math.pi) % (2.0 * math.pi) - math.pi
    return turn_look(episode_id, math.degrees(turned), direction, reason, cost=cost, state=state)


def fan_look(
    episode_id: str, reason: str = "", *, cost: int = 1,
) -> tuple[episode_outcomes.LookOutcome, NavStateDoc, episode_outcomes.Rotated]:
    """One `look` sweeping `sim.FAN_DEGREES` either side of the current heading.

    The body turns right to the fan's edge, then left to the other edge, capturing every
    `sim.TURN_CAPTURE_DEGREES`, and ends facing that left edge.
    """
    step = sim.TURN_CAPTURE_DEGREES
    side = max(1, round(sim.FAN_DEGREES / step))
    return sweep_look(
        episode_id, [-step] * side + [step] * (2 * side), "fan", reason, cost=cost,
    )


def around_look(
    episode_id: str, reason: str = "", *, cost: int = 1,
) -> tuple[episode_outcomes.LookOutcome, NavStateDoc, episode_outcomes.Rotated]:
    """One `look` turning the body a full circle to the left, capturing every
    `sim.TURN_CAPTURE_DEGREES`, and ending at the heading it started from."""
    step = sim.TURN_CAPTURE_DEGREES
    return sweep_look(
        episode_id, [step] * round(360.0 / step), "around", reason, cost=cost,
    )


# ── Read-only verbs ─────────────────────────────────────────────────────────


def recall(episode_id: str, entries: list[str], radius: float) -> types.Recall:
    """What each target or bare category in ``entries`` reads on the body's floor.

    ``radius`` bounds, in metres, the objects and frontiers a point lists and the objects a
    frontier or link lists.
    """
    return episode_recall.recall(load_state(episode_id), entries, radius)


def note(episode_id: str, notes: dict[str, str], reason: str) -> list[str]:
    """Record the revisable notes a `note` carries, before the call runs, and
    return a line for each one set, cleared, skipped or refused.

    ``notes`` maps a target to a short note; an empty note clears it. An area ``A<n>`` takes
    its purpose as a label, `GraphState.area_names`, skipped where it names no segmented area,
    holds no letters or digits, or the setting shows no areas. An object, a point or a frontier resolves through
    `points.resolve_offered`, which refuses a kind the episode's setting does not accept, and
    its note lands in `GraphState.object_notes`, `point_notes` or `frontier_notes` with
    ``reason``, the call's own. A note costs no step and writes no record: the call's record
    carries the lines in its report. The revision stays, as no surveyed fact changes.

    Raises:
        StatusException: ``INVALID_ARGUMENT`` for notes sent to an episode whose setting
            leaves ``notes`` out.
    """
    if not notes:
        return []
    setting = load_state(episode_id).setting
    if "notes" not in setting.tools:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=f"{setting.name} takes no notes",
        ).to_exception()

    def apply(state: EpisodeState) -> list[str]:
        lines = []
        for key, text in notes.items():
            key = points.area_id(key)
            raw = nav.resolve_room_display_id(state, key)
            if raw is not None or re.fullmatch(r"A\d+", key.strip()):
                line = (_label_area(state, key, raw, text, reason) if state.setting.accepts("area")
                        else f"note skipped: {key.strip()!r} names an area, which"
                             f" {state.setting.name} does not show")
            else:
                line = _note(state, key, " ".join(text.replace('"', "'").split()), reason)
            if line:
                lines.append(line)
        landed = [line for line in lines
                  if not line.startswith(("note skipped", "note refused", "notes skipped"))]
        if landed:
            state.graph.mark("note")
        return lines

    return repository.episodes.update(episode_id, apply, revise=False).result


def _label_area(state: EpisodeState, area: str, raw: str | None, name: str, reason: str) -> str:
    """Set or clear an area's purpose; the line `note` returns, or "" for nothing cleared."""
    segmented = {live_area.id for floor in state.live.areas.values() for live_area in floor}
    slug = re.sub(r"[^a-z0-9]+", "_", name.strip().casefold()).strip("_")
    if raw is None or raw not in segmented:
        return f"note skipped: {area!r} is not an observed area"
    if name.strip() and not slug:
        return f"note skipped: {name!r} needs letters or digits"
    if not slug:
        cleared = state.graph.area_names.pop(raw, None) is not None
        return f"cleared note for {nav.room_display_id(state, raw)}" if cleared else ""
    previous = state.graph.area_names.get(raw)
    if previous is not None and previous.name == name.strip():
        alias = previous.alias
    else:
        index = 1
        while f"{slug}_{index}" in state.graph.area_aliases:
            index += 1
        alias = f"{slug}_{index}"
        state.graph.area_aliases[alias] = raw
    state.graph.area_names[raw] = episode_state.AreaName(
        alias=alias, name=name.strip(), reason=reason,
    )
    return points.area_name(state, raw)


def _note(state: EpisodeState, key: str, note: str, reason: str) -> str:
    """Set or clear the note on an object, a point or a frontier; the line `note` returns,
    or "" for nothing cleared."""
    try:
        target = points.resolve_offered(state, key)
    except a11_status.StatusException as error:
        refused = error.status.code == a11.StatusCode.INVALID_ARGUMENT
        return f"note {'refused' if refused else 'skipped'}: {error.status.message}"
    graph = state.graph
    if target.kind == "point":
        floor = state.live.floor_index or 0
        kept = [
            mark for mark in graph.point_notes
            if mark.floor_index != floor or points.point_text(state, mark.position) != target.ref
        ]
        cleared = len(kept) < len(graph.point_notes)
        if note:
            kept.append(episode_state.PointNote(
                note=note, reason=reason, floor_index=floor, position=list(target.point),
            ))
        graph.point_notes = kept
    elif target.kind in {"object", "frontier"}:
        held = graph.object_notes if target.kind == "object" else graph.frontier_notes
        key_id = target.node_id if target.kind == "object" else target.opening
        cleared = held.pop(key_id, None) is not None
        if note:
            held[key_id] = episode_state.Note(note=note, reason=reason)
    else:
        return f"note skipped: {target.ref} takes no note"
    if note:
        return points.with_note(target.ref, note)
    return f"cleared note for {target.ref}" if cleared else ""


def path(episode_id: str, to: str, source: str = "here") -> types.FloorRoute:
    """The shortest floor-grid route from the current pose or a named approach."""
    return visible_route(load_state(episode_id), to, source)


def visible_route(
    state: EpisodeState, to: str, source: str = "here", closest: bool = False,
) -> types.FloorRoute:
    """Plan against the supplied snapshot, shared by queries and live walking.

    ``closest`` ends an otherwise unroutable object at the reached surveyed floor nearest it.
    """
    return queries.VisiblePaths(state, source).route(to, closest=closest)


def observe_walk(state: EpisodeState, episode_id: str) -> episode_outcomes.LookOutcome:
    """Fold a walk's terminal capture, level and facing the way the body faces."""
    _state, outcome = verbs.look(state, episode_id, record=False)
    return outcome


def view(episode_id: str) -> NavStateDoc:
    """The fog-of-war view as structure."""
    state = load_state(episode_id)  # raises NOT_FOUND, which a caller acts on
    try:
        return state.view()
    except Exception as exc:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL, message=f"state failed on {episode_id!r}: {exc}"
        ).to_exception() from exc


def evaluate(episode_id: str) -> episode_evaluation.Evaluation:
    """Score the graph this episode built against its house's ground truth.

    Reads the ground truth whole, so it is offered to a dashboard and never to a playing model.
    """
    return episode_evaluation.evaluate(load_state(episode_id), episode_id)


# ── Lifecycle ───────────────────────────────────────────────────────────────


def open_episode(spec: types.NewEpisode) -> types.EpisodeOpened:
    """Materialize a house, save a fresh episode and return its opening view."""
    try:
        episode_id, state = steps.open_episode(
            dataset=spec.dataset,
            house=spec.house,
            seed=spec.seed,
            instruction=spec.instruction,
            episode_id=spec.episode_id,
            floor_index=spec.floor_index,
            tag=spec.tag,
            batch_seed=spec.batch_seed,
            benchmark_episode=spec.benchmark_episode,
            camera_rig=spec.camera_rig,
            perception=spec.perception,
        )
    except a11_status.StatusException:
        # A refused room or goal already carries its own code and message.
        raise
    except Exception as exc:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION, message=f"cannot start an episode: {exc}"
        ).to_exception() from exc
    return types.EpisodeOpened(
        episode_id=episode_id,
        dataset=state.dataset,
        house=state.house,
        floor_index=state.live.floor_index,
        mission=state.mission,
        report=state.view().render(),
    )


def set_settings(episode_id: str, settings: types.AgentSettings) -> None:
    """Record the setting an episode is played under, `EpisodeState.settings`, whether it
    offers `reveal`, `LiveState.reveal`, and start counting its executed robot actions,
    `LiveState.actions`, from what its motion so far amounts to."""
    def change(current: EpisodeState) -> None:
        current.settings = settings.model_copy(deep=True)
        current.live.reveal = "reveal" in settings.tools
        if current.live.actions is None:
            current.live.actions = metrics.actions_taken(current)

    repository.episodes.update(episode_id, change, revise=False)


def record_reveal(
    episode_id: str, shown: dict[str, int], line: str, because: str,
    value: types.Revealed, report: str,
) -> None:
    """Record one `reveal` call, by `steps.apply_reveal`.

    ``shown`` maps each object node id a frame showed to the capture it came from; ``line``
    is the call's log line, ``value`` the frames it chose and ``report`` its text. The
    revision stays, as for `record_read`: the viewed mark is read by scoring alone, so a
    provider pass continues past a reveal.
    """
    def change(current: EpisodeState) -> None:
        if current.finished:
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message="reveal needs an unfinished episode",
            ).to_exception()
        steps.apply_reveal(current, shown, line, because)
        current.graph.log[-1].report = report
        current.graph.log[-1].value = value.model_copy(deep=True)

    repository.episodes.update(episode_id, change, revise=False)


def record_read(episode_id: str, value: types.Routes | types.Recall, report: str,
                because: str) -> None:
    """Record one `path` or `recall` call as a record costing no step, carrying ``value`` and
    ``report``, the text it answered with. The revision stays, since a read changes no fact
    of the episode; a finished episode records nothing."""
    def change(current: EpisodeState) -> None:
        if current.finished:
            return
        current.graph.spend(
            value.action, f"{value.action} " + "; ".join(report.splitlines()), steps=0,
            because=because, capture=current.live.captures,
            pose=list(current.live.position or []) or None,
        )
        current.graph.log[-1].report = report
        current.graph.log[-1].value = value.model_copy(deep=True)

    repository.episodes.update(episode_id, change, revise=False)


def set_round_limit(episode_id: str, max_tool_calls: int | None) -> None:
    """Record the run's round limit, None for none."""
    def change(current: EpisodeState) -> None:
        current.max_tool_calls = max_tool_calls

    repository.episodes.update(episode_id, change, revise=False)


def detect(episode_id: str, words: list[str], because: str) -> types.Detected:
    """Add ``words`` to the episode's detector vocabulary, by `steps.add_vocabulary`, and
    record the call as a record costing no step.

    Every capture after the call searches for an added word. The revision stays, since nothing
    observed changes, so a provider pass continues past it. An episode off detector perception
    or finished refuses with FAILED_PRECONDITION.
    """
    def change(current: EpisodeState) -> types.Detected:
        if current.finished or current.live.perception != "detector":
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message="detect needs an unfinished episode on detector perception",
            ).to_exception()
        value = types.Detected(words=steps.add_vocabulary(current, words, named=True))
        report = value.render()
        current.graph.spend(
            "detect", "detect " + "; ".join(report.splitlines()), steps=0,
            because=because, capture=current.live.captures,
            pose=list(current.live.position or []) or None,
        )
        current.graph.log[-1].report = report
        current.graph.log[-1].value = value.model_copy(deep=True)
        return value

    return repository.episodes.update(episode_id, change, revise=False).result


def record_report(
    episode_id: str, start: int, report: str, value: types.CallValue | None = None,
    because: str = "",
) -> None:
    """Keep ``report``, the text a call answered the model with, and ``value``, the structured
    value it renders, on the newest record the call wrote.

    ``start`` is the length of `GraphState.log` before the call. An open `call` that wrote no
    record, such as a turn the body already faced, gets a zero-step one here, carrying the
    call's ``because``; any other call that wrote none keeps nothing. The revision stays, since
    the episode's facts do not change.
    """
    def change(current: EpisodeState) -> None:
        if len(current.graph.log) <= start and current.graph.call is not None:
            current.graph.spend(
                current.graph.call.action, report.split("\n", 1)[0], steps=0, because=because,
                capture=current.live.captures, pose=list(current.live.position or []) or None,
            )
        if len(current.graph.log) > start:
            current.graph.log[-1].report = report
            if value is not None:
                current.graph.log[-1].value = value.model_copy(deep=True)

    repository.episodes.update(episode_id, change, revise=False)


def _record_walk_target(episode_id: str, start: int, **fields: bool) -> None:
    """Set ``fields`` of `NavigationProgress` on the record a call wrote after ``start``
    where it walked. ``start`` is the length of `GraphState.log` before the call. The revision
    stays."""
    def change(current: EpisodeState) -> None:
        walked = next((entry for entry in current.graph.log[start:] if _walked(entry)), None)
        if walked is not None:
            for name, value in fields.items():
                setattr(walked.progress, name, value)

    repository.episodes.update(episode_id, change, revise=False)


def record_target_rendered(episode_id: str, start: int, rendered: bool) -> None:
    """Keep on the record a call wrote after ``start``, where it walked, whether the capture
    that turned to face its object, taken after the walk, showed it, as
    `NavigationProgress.target_rendered`."""
    _record_walk_target(episode_id, start, target_rendered=rendered)


def record_target_shown(episode_id: str, start: int, shown: bool) -> None:
    """Keep on the record a call wrote after ``start``, where it walked, whether `reveal`
    showed its object, as `NavigationProgress.target_shown`."""
    _record_walk_target(episode_id, start, target_shown=shown)


def finish(
    episode_id: str,
    because: str,
    answers: list[str] | None = None,
    *,
    require_approach: bool = True,
    next_step: str = "",
    closed_by: ClosedBy = "model",
) -> episode_outcomes.FinishOutcome:
    """End the episode, recording the nodes the caller names as answering its instruction.

    ``require_approach`` defaults to graph play's strict live-object completion radius. A
    baseline may disable it to terminate and retain an unsuccessful attempted answer.
    ``next_step`` is where a player giving up would go next, kept as `Mission.next_step`.
    ``closed_by`` names a controller ending the task in the player's place, `Mission.closed_by`.
    """
    episode_dir(episode_id)
    try:
        result = steps.finish(
            episode_id, because, answers, require_approach=require_approach,
            next_step=next_step, closed_by=closed_by,
        )
    except a11_status.StatusException:
        # A refused answer already carries its own code and message.
        raise
    except Exception as exc:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL, message=f"finish failed on {episode_id!r}: {exc}"
        ).to_exception() from exc
    return result

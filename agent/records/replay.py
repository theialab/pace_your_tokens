"""Reconstruct what an episode knew on each of its steps.

Every `StepRecord` carries the graph facts as its call ended: the area, the visit order, the
walked edges, the area names, the capture count and the trail length. A step is rebuilt from
its own entry, and the archived captures name what it had seen by then.

``new_ids`` is a delta rather than a snapshot. It holds what became known this step, so a reader
folds the ids forward once per episode.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent import types
from agent.mapping import nav, visual_memory
from agent.sim import session
from agent import state as episode_state
from agent.state import EpisodeState, GraphState, LiveState, StepRecord

class ReplayStep(BaseModel):
    """One step's view of the house."""

    step: int
    action: str | None = Field(default=None, exclude_if=lambda v: v is None)
    call_id: str = Field(
        default="",
        description=(
            "The model tool call this step is. A call writes one entry, so one step; several"
            " steps never share one. Empty on the opening"
            " step and on an entry no timed call brackets."
        ),
        exclude_if=lambda v: not v,
    )
    result: str = Field(
        default="", exclude_if=lambda v: not v,
        description=(
            "The text the call answered the model with (`StepRecord.report`); empty on a record"
            " that keeps none. The engine's own line never stands in for it."
        ),
    )
    reason: str = Field(
        default="",
        description="The action reason recorded with this step.",
        exclude_if=lambda v: not v,
    )
    kind: str | None = Field(
        default=None,
        description="The row's display label: its action, or ``declined`` for a refused call.",
        exclude_if=lambda v: v is None,
    )
    phases: list[episode_state.CallPhase] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="The verbs the step's call ran, in order (`StepRecord.phases`).",
    )
    subtask: int | None = Field(
        default=None,
        description=(
            "A chained episode's subtask in play at this step, an index into"
            " `EpisodeState.subtasks`. The `finish` closing a subtask belongs to it."
        ),
        exclude_if=lambda v: v is None,
    )
    location: str = Field(description="The raw room id the step ended in, as a node carries it.")
    room: str = Field(
        default="",
        description="The same room by display id, which is what the episode's own view calls it.",
    )
    areas: dict[str, str] = Field(
        default_factory=dict,
        description="Display area ids mapped to the raw room ids carried by graph nodes.",
    )
    new_ids: list[str] = Field(
        default_factory=list,
        description="Ids that became known this step, raw. A delta over the previous step.",
        exclude_if=lambda v: not v,
    )
    path: list[str] = Field(
        default_factory=list,
        description=(
            "Raw ids of the rooms this step's walk entered, in order. A walk crosses rooms it"
            " does not stop in, and this is the route drawn across the graph."
        ),
        exclude_if=lambda v: not v,
    )
    in_view: list[str] = Field(
        default_factory=list,
        description=(
            "Graph node ids the capture behind this step rendered. Empty on a step with no"
            " capture and on a house with no sensors, where nothing is out of view."
        ),
        exclude_if=lambda v: not v,
    )
    capture: int = Field(
        default=0,
        description=(
            "Captures taken by the end of this step. Folding the stored captures up to it"
            " draws the survey as the step left it, and its own frames are read at it."
        ),
        exclude_if=lambda v: not v,
    )
    poses: list[list[float]] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "The walked route this step added, in world metres. A reader appends them to the"
            " trail. Empty on a step that moved no body, which leaves ``pose`` as the step's one"
            " point."
        ),
    )
    area_names: dict[str, str] = Field(
        default_factory=dict,
        description="Raw live area id to its model-authored name at this step.",
        exclude_if=lambda value: not value,
    )
    pose: list[float] | None = Field(
        default=None,
        description="Where the body stood after the step, ``[x, y, z]`` in world metres.",
        exclude_if=lambda v: v is None,
    )
    heading: float | None = Field(
        default=None,
        description="The direction it faced, in radians in the world's XZ plane.",
        exclude_if=lambda v: v is None,
    )


class Replay(BaseModel):
    """One episode's steps."""

    episode_id: str
    dataset: str
    house: str
    seed: int
    steps: list[ReplayStep] = Field(default_factory=list)
    missing_facts: list[str] = Field(
        default_factory=list,
        description="Replay facts absent from native persisted call history.",
        exclude_if=lambda value: not value,
    )


class _LiveSight:
    """What a live episode's captures rendered, in the node ids the drawn graph carries.

    Each archived capture holds the instance ids it rendered. An instance id is stable, while a
    node's ``<room>/<label>`` id moves as the survey re-segments its rooms, so folding the
    archive and mapping once against the final state names nodes the graph still holds.
    `agent.sim.session.nodes_for` is that mapping, the one ``in_view`` takes for a
    live view cone.

    A `move` folds the captures of its walk and of its closing turn, so the fold grows on
    every step that captured.
    """

    def __init__(self, episode_id: str, state: EpisodeState) -> None:
        self._state = state
        self._captures = {
            int(delta["sequence"]): delta
            for delta in visual_memory.deltas(episode_state.episode_dir(episode_id))
        }
        self._visible = {sequence: set(delta.get("visible") or [])
                         for sequence, delta in self._captures.items()}

    def _nodes(self, instances: set[str]) -> list[str]:
        return session.nodes_for(self._state, instances)

    def through(self, capture: int) -> list[str]:
        """Every node rendered by a capture up to and including ``capture``."""
        return self._nodes(
            {one for seq, held in self._visible.items() if seq <= capture for one in held}
        )

    def between(self, before: int, capture: int) -> list[str]:
        """The nodes this step's own captures rendered, which is the step's view cone."""
        return self._nodes(
            {
                one
                for seq, held in self._visible.items()
                if before < seq <= capture
                for one in held
            }
        )


def build(
    episode_id: str,
    state: EpisodeState,
    *,
    calls: list[types.ToolCallRecord] | None = None,
) -> Replay:
    """Replay `GraphState.log` and return every step's view.

    One step per log entry, which is one per call, and one per model tool call in ``calls``
    that logged none, such as ``label``. Each entry carries the graph facts as that call ended:
    its map folds the captures through its last, its route is the trail the call added and its
    view cone the nodes its own captures rendered. A step is rebuilt from its own entry rather
    than by folding every call before it, and the claims a step shows are those its step count
    had already reached. A call step holds the pose,
    capture and graph facts of the entry before it.
    """
    dataset, house, seed = state.dataset, state.house, state.seed
    # The record's visit order names the starting room, and display ids number from it, so
    # taking the start from anywhere else shifts every numeral in the rendered view.
    start = state.graph.visit_order[0] if state.graph.visit_order else state.graph.location
    history = list(state.live.pose_history)
    # The fog is read off visual memory: the ids a step recorded in ``in_view`` name rooms the
    # survey has since re-segmented.
    sight = _LiveSight(episode_id, state)
    # An episode opens before any capture, at the first point of its trail.
    opening_trail = min(1, len(history))
    opening_pose = history[0] if history else None
    opening = _at(state, None, start, pose=opening_pose, trail=opening_trail)
    tracker = _Tracker()
    steps = [
        tracker.snapshot(
            opening, 0, None, "", None, seen=sight.through(0),
            poses=history[:opening_trail] or None,
        )
    ]

    timeline = _timeline(list(state.graph.log), calls or [])
    steps[0].subtask = _subtask_at(state, 0)
    logged: list[StepRecord] = []
    spent = 0
    before = 0
    # Step 0 owns the spawn point. Later steps add only the history recorded after it, so a
    # reader can append their slices without counting the spawn twice.
    walked = opening_trail
    held = 0
    held_pose = opening_pose
    held_heading: float | None = None
    for index, (entry, call) in enumerate(timeline, start=1):
        call_id = call.id if call is not None else ""
        if entry is None:
            assert call is not None
            base = next((one for one in reversed(logged) if one.visit_order), None)
            live = _at(state, base, start, pose=held_pose, trail=walked)
            live.graph.log = list(logged)
            live.graph.steps = spent
            steps.append(
                tracker.snapshot(
                    live, index, call.name, call.result,
                    "declined" if call.failed else call.name, call.reason,
                    heading=held_heading, capture=held,
                    seen=sight.through(held), call_id=call_id,
                )
            )
            steps[-1].subtask = _subtask_at(state, len(logged))
            continue
        position = len(logged)
        logged.append(entry)
        spent += entry.steps
        # The route this call added; a call that moved no body keeps the single pose it recorded.
        reached = max(walked, min(entry.trail, len(history)))
        legs = history[walked:reached]
        walked = reached
        if entry.pose is not None:
            held_pose = list(entry.pose)
        if entry.heading is not None:
            held_heading = entry.heading
        # Captures only ever accumulate, and a verb that renders nothing records none.
        # Carrying the count forward keeps the survey a step draws at
        # everything taken by then, rather than emptying it on those steps.
        held = max(held, entry.capture)
        live = _at(state, entry, start, pose=held_pose, trail=walked)
        live.graph.log = list(logged)
        live.graph.steps = spent
        steps.append(
            tracker.snapshot(
                live,
                index,
                entry.action or None,
                entry.report,
                "declined" if entry.refused else entry.action,
                entry.because,
                heading=held_heading,
                path=list(entry.path),
                in_view=sight.between(before, held),
                capture=held,
                seen=sight.through(held),
                poses=legs,
                call_id=call_id,
            )
        )
        steps[-1].subtask = _subtask_at(state, position)
        steps[-1].phases = list(entry.phases)
        before = held
    missing = [] if state.graph.log else ["the episode recorded no call"]
    return Replay(
        episode_id=episode_id,
        dataset=dataset,
        house=house,
        seed=seed,
        steps=steps,
        missing_facts=missing,
    )


def _subtask_at(state: EpisodeState, position: int) -> int | None:
    """The subtask in play at `GraphState.log` position ``position``; None without subtasks."""
    started = [
        index for index, subtask in enumerate(state.subtasks)
        if subtask.start is not None and subtask.start.log <= position
    ]
    return started[-1] if started else (state.active_subtask if state.subtasks else None)


def _timeline(
    entries: list[StepRecord], calls: list[types.ToolCallRecord],
) -> list[tuple[StepRecord | None, types.ToolCallRecord | None]]:
    """Log entries and the calls that logged none, in the order they ran.

    An entry belongs to the call whose run brackets its ``at``. A call bracketing no entry
    stands alone at its ``ended_at``.
    """
    owned: list[tuple[StepRecord | None, types.ToolCallRecord | None]] = []
    used: set[str] = set()
    for entry in entries:
        call = next(
            (one for one in calls if one.started_at <= entry.at <= one.ended_at), None,
        )
        owned.append((entry, call))
        if call is not None:
            used.add(call.id)
    alone = [(None, call) for call in calls if call.id not in used]
    return sorted(
        [*owned, *alone],
        key=lambda item: item[0].at if item[0] is not None else item[1].ended_at,  # type: ignore[union-attr]
    )


def _at(
    state: EpisodeState,
    entry: StepRecord | None,
    start: str,
    *,
    pose: list[float] | None = None,
    trail: int = 0,
) -> EpisodeState:
    """The episode as one recorded call left it, or as it opened where ``entry`` is ``None``.

    The live block carries the standing pose and the route walked up to this entry.
    ``live.pose_history`` holds every point the walker sampled, one per
    `agent.sim.walker.TRAIL_STEP_M` and one where a walk ends, and a call's
    own pose is one of them. Cutting the history there is the way the body went by that step,
    where the calls' own poses are one point per step.

    ``trail`` is the cumulative history length recorded through this call. Non-movement calls
    carry the preceding pose and trail instead of moving the body back to its opening point.
    """
    walked = state.live.pose_history
    if entry is None:
        visit_order, edges = [start], []
    else:
        visit_order = list(entry.visit_order) or [start]
        edges = [tuple(edge) for edge in entry.traversed_edges]
    live = EpisodeState(
        dataset=state.dataset,
        house=state.house,
        seed=state.seed,
        mission=state.mission.model_copy(update={"answer": [], "answered_step": None})
        if state.mission
        else None,
        graph=GraphState(
            location=entry.location if entry and entry.location else start,
            visited_rooms=set(visit_order),
            visit_order=visit_order,
            traversed_edges=edges,
            concluded_rooms=set(entry.concluded_rooms) if entry is not None else set(),
        ),
        live=LiveState(
            position=pose,
            pose_history=walked[:trail],
            revealed_ids=state.live.revealed_ids if entry is not None else {},
            # The survey instances carry the category each replayed room renders.
            instances=state.live.instances,
        ),
    )
    live.graph.area_names = (
        {key: value.model_copy(deep=True) for key, value in entry.area_names.items()}
        if entry is not None else {}
    )
    live.graph.area_aliases = dict(entry.area_aliases) if entry is not None else {}
    return live


class _Tracker:
    """Carry the known-id delta base across a replay."""

    def __init__(self) -> None:
        self._seen: set = set()

    def snapshot(
        self,
        live: EpisodeState,
        step: int,
        action: str | None,
        result: str,
        kind: str | None,
        reason: str = "",
        heading: float | None = None,
        path: list[str] | None = None,
        in_view: list[str] | None = None,
        capture: int = 0,
        seen: list[str] | None = None,
        poses: list[list[float]] | None = None,
        call_id: str = "",
    ) -> ReplayStep:
        """One step's view, with ``new_ids`` as a delta. ``seen`` names the known set the
        archived captures read by then."""
        known = set(live.graph.visited_rooms) | set(seen or [])
        new_ids = sorted(known - self._seen)
        self._seen = known

        return ReplayStep(
            step=step, action=action, call_id=call_id, result=result, kind=kind, reason=reason,
            location=live.graph.location,
            room=nav.room_display_id(live, live.graph.location),
            areas={nav.room_display_id(live, room): room for room in live.graph.visit_order},
            new_ids=new_ids,
            area_names={raw: claim.display_name for raw, claim in live.graph.area_names.items()},
            pose=live.live.position, heading=heading,
            path=[room for room in (path or []) if room in live.graph.visit_order],
            in_view=list(in_view or []),
            capture=capture,
            poses=[list(one) for one in (poses or [])],
        )

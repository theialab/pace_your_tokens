"""Read, mutate and write an episode's navigation state as typed objects.

The models here are the state. `agent.mapping.nav` projects the record into the view, and
`agent.episode` mutates the record.

An episode directory holds:

1. ``dashboard/state.json`` -- the record. Area ids, the live survey and pose, traversed edges
   and the optional mission. Modeled by `EpisodeState`. `NavStateDoc` is the structured view
   `agent.mapping.nav.project` derives from it, in display ids numbered by visit order, and renders
   as Markdown.
2. ``dashboard/status.json`` -- the running/error flag.

`load_episode` returns these, with the projected view, as an `Episode`.

Pytest checks stable re-serialization, and the bridge between this record
and `agent.mapping.nav`'s projection.
"""

from __future__ import annotations

import functools
import json
import math
import time
import os
import re
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, Literal
from collections.abc import Iterator

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from agent import benchmarks, sim

REPO_ROOT = Path(__file__).resolve().parents[1]

#: Where the episodes and the ground truth live: ``$PACEDNAV_DATA_ROOT``, or ``data/``
#: in the repo. `agent.sim.world` imports this, so one variable moves the whole corpus.
_DATA_ROOT_OVERRIDE = os.environ.get("PACEDNAV_DATA_ROOT", "")
DATA_ROOT = (
    Path(_DATA_ROOT_OVERRIDE).expanduser() if _DATA_ROOT_OVERRIDE else REPO_ROOT / "data"
)
EPISODES_DIR = DATA_ROOT / "episodes"


@functools.lru_cache(maxsize=1)
def code_commit() -> str | None:
    """The git commit this process's checkout stands on, `EpisodeState.code_commit`; None
    outside a git checkout."""
    try:
        found = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return found.stdout.strip() or None

#: The episode this context plays, set by `agent.engine.pinned`. A request's
#: ``episode_id`` defaults to it, and `agent.engine.episode_dir` refuses another id.
PINNED: ContextVar[str | None] = ContextVar("agent_pinned_episode", default=None)

# ── The record: dashboard/state.json ────────────────────────────────────────
# Field order matches the on-disk key order, so ``model_dump`` reproduces it.


class NodeRef(BaseModel):
    """One node of the house, named whole: what it is, where it sits, and what it is called.

    ``unknown`` is the kind of a reference no revealed node carries, which `finish` records as
    the words it was given: ``node_id`` and ``room`` are empty and ``label`` is the reference.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    kind: Literal["object", "room", "unknown"]
    node_id: str
    room: str = Field(description="Raw id of the room it sits in. Its own, on a room node.")
    label: str = Field(description="The ground-truth text, which is what a step reads it as.")


class AreaName(BaseModel):
    """A model-authored purpose and the observed references supporting it."""

    alias: str
    name: str
    evidence: list[str] = Field(default_factory=list)
    reason: str = ""
    inherited: list[AreaName] = Field(default_factory=list)

    @property
    def display_name(self) -> str:
        """Current and inherited purpose names for one segmented area."""
        return " / ".join([self.name, *(claim.name for claim in self.inherited)])

    @property
    def display_alias(self) -> str:
        """Current and inherited aliases for the model's compact graph."""
        return " / ".join([self.alias, *(claim.alias for claim in self.inherited)])


class Note(BaseModel):
    """A note a `move` or `finish` left on an object or a frontier."""

    note: str = Field(description="The note in the model's words, on one line.")
    reason: str = Field(default="", description="The evidence the note rests on.")


class PointNote(Note):
    """A note a `move` or `finish` left on a point, a mark every later task reads."""

    floor_index: int = Field(description="The floor the point lies on.")
    position: list[float] = Field(
        description="The point's 4 cm cell centre in world metres, ``[x, y, z]``.",
    )


class LiveInstance(BaseModel):
    """One real object instance a live episode's captures have observed, and how much of it."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def _type_surface(cls, data: Any) -> Any:
        """Type a floor, wall or ceiling an instance is built without a surface kind for."""
        if not isinstance(data, dict) or "surface_kind" in data:
            return data
        key = re.sub(r"[\s_-]+", "", str(data.get("category", "")).strip().casefold())
        kind = {
            "floor": "floor",
            "wall": "wall",
            "ceiling": "ceiling",
            "ceilingwall": "ceiling",
        }.get(key)
        return {**data, "surface_kind": kind} if kind is not None else data

    node_id: str = Field(description="The materialized tree node this instance is.")
    category: str = Field(description="The scene's own raw category text.")
    labels: list[str] = Field(
        default_factory=list,
        description=(
            "Every class the detector's views of this object gave it, most frequent first, as"
            " the latest capture showing it read them; empty under no detector perception."
        ),
        exclude_if=lambda v: not v,
    )
    label: str = Field(
        default="",
        description=(
            "Stable display label, ``<category>_<n>`` numbered from 1 per category in"
            " discovery order across the episode."
        ),
        exclude_if=lambda v: not v,
    )
    surface_kind: Literal["floor", "wall", "ceiling"] | None = Field(
        default=None,
        description="Typed semantic room surface, absent on a placeable object.",
        exclude_if=lambda v: v is None,
    )
    room: str = Field(
        default="",
        description="Id of the area holding its projected evidence cells.",
        exclude_if=lambda v: not v,
    )
    supporter: str = Field(
        default="",
        description=(
            "Observed instance this one rests on: the surface beneath it, the object enclosing"
            " it, or the wall it touches. Empty where no observed contact holds it."
        ),
        exclude_if=lambda v: not v,
    )
    evidence_cells: dict[int, list[int]] = Field(
        default_factory=dict,
        description="Projected semantic cells observed for this instance, grouped by floor.",
        exclude_if=lambda v: not v,
    )
    sight_cells: dict[int, list[int]] = Field(
        default_factory=dict,
        description=(
            "Cells under the sensor's rays to this instance, grouped by floor: each capture"
            " that rendered it marks the floor track from the camera to every cell its pixels"
            " projected to, the cell itself excluded. A rendered pixel had a clear line to the"
            " camera, so a cell here lies under an observed line of sight to the object."
            " Surfaces carry none."
        ),
        exclude_if=lambda v: not v,
    )
    position: list[float] = Field(
        default_factory=list,
        description="Where its pixels unproject to, ``[x, y, z]`` in world metres.",
        exclude_if=lambda v: not v,
    )
    aabb_min: list[float] = Field(
        default_factory=list,
        description="Lowest corner observed across every capture, ``[x, y, z]``.",
        exclude_if=lambda v: not v,
    )
    aabb_max: list[float] = Field(
        default_factory=list,
        description="Highest corner observed across every capture, ``[x, y, z]``.",
        exclude_if=lambda v: not v,
    )
    pixels: int = Field(description="Pixels summed across every capture that rendered it.")
    captures: int = Field(default=1, description="How many captures rendered it.")
    seen_captures: list[int] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "The capture numbers that rendered it, in order."
        ),
    )
    rejected: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description=(
            "Whether the detection was rejected. A rejected instance leaves the revealed set"
            " and no capture reveals it again; its survey evidence stays."
        ),
    )
    verified: Literal["viewed"] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="``viewed`` once `reveal` showed the player a frame of the detection.",
    )


class Frontier(BaseModel):
    """One way out of a room a live episode's captures have surveyed.

    A cluster of navigable floor cells adjacent to cells no capture has covered.
    `agent.mapping.frontier` computes them from the three cell sets a fold maintains, and
    a cluster overlapping a recorded frontier within a body radius keeps that frontier's id, so an
    frontier keeps its name as the survey grows around it.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    id: str = Field(description="``<room>/<n>``, stable across captures.")
    cells: list[int] = Field(
        default_factory=list,
        description="The cluster's own cell indices, against the floor's grid.",
        exclude_if=lambda v: not v,
    )
    position: list[float] = Field(
        default_factory=list,
        description="The cluster's centroid in world metres, ``[x, y, z]``.",
        exclude_if=lambda v: not v,
    )
    floor_index: int = Field(default=0, description="Which floor's grid the cells index into.")
    walked: bool = Field(
        default=False,
        description=(
            "Whether the agent has crossed it. A cluster keeping this id stays walked while it"
            " holds a cell beside `crossed_at`."
        ),
        exclude_if=lambda v: not v,
    )
    crossed_at: list[float] = Field(
        default_factory=list,
        description=(
            "The body's world position ``[x, y, z]`` where the walk crossed it, as"
            " `agent.sim.session.walked_frontier` found it; empty before a crossing."
        ),
        exclude_if=lambda v: not v,
    )
    arrived: int = Field(
        default=0,
        ge=0,
        description="Walks that arrived at it, as `agent.sim.session.count_arrival`.",
        exclude_if=lambda v: not v,
    )
    gained_m2: float | None = Field(
        default=None,
        description=(
            "Surveyed floor in m² the latest look from the stop of a walk that arrived at it"
            " added within a body radius of its cells, as"
            " `agent.sim.session.record_gain` measures it; unset before such a look."
        ),
        exclude_if=lambda v: v is None,
    )
    leads_to: str | None = Field(
        default=None,
        description="Raw room id on the far side, once a capture or a walk has named one.",
        exclude_if=lambda v: v is None,
    )
    since_capture: int = Field(
        default=0,
        exclude_if=lambda v: not v,
        description=(
            "The capture whose fold first gave this id, kept while the id holds."
        ),
    )


class EpisodeFrame(BaseModel):
    """The start pose every ``@(x,y)`` point is measured from.

    The origin is the start position, and +y runs along ``heading`` with +x to its right, on the
    floor plane. ``heading`` starts as the start facing; the opening-turn move's walls turn it to the
    wall axis nearest that facing (`agent.sim.session.wall_heading`), so a map drawn
    in the frame runs along the house's walls. `agent.episode.points` converts world
    metres to and from it.
    """

    model_config = ConfigDict(extra="forbid")

    position: list[float] = Field(description="The start position in world metres, ``[x, y, z]``.")
    heading: float = Field(
        description="The frame's +y, radians in the world's XZ plane, as `sim.heading_of`.",
    )
    aligned: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description="Whether ``heading`` has turned to a wall axis; the frame is then fixed.",
    )


class LiveArea(BaseModel):
    """One area a live episode segmented out of the walkable floor it has surveyed.

    `agent.mapping.areas` computes them from the two cell sets a fold maintains, so an
    area reads the floor this episode revealed and reads no annotated region. An area is one
    core's share of the floor and keeps its core for the episode. The id derives from the core's
    own centroid cell, so an area keeps its name as the survey grows around it.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    id: str = Field(description="``area_<cell>``, stable across captures.")
    cells: list[int] = Field(
        default_factory=list,
        description="Every floor cell assigned to it, against the floor's grid.",
        exclude_if=lambda v: not v,
    )
    core: list[int] = Field(
        default_factory=list,
        description="Measured anchor cells.",
        exclude_if=lambda v: not v,
    )
    position: list[float] = Field(
        default_factory=list,
        description="The area's centroid in world metres, ``[x, y, z]``.",
        exclude_if=lambda v: not v,
    )
    floor_index: int = Field(default=0, description="Which floor's grid the cells index into.")


class NavigationProgress(BaseModel):
    """Action feedback recorded on a step and rendered in the navigation view."""

    model_config = ConfigDict(populate_by_name=True, extra="allow")

    action: str = Field(alias="last action")
    destination: str | None = None
    standpoint_token: str = Field(default="", exclude_if=lambda v: not v,
                                  description="Floor-local camera standpoint the walk attempted.")
    status: str | None = Field(default=None, alias="walk status")
    remaining_metres: float | None = Field(default=None, alias="remaining route (m)")
    reroutes: int = Field(
        default=0, ge=0, exclude_if=lambda v: not v,
        description="Fresh routes the walk took after collisions on the way.",
    )
    target_distance_m: float | None = Field(
        default=None, alias="distance to target (m)", exclude_if=lambda v: v is None,
        description="Metres from the stop to the box of the object the walk named.",
    )
    target_in_sight: bool | None = Field(
        default=None, alias="clear line to target", exclude_if=lambda v: v is None,
        description="Whether a line from the stop to that object's box crosses no sensed wall.",
    )
    target_rendered: bool | None = Field(
        default=None, alias="target in last capture", exclude_if=lambda v: v is None,
        description="Whether the walk's terminal capture rendered that object.",
    )
    target_shown: bool | None = Field(
        default=None, alias="target confirmed", exclude_if=lambda v: v is None,
        description=(
            "Whether `reveal` showed that object, as `queries.target_shown` reads it."
        ),
    )
    metres_since_look: float = Field(default=0.0, alias="distance since look (m)")
    new_instances: int | None = Field(default=None, alias="new instances")
    new_surveyed_cells: int | None = Field(default=None, alias="new surveyed floor cells")
    observation_required: bool = Field(default=False, alias="look required before moving")

    def render(self, *, for_model: bool = False) -> list[str]:
        """Render full feedback or only the destination and a pending observation."""
        if for_model:
            lines = []
            if self.destination:
                route = f"destination: {self.destination}"
                if self.status:
                    route += f" ({self.status})"
                if self.remaining_metres is not None and self.remaining_metres > 0:
                    route += f", {self.remaining_metres:g} m remaining at last walk"
                route += benchmarks.beside_target(
                    self.destination, self.target_distance_m, self.target_in_sight,
                    self.target_rendered,
                )
                lines.append(route)
            elif self.status and self.status != "arrived":
                lines.append(f"Movement stopped: {self.status}.")
            if self.observation_required:
                lines.append("Look left, right, up, or down before moving again.")
            return lines
        return [
            f"{key}: {str(value).lower() if isinstance(value, bool) else value}"
            for key, value in self.model_dump(by_alias=True, exclude_none=True).items()
        ]


# ── What a call answered ────────────────────────────────────────────────────


#: The shortest stretch of a route that `FloorRoute.through` names, in metres.
ROUTE_STRETCH_M = 0.5

#: How `FloorRoute.through` names a stretch over cells no capture has surveyed.
UNSEEN_FLOOR = "unseen floor"


class FloorRoute(BaseModel):
    """A route between observed endpoints at a recorded revision and source pose."""

    revision: int
    source: str
    target: str
    floor_index: int
    status: Literal["reachable", "no_known_path", "source_unplaced", "target_unplaced"]
    distance_m: float | None = None
    unseen_m: float | None = Field(
        default=None, description="Route length over cells no capture has surveyed."
    )
    points: list[list[float]] = Field(
        default_factory=list,
        description="Route points in metres; intervening floor cells may be unknown.",
    )
    heading: float | None = Field(
        default=None, description="World heading the selected view captures from its destination."
    )
    closest: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description=(
            "True where no reached cell lies within `SUCCESS_RADIUS_M` of the object, so the"
            " route ends at the reached surveyed cells nearest it instead."
        ),
    )
    through: list[str] = Field(
        default_factory=list,
        exclude_if=lambda value: not value,
        description=(
            "Areas the route crosses in order, by display id, with ``unseen floor`` for a"
            " stretch over cells no capture has surveyed. A stretch under"
            " `ROUTE_STRETCH_M` is left out unless it starts or ends the route."
        ),
    )
    straight: Placement | None = Field(
        default=None,
        description=(
            "World bearing and straight-line distance from the source to the target, whether"
            " or not a route exists."
        ),
        exclude_if=lambda value: value is None,
    )

    def render(self) -> str:
        distance = f", {self.distance_m:.2f} m" if self.distance_m is not None else ""
        if self.unseen_m:
            distance += f" ({self.unseen_m:.2f} m unseen)"
        if self.through:
            distance += "; through " + ", ".join(self.through)
        if self.straight is not None:
            distance += f"; straight {self.straight.render()}"
        facing = (
            f", face {math.degrees(self.heading):.0f} degrees"
            if self.heading is not None else ""
        )
        status = (
            "no route wide enough for the body"
            if self.status == "no_known_path" else self.status
        )
        return (
            f"{self.source} -> {self.target}: {status}{distance}{facing}"
            f" over observed and unknown floor (revision {self.revision})."
        )


class RecallEntry(BaseModel):
    """What `recall` read for one requested entry."""

    entry: str = Field(description="The entry as requested.")
    kind: Literal["point", "object", "area", "frontier", "link", "category", "missing"]
    lines: list[str] = Field(default_factory=list, description="Its text lines, in order.")


class Recall(BaseModel):
    """Every entry one `recall` call read, in request order."""

    action: Literal["recall"] = Field(default="recall", description="The call it answers.")
    revision: int
    entries: list[RecallEntry] = Field(default_factory=list)

    def render(self) -> str:
        return "\n".join(line for entry in self.entries for line in entry.lines)


class RevealedFrame(BaseModel):
    """The archived frame `reveal` chose for one requested target or camera pose."""

    target: str = Field(description="The target or pose as requested, resolved to its text.")
    capture: int = Field(default=0, description="The archived capture shown; 0 for none.")
    point: str = Field(default="", description="Where the camera stood, ``@(x,y)``.")
    facing: int | None = Field(default=None, description="Where the camera faced, in degrees.")
    distance: float | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Floor metres from the camera to the target; None for a camera pose.",
    )
    missing: str = Field(default="", description="Why no frame was shown.")
    node: str | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description=(
            "The object node id the target resolved to, empty for a place or a camera pose."
        ),
    )


class MoveResult(BaseModel):
    """What one `move` did, as `agent.episode.results.move` renders it."""

    action: Literal["move"] = Field(default="move", description="The call it answers.")
    to: str = Field(default="", description="The target walked to, by its canonical text.")
    kind: Literal["point", "object", "category", "area", "frontier", "link"] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description=(
            "The kind of target ``to`` resolved to; None with no walk."
        ),
    )
    face: str = Field(default="", description="The direction or target the body turned to.")
    status: str = Field(
        default="", description="How the walk stopped, such as ``arrived``; empty with no walk.",
    )
    walked_m: float | None = Field(default=None, description="Metres walked; None with no walk.")
    point: str = Field(description="Where the body stands, ``@(x,y)``.")
    facing: int = Field(description="Where the body faces, degrees in the episode frame.")
    new: list[str] = Field(
        default_factory=list, description="Object tokens first seen during the call.",
    )
    stop: list[str] = Field(
        default_factory=list, description="Object tokens the captures at the final pose show.",
    )
    object_notes: dict[str, str] = Field(
        default_factory=dict, exclude_if=lambda v: not v,
        description="The note on each listed object that has one, by its token.",
    )
    notes: list[str] = Field(
        default_factory=list,
        description=(
            "Further lines: a refused closing look, the body's distance to its object, then a"
            " line per note the call carried."
        ),
    )


class Revealed(BaseModel):
    """Every frame one `reveal` call chose, in request order."""

    action: Literal["reveal"] = Field(default="reveal", description="The call it answers.")
    frames: list[RevealedFrame] = Field(default_factory=list)


class RouteLine(BaseModel):
    """One target `path` measured."""

    target: str = Field(description="The target, by its canonical text, or as requested.")
    route: FloorRoute | None = Field(default=None, description="The route; None where unresolved.")
    links: list[str] = Field(
        default_factory=list, description="Links the route crosses, in order, as ``A1:A2``.",
    )
    missing: str = Field(default="", description="Why the target named no place.")


class Routes(BaseModel):
    """Every target one `path` call measured, in request order."""

    action: Literal["path"] = Field(default="path", description="The call it answers.")
    routes: list[RouteLine] = Field(default_factory=list)


class DetectedWord(BaseModel):
    """What `detect` did with one requested word."""

    word: str = Field(description="The word as the detector reads it: spaced, lowercased.")
    outcome: Literal["added", "detector class", "already added"] = Field(
        description=(
            "``added`` to `LiveState.vocabulary`; ``detector class`` where every capture"
            " already searches for it; ``already added`` by an earlier call or task."
        ),
    )


class Detected(BaseModel):
    """Every word one `detect` call named, in request order."""

    action: Literal["detect"] = Field(default="detect", description="The call it answers.")
    words: list[DetectedWord] = Field(default_factory=list)

    def render(self) -> str:
        return "\n".join(f"{one.word}: {one.outcome}" for one in self.words) or "no word named"


#: The structured value a `move`, `reveal`, `path`, `recall` or `detect` call answered with,
#: told apart by its ``action``.
CallValue = Annotated[
    MoveResult | Revealed | Routes | Recall | Detected, Field(discriminator="action"),
]


class CallPhase(BaseModel):
    """One tool a call ran, in the order it ran: what the call's record folds together."""

    verb: str = Field(description=(
        "The tool, such as ``detect``, ``move`` or ``finish``."
    ))
    line: str = Field(default="", exclude_if=lambda v: not v,
                      description="The line the verb reported.")
    steps: int = Field(default=0, exclude_if=lambda v: not v, description="What the verb cost.")
    actions: int = Field(
        default=0, exclude_if=lambda v: not v,
        description="Robot actions the verb executed.",
    )
    capture: int = Field(
        default=0, exclude_if=lambda v: not v,
        description="Captures the episode had taken when the verb ended.",
    )
    refused: str = Field(default="", exclude_if=lambda v: not v,
                         description="Why the verb was refused.")


#: The tool each engine verb belongs to, where it is not the verb's own name.
_VERB_TOOLS = {"walk": "move", "look": "move"}


class StepRecord(BaseModel):
    """One call an episode recorded, and the graph facts it left behind.

    The fields after ``steps`` are the small mutable graph state as that call ended, so
    `agent.records.replay` draws a step from one entry rather than replaying every call before
    it. A room's contents are not among them: `LiveState.revealed_ids` holds them, which is
    what `agent.mapping.nav.known_ids` reads.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    action: str = Field(
        description=(
            "The call this record is: a model's tool, such as ``move``, or a runner's own"
            " verb. One record per call, whatever verbs it composed."
        ),
    )
    result: str = Field(default="", description="The rendered line the call reported.")
    because: str = Field(default="", exclude_if=lambda v: not v)
    report: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description=(
            "The exact text the call gave the model: a tool's reply, or the observation a"
            " runner's own call rendered with `agent.episode.text_map`. Empty on a"
            " call that answered nothing."
        ),
    )
    value: CallValue | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The structured value ``report`` renders, on the record a `move`, `reveal`, `path`"
            " or `recall` call wrote last. None on any other call."
        ),
    )
    steps: int = Field(default=1, description="What the call cost.")
    phases: list[CallPhase] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description=(
            "The verbs the call ran, in order, which ``result`` joins as prose. Empty on a"
            " call that ran no verb."
        ),
    )
    at: float = Field(
        default=0.0,
        description="When the call recorded, in seconds since the epoch.",
    )
    progress: NavigationProgress | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Structured movement or observation feedback from this call.",
    )
    refused: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description="Why the call was refused. A refused call costs no step and changes nothing.",
    )
    location: str = Field(default="", description="Raw id of the room the call ended in.")
    visit_order: list[str] = Field(default_factory=list)
    area_names: dict[str, AreaName] = Field(default_factory=dict)
    area_aliases: dict[str, str] = Field(default_factory=dict)
    traversed_edges: list[tuple[str, str]] = Field(default_factory=list)
    concluded_rooms: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="Raw ids of areas the model had judged explored after this call.",
    )
    pose: list[float] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Where a live body stood after the call, ``[x, y, z]``.",
    )
    heading: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Which way a live body faced after the call, radians in the world's XZ plane. The"
            " direction the view cone a map draws points down. None on a call that moved no"
            " body."
        ),
    )
    trail: int = Field(
        default=0,
        exclude_if=lambda v: not v,
        description=(
            "Points of ``live.pose_history`` the record held when the call ended, so a replay"
            " slices the walked route the call added. Zero on a call that moved no body, which leaves"
            " ``pose`` as the step's one point."
        ),
    )
    path: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "Raw ids of the rooms a walk entered, in order. A walk is the one call that moves"
            " through rooms it does not end in, and this is what draws the route it took."
        ),
    )
    in_view: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "Graph node ids the capture behind this call rendered, which is its view cone."
            " Empty on a house with no sensors, where nothing is out of view."
        ),
    )
    in_view_now: list[str] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The part of ``in_view`` the call's final capture rendered, from the pose it ended"
            " on. ``None`` means all of ``in_view``, as for a single-capture look; empty means"
            " no capture at the final pose."
        ),
    )

    @property
    def view_now(self) -> list[str]:
        """Graph node ids in view of the pose this call ended on."""
        return self.in_view if self.in_view_now is None else self.in_view_now
    capture: int = Field(
        default=0,
        exclude_if=lambda v: not v,
        description=(
            "Captures the episode had taken when this call ended. A replay folds the stored"
            " captures up to this number to draw the survey as the call left it, and reads"
            " this call's own frames at it."
        ),
    )
    revision: int = Field(
        default=0,
        exclude_if=lambda v: not v,
        description=(
            "The episode revision of the write that appended this record."
        ),
    )

    @field_validator("traversed_edges", mode="before")
    @classmethod
    def _tuple_edges(cls, value: Any) -> Any:
        if isinstance(value, (list, set, tuple)):
            return sorted(tuple(edge) for edge in value)
        return value

    def extend(self, later: StepRecord) -> None:
        """Fold ``later``, a verb the same call ran after this record's, into this record.

        Costs and walked rooms add up, the view cone joins, and the graph facts, pose, capture
        and trail become those ``later`` ended on. Progress keeps this record's route and adds
        the evidence ``later`` gained. A verb landing after a refused one, as a finish after its
        refused walk, lands the call; the refused verb keeps its phase.
        """
        now = later.view_now if later.capture > self.capture else self.view_now
        progress = self.progress
        if progress is None:
            progress = later.progress
        elif later.progress is not None:
            progress = progress.model_copy(update={
                field: _plus(getattr(progress, field), getattr(later.progress, field))
                for field in ("new_instances", "new_surveyed_cells")
            })
        self.result = "; ".join(line for line in (self.result, later.result) if line)
        self.steps += later.steps
        self.phases = [*self.phases, *later.phases]
        self.at = later.at
        self.progress = progress
        self.location = later.location
        self.visit_order = list(later.visit_order)
        self.area_names = dict(later.area_names)
        self.area_aliases = dict(later.area_aliases)
        self.traversed_edges = list(later.traversed_edges)
        self.concluded_rooms = list(later.concluded_rooms)
        self.pose = later.pose or self.pose
        self.heading = later.heading if later.heading is not None else self.heading
        self.trail = max(self.trail, later.trail)
        self.path = [*self.path, *later.path]
        self.in_view = list(dict.fromkeys([*self.in_view, *later.in_view]))
        self.in_view_now = list(now)
        self.capture = max(self.capture, later.capture)
        self.refused = later.refused


def _plus(first: int | None, second: int | None) -> int | None:
    return None if first is None and second is None else (first or 0) + (second or 0)


class OpenCall(BaseModel):
    """A call in progress, whose verbs all write the one `StepRecord` it owns."""

    action: str = Field(description="The call's name, which its record carries.")
    start: int = Field(description="The length of `GraphState.log` as the call opened.")
    phases: list[CallPhase] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="Phases the call ran before it wrote its record, such as its notes.",
    )


class GraphState(BaseModel):
    """Durable fog-of-war graph knowledge and step accounting."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    location: str
    visited_rooms: set[str] = Field(default_factory=set)
    traversed_edges: set[tuple[str, str]] = Field(default_factory=set)
    log: list[StepRecord] = Field(
        default_factory=list, description="One entry per call, in the order they ran."
    )
    steps: int = 0
    metres: float = 0.0
    visit_order: list[str] = Field(default_factory=list)
    area_names: dict[str, AreaName] = Field(default_factory=dict)
    area_aliases: dict[str, str] = Field(default_factory=dict)
    object_notes: dict[str, Note] = Field(
        default_factory=dict, description="Notes on observed objects, by live instance id.",
    )
    frontier_notes: dict[str, Note] = Field(
        default_factory=dict, description="Notes on frontiers, by `Frontier.id`.",
    )
    point_notes: list[PointNote] = Field(
        default_factory=list, description="Notes on points, in the order they were left.",
    )
    concluded_rooms: set[str] = Field(default_factory=set)
    call: OpenCall | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The call in progress, such as a model's `move`, whose verbs `spend` folds into"
            " one record. None between calls and for a runner's own verbs."
        ),
    )

    @contextmanager
    def calling(self, action: str) -> Iterator[None]:
        """Hold ``action`` open as `call` for the block, so the verbs it runs write one record."""
        self.call = OpenCall(action=action, start=len(self.log))
        try:
            yield
        finally:
            self.call = None

    def mark(self, verb: str) -> None:
        """Add ``verb`` to the open call's phases: a part that costs nothing and writes no record
        of its own, such as its notes. The call's first record takes a phase marked before it."""
        if self.call is None:
            return
        phase = CallPhase(verb=verb)
        if len(self.log) > self.call.start:
            self.log[-1].phases = [*self.log[-1].phases, phase]
        else:
            self.call.phases = [*self.call.phases, phase]

    @property
    def history(self) -> list[str]:
        """What each call reported, as prose. The log holds the same lines with their facts."""
        return [entry.result for entry in self.log]

    def refuse(self, action: str, why: str, because: str = "") -> None:
        """Record a call the rules turned away. It costs no step and changes nothing else.

        A refusal is a fact about how the episode went -- what the caller tried and why it could
        not -- so the log carries it beside the calls that landed. Within an open `call` it is
        the call's record, and a call that already wrote one keeps it, adding the refused
        verb to its phases alone.
        """
        phase = CallPhase(verb=_VERB_TOOLS.get(action, action), refused=why)
        if self.call is not None:
            if len(self.log) > self.call.start:
                self.log[-1].phases = [*self.log[-1].phases, phase]
                return
            action = self.call.action
        self.log.append(
            StepRecord(
                action=action,
                result=why,
                because=because,
                steps=0,
                phases=[*(self.call.phases if self.call is not None else []), phase],
                at=time.time(),
                location=self.location,
                area_names={key: value.model_copy(deep=True) for key, value in self.area_names.items()},
                area_aliases=dict(self.area_aliases),
                concluded_rooms=sorted(self.concluded_rooms),
                refused=why,
            )
        )

    def spend(
        self,
        action: str,
        line: str,
        steps: int = 1,
        because: str = "",
        pose: list[float] | None = None,
        heading: float | None = None,
        path: list[str] | None = None,
        in_view: list[str] | None = None,
        in_view_now: list[str] | None = None,
        capture: int = 0,
        trail: int = 0,
        progress: NavigationProgress | None = None,
        actions: int = 0,
    ) -> None:
        """Record what a call did and what it cost, with the graph facts as it ended.

        ``steps`` is the number an episode is scored in, so a caller changing what a verb costs
        changes its call to this and nothing else. ``actions``, the robot actions the verb
        executed, stays on its `CallPhase`. A routed walk passes the rooms it entered as
        ``path``, which is the route a replay draws. Ground covered is `walked` rather than an
        argument here, because a live walk runs outside any one verb.

        A call that moved a live body passes ``trail``, the length of ``live.pose_history`` as
        it ended, which is what lets a replay draw the route the body took rather than the
        straight line between two steps' poses. It passes ``heading`` beside ``pose``, so the
        cone a replay draws points where the body was looking rather than at a default.

        Within an open `call` the record carries the call's name, and a verb after the call's
        first extends that record (`StepRecord.extend`), so one call writes one record.
        """
        record = StepRecord(
            action=action if self.call is None else self.call.action,
            result=line,
            progress=progress,
            because=because,
            steps=max(0, steps),
            phases=[*(self.call.phases if self.call is not None else []), CallPhase(
                verb=_VERB_TOOLS.get(action, action), line=line, steps=max(0, steps),
                capture=capture, actions=max(0, actions),
            )],
            at=time.time(),
            location=self.location,
            visit_order=list(self.visit_order),
            area_names={key: value.model_copy(deep=True) for key, value in self.area_names.items()},
            area_aliases=dict(self.area_aliases),
            traversed_edges=sorted(self.traversed_edges),
            concluded_rooms=sorted(self.concluded_rooms),
            pose=list(pose) if pose else None,
            heading=heading,
            trail=max(0, trail),
            path=list(path or []),
            in_view=list(in_view or []),
            in_view_now=None if in_view_now is None else list(in_view_now),
            capture=capture,
        )
        if self.call is not None and len(self.log) > self.call.start:
            self.log[-1].extend(record)
        else:
            self.log.append(record)
        self.steps += max(0, steps)

    def walked(self, metres: float) -> None:
        """Add ground covered to the episode's distance. A walk held to nothing adds nothing."""
        self.metres = round(self.metres + max(0.0, float(metres)), 3)

    @field_validator("traversed_edges", mode="before")
    @classmethod
    def _tuple_edges(cls, value: Any) -> Any:
        if isinstance(value, (list, set, tuple)):
            return {tuple(edge) for edge in value}
        return value


class SearchGoal(BaseModel):
    """A search for one object category, bound to fixed ground-truth object instances.

    Any one target answers it.
    """

    model_config = ConfigDict(validate_assignment=True)

    category: str = Field(description="Deduplicated target category used for scoring.")
    targets: list[NodeRef] = Field(
        description="Qualifying reachable instances fixed at creation."
    )
    also_accepted: list[NodeRef] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "Qualifying instances with no approach from the start, such as one behind a closed"
            " door. An answer may name them; a stop beside them never succeeds."
        ),
    )


class BenchmarkEpisode(BaseModel):
    """One benchmark episode in a house, named by its benchmark, split and position.

    An HM3D episode is the dataset's episode at ``index``, its one subtask. A GOAT-Bench
    episode is the dataset's own episode at ``index``, its tasks in order.
    """

    model_config = ConfigDict(extra="forbid")

    benchmark: Literal["hm3d", "goat"] = Field(
        default="hm3d",
        exclude_if=lambda v: v == "hm3d",
        description="The benchmark whose episode files hold the episode's subtasks.",
    )
    split: Literal["val_seen", "val_seen_synonyms", "val_unseen"] = Field(
        description="The benchmark split whose episode file holds the episode's subtasks."
    )
    index: int = Field(
        ge=0,
        description="The episode's position in its scene file's episode list.",
    )


#: Who ended a task: the player's `finish`, or its controller on a spent budget or a stall.
ClosedBy = Literal["model", "budget", "stall"]


class Mission(BaseModel):
    """The instruction an episode is played under, and the answer it ended on.

    A supported search instruction carries its hidden, fixed grounding. The playing model sees
    only ``instruction`` and records its answer through `finish`.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    instruction: str
    goal: SearchGoal | None = Field(
        default=None,
        description="Fixed grounding for a supported search instruction.",
        exclude_if=lambda v: v is None,
    )
    answer: list[NodeRef] = Field(
        default_factory=list,
        description="The nodes `finish` claimed satisfy the instruction.",
    )
    answered_step: int | None = Field(
        default=None, description="The step count the claim was made on."
    )
    next_step: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description=(
            "Where `finish` said the player would go next when it gave up: an observed area,"
            " frontier, object or floor spot, as the graph text named it. Nothing scores it."
        ),
    )
    closed_by: ClosedBy = Field(
        default="model",
        exclude_if=lambda v: v == "model",
        description=(
            "Who ended the task: the player's own `finish`, or its controller stopping it at its"
            " last tool call or step, or on a stall. Only the player's own stop can succeed."
        ),
    )


    @property
    def answer_correct(self) -> bool | None:
        """Whether the answer names qualifying entities for the fixed goal.

        Every named entity must be a target or an ``also_accepted`` instance, and at least one
        must be named. No fixed goal yields ``None``.
        """
        if self.goal is None:
            return None
        targets = {target.node_id for target in self.goal.targets}
        accepted = targets | {item.node_id for item in self.goal.also_accepted}
        claimed = {answer.node_id for answer in self.answer}
        return bool(claimed) and claimed <= accepted


class NavigationMetrics(BaseModel):
    """Closest-goal scores for one live trajectory.

    The optimal path runs from the spawn to the closest acceptable target, and a stop at any
    acceptable target succeeds.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    sr: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Final pose within the success radius of any acceptable target.",
    )
    spl: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="SPL using the closest acceptable target from the spawn as the optimal path.",
    )
    ndtw: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Normalized dynamic time warping against the route to the closest acceptable target.",
    )
    tl: float = Field(default=0.0, ge=0.0, description="Trajectory length in metres.")
    shortest_path_m: float | None = Field(
        default=None,
        ge=0.0,
        description="Shortest navmesh distance from the spawn to the closest acceptable target.",
    )
    goal_distance_m: float | None = Field(
        default=None,
        ge=0.0,
        description="Shortest navmesh distance from the final pose to any acceptable target.",
    )
    robot_actions: int | None = Field(
        default=None,
        ge=0,
        exclude_if=lambda v: v is None,
        description=(
            "Robot actions the trajectory amounts to, the stop included; above"
            " 500 the episode fails."
        ),
    )



class SubtaskStart(BaseModel):
    """The episode's counters as one subtask became active, or as it closed.

    A renderer splits the record at these: ``log`` indexes `GraphState.log`, ``trail``
    `LiveState.pose_history` and ``capture`` the archived captures. Scoring reads the
    trajectory, distance, actions, steps and rounds between a subtask's start and end.
    """

    model_config = ConfigDict(extra="forbid")

    log: int = Field(default=0, ge=0, description="Length of `GraphState.log`.")
    trail: int = Field(default=1, ge=0, description="Length of `LiveState.pose_history`.")
    capture: int = Field(default=0, ge=0, description="`LiveState.captures`.")
    steps: int = Field(default=0, ge=0, description="`GraphState.steps`.")
    metres: float = Field(default=0.0, ge=0.0, description="`GraphState.metres`.")
    actions: int = Field(
        default=0, ge=0,
        description="`chains.actions_spent`: motion, and one stop per subtask closed before.",
    )
    rounds: int = Field(default=0, ge=0, description="Model tool-call rounds.")
    calls: int = Field(
        default=0, ge=0, exclude_if=lambda v: v == 0,
        description="Model tool calls, `EpisodeState.model_tool_calls`.",
    )
    interactions: int | None = Field(
        default=None, ge=0, exclude_if=lambda v: v is None,
        description=(
            "Length of the play's recorded conversation. A subtask's own conversation, the"
            " one its provider calls are fed, runs from its start's to its end's; None where"
            " no model conversation marked it."
        ),
    )


class Subtask(BaseModel):
    """One target of a chained episode, played in order on one record, in its own conversation.

    ``mission`` holds the instruction and goal from creation, and the answer once closed.
    """

    model_config = ConfigDict(extra="forbid")

    episode: int = Field(
        ge=0,
        description=(
            "Position in the HM3D scene file's episode list, or in the GOAT-Bench episode's"
            " task list."
        ),
    )
    task: Literal["object", "description", "image"] = Field(
        default="object",
        exclude_if=lambda v: v == "object",
        description=(
            "How the goal is given: by category, by a description of one instance, or by an"
            " image of one instance."
        ),
    )
    mission: Mission
    goal_image: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "An image task's goal picture, as its path under the episode's ``dashboard/``,"
            " which `agent.mapping.visual_memory.goal_image` reads; None for another task"
            " or before the subtask opens."
        ),
    )
    skipped: Literal["other_floor", "unreachable"] | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Why the subtask was never played: no goal view point lies on the start floor, or"
            " none on it has a navmesh route from the start. It scores as a failure. Only a"
            " record opened before every subtask was played carries one."
        ),
    )
    start: SubtaskStart | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="The counters it became active at; None until then.",
    )
    end: SubtaskStart | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="The counters the `finish` closing it ran at; None until then.",
    )
    task_note: str | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description=(
            "The note the model wrote as the subtask closed, followed by the engine's list"
            " of every observed object; it opens the next subtask's conversation. None for"
            " the last subtask and for an episode played in one conversation."
        ),
    )
    navigation_metrics: NavigationMetrics | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description=(
            "Scores of the stop that closed it, written once the episode has"
            " finished."
        ),
    )

    @property
    def unplayed(self) -> bool:
        """Whether creation ruled the subtask out, so the chain never offers it."""
        return self.skipped is not None


def chain_instruction(subtasks: list[Subtask]) -> str:
    """A benchmark episode's instruction: its tasks in play order, those opening offers."""
    return " → ".join(
        subtask.mission.instruction for subtask in subtasks if not subtask.unplayed
    )


class SurveyEvidence(BaseModel):
    """Per-floor durable evidence produced by live captures."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    semantic: dict[int, dict[int, int]] = Field(default_factory=dict)
    wall_cells: dict[int, set[int]] = Field(default_factory=dict)
    nav_wall_cells: dict[int, set[int]] = Field(default_factory=dict)
    floor_cells: dict[int, set[int]] = Field(
        default_factory=dict,
        description="Measured floor plus floor inferred at observed walls and obstacles.",
    )
    free_cells: dict[int, set[int]] = Field(
        default_factory=dict,
        description=(
            "Obstacle: cells along bearings where the depth sensor returned nothing, out to the"
            " view radius. Known, so fog and frontiers treat it as surveyed; not walkable and"
            " outside every area, since areas and routes read ``floor_cells``."
        ),
    )
    sight_cells: dict[int, set[int]] = Field(
        default_factory=dict,
        description="Cells some capture's depth sensor saw across at body height.",
    )
    shadow_cells: dict[int, set[int]] = Field(
        default_factory=dict,
        description=(
            "Cells within the view radius that some capture's body-height return hid. A cell"
            " also in ``sight_cells`` was seen across from another pose and is not hidden."
        ),
    )
    contact_cells: dict[int, set[int]] = Field(
        default_factory=dict,
        description=(
            "Cells the body's centre failed to enter when a collision cut a walk step short."
            " Routes exclude them and the cells sharing an edge with them, without the body-radius"
            " clearance walls receive."
        ),
    )
    vocabulary_cells: dict[int, dict[int, int]] = Field(
        default_factory=dict,
        exclude_if=lambda v: not v,
        description=(
            "Per floor, each floor cell a capture covered after `LiveState.vocabulary` gained a"
            " word, mapped to how many of its words the latest such capture searched for. The"
            " vocabulary only grows, so a cell was searched for word ``i`` where this exceeds"
            " ``i``; a cell absent was searched for none."
        ),
    )


def category_slug(category: str) -> str:
    """``category`` with whitespace runs as underscores, the stem of an instance label."""
    return re.sub(r"\s+", "_", category.strip())


def instance_label(instances: dict[str, Any], category: str) -> str:
    """The next label for ``category``, numbered after the labelled ``instances`` sharing it."""
    slug = category_slug(category)
    taken = sum(
        1 for instance in instances.values()
        if _field(instance, "label") and category_slug(_field(instance, "category")) == slug
    )
    return f"{slug}_{taken + 1}"


def _field(instance: Any, name: str) -> str:
    """One string field of a `LiveInstance` or of its serialized mapping."""
    if isinstance(instance, dict):
        return str(instance.get(name) or "")
    return str(getattr(instance, name) or "")


class LiveState(BaseModel):
    """Restartable live-scene facts; simulator resources and frames stay elsewhere."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    @model_validator(mode="before")
    @classmethod
    def _label_instances(cls, data: Any) -> Any:
        """Label each instance built without a label in discovery order, as a capture does."""
        if not isinstance(data, dict) or not isinstance(data.get("instances"), dict):
            return data
        instances = dict(data["instances"])
        if all(_field(instance, "label") for instance in instances.values()):
            return data
        labelled: dict[str, Any] = {}
        taken: dict[str, int] = {}
        for node_id, instance in instances.items():
            slug = category_slug(_field(instance, "category"))
            if not _field(instance, "label"):
                label = f"{slug}_{taken.get(slug, 0) + 1}"
                if isinstance(instance, dict):
                    instance = {**instance, "label": label}
                else:
                    instance.label = label
            taken[slug] = taken.get(slug, 0) + 1
            labelled[node_id] = instance
        return {**data, "instances": labelled}

    floor_index: int | None = Field(
        default=None, description="The floor selected when this episode started."
    )
    position: list[float] | None = None
    rotation: list[float] | None = None
    revealed_ids: dict[str, list[str]] = Field(default_factory=dict)
    settled_rooms: set[str] = Field(default_factory=set)
    no_frontier_rooms: set[str] = Field(default_factory=set)
    pose_history: list[list[float]] = Field(default_factory=list)
    look_poses: list[list[float]] = Field(
        default_factory=list,
        description="Captured positions and headings on the episode's selected floor.",
    )
    observation_required: bool = Field(
        default=False,
        description="A look is required before further translation after exploration.",
    )
    metres_since_look: float = Field(
        default=0.0, description="Route distance walked since the last sensor capture."
    )
    turned_deg: float = Field(
        default=0.0, ge=0.0, description="Body yaw turned over the episode, in degrees."
    )
    pitched_deg: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Sensor pitch travel over the episode, in degrees. A pitched capture counts the"
            " pitch away from level and the return to it."
        ),
    )
    actions: int | None = Field(
        default=None,
        ge=0,
        exclude_if=lambda v: v is None,
        description=(
            "Discrete robot actions executed so far, the stop excluded: each forward step,"
            " turn and tilt. None on a record converting its motion into actions,"
            " `metrics.actions_taken`."
        ),
    )
    en_route_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Instance ids a capture folded into the survey while walking, held for the next"
            " look to report alongside its own capture."
        ),
    )
    evidence: SurveyEvidence = Field(default_factory=SurveyEvidence)
    instances: dict[str, LiveInstance] = Field(default_factory=dict)
    openings: dict[str, list[Frontier]] = Field(default_factory=dict)
    frontier_count: int = Field(
        default=0,
        ge=0,
        exclude_if=lambda v: not v,
        description=(
            "The highest frontier number the episode has issued, across every floor and area."
            " A number stays with the frontier it named after that frontier closes."
        ),
    )
    origin: EpisodeFrame | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The start pose, recorded while the episode has taken no capture."
        ),
    )
    areas: dict[int, list[LiveArea]] = Field(
        default_factory=dict, description="Each floor's areas."
    )
    area_hues: dict[int, dict[str, str]] = Field(
        default_factory=dict,
        exclude_if=lambda v: not v,
        description=(
            "Per floor, the `mapshot.AREA_HUES` name each area id fills with on the model's"
            " map, as `mapshot.area_hues` assigned it. An area keeps its hue while it keeps"
            " its id; a record without it takes `mapshot.area_hues`'s deterministic pick."
        ),
    )
    segmentation_inputs: dict[int, str] = Field(
        default_factory=dict,
        description="Each floor's last segmented geometry and evidence digest.",
    )
    captures: int = 0
    camera_rig: CameraRigName = Field(
        default="habitat",
        description="The `agent.sim.CAMERA_RIGS` entry the episode is played with.",
    )
    body: Literal["habitat", "stretch"] = Field(
        default="habitat",
        exclude_if=lambda v: v == "habitat",
        description=(
            "The `agent.sim.BODIES` entry the episode moves with: its navmesh,"
            " rasters, routes and collisions."
        ),
    )
    perception: PerceptionName = Field(
        default="detector",
        description=(
            "Where every capture's objects come from: ``detector``, YOLO-World + SAM"
            " detections through `baselines.msgnav.perception`, prompted with ScanNet-200's"
            " classes and `vocabulary`, or, under ``no detector``, nowhere: each return is"
            " classed by its height."
        ),
    )
    vocabulary: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "Goal categories outside the detector's classes, added as each task opens, in"
            " order; every capture after the addition reads them."
        ),
    )
    detected: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "Every word the playing model named with `detect`, in order, detector classes"
            " included; captures after the call class what such a word names as"
            " `object_category.ADDED_WORD`."
        ),
    )
    reveal: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description=(
            "Whether the player is offered `reveal`, which shows it archived frames, as"
            " an agent-graph episode is. `play_episode` sets it."
        ),
    )

    def turned(self, degrees: float) -> None:
        """Add body yaw to the episode's turning, whichever way it went."""
        self.turned_deg = round(self.turned_deg + abs(float(degrees)), 3)

    def pitched(self, degrees: float) -> None:
        """Add one capture's sensor pitch away from level and back, and on a record counting
        `actions` the tilt actions down and back up."""
        self.pitched_deg = round(self.pitched_deg + 2.0 * abs(float(degrees)), 3)
        self.acted(2 * math.ceil(round(abs(float(degrees)) / sim.LOOK_PITCH_DEGREES, 6)))

    def acted(self, count: int = 1) -> None:
        """Add ``count`` executed robot actions on a record counting `actions`."""
        if self.actions is not None:
            self.actions += count

    @model_validator(mode="after")
    def _record_origin(self) -> "LiveState":
        """Record the start pose once an opened episode has one and no capture has run."""
        heading = sim.heading_of(self.rotation)
        if self.origin is None and not self.captures and self.position and heading is not None:
            self.origin = EpisodeFrame(position=list(self.position[:3]), heading=heading)
        return self


EvaluationOutcome = Literal["completed", "model_failed", "invalid"]


class RoundView(BaseModel):
    """What a round turn carries; `AgentSettings.view` sets it."""

    model_config = ConfigDict(extra="forbid")

    areas: bool = Field(
        default=True,
        description=(
            "Area fills on the map, the link lines, one line per area over the lines of the"
            " frontiers it holds, and each object token under the area holding it,"
            " ``A2:chair@(x,y)``."
        ),
    )
    frontiers: bool = Field(
        default=True, description="Frontier lines, and frontier edges on the map.",
    )
    lines: bool = Field(
        default=True,
        description=(
            "The link, area and frontier lines. Without them the map carries"
            " the structure alone: an area's tag and fill, a frontier's cells."
        ),
    )
    map: bool = Field(default=True, description="The semantic map of the body's floor.")
    frame: bool = Field(default=False, description="The latest colour frame captured.")
    pose: bool = Field(
        default=True, exclude_if=lambda v: v,
        description="The line giving the robot's compass heading.",
    )


#: Where a live episode's objects come from. ``detector``: YOLO-World + SAM, MSGNav's perception
#: pipeline: YOLO-World prompted with ScanNet-200's class list, SAM masks and merged 3D objects.
#: ``no detector``: no objects; every depth return is floor, wall or other object by its height.
PerceptionName = Literal["detector", "no detector"]


#: A method the map agent plays as: one `AgentSettings` preset each. ``agent-graph`` plays the
#: observed graph and has a vision model check an object with `reveal`. ``agent-geometric``
#: plays agent-graph's map without objects or areas, on `no detector` perception, and sees the house
#: through archived frames. ``agent-unpaced`` steers with `step` alone, on one conversation, and
#: sees the current frame each round, with no text.
AgentPreset = Literal["agent-graph", "agent-geometric", "agent-unpaced"]

#: A `agent.sim.CAMERA_RIGS` entry, which `types.CameraRigName` re-exports.
CameraRigName = Literal["habitat", "wide", "stretch"]

#: How a chained episode's subtasks share a conversation: each its own, opened by the
#: task note of the subtask before, or one across the episode.
ConversationMode = Literal["per_task", "episode"]

#: A tool a preset may withhold; `move` and `finish` are offered to every one. ``notes``
#: offers the `note` tool.
OptionalTool = Literal["reveal", "recall", "path", "notes", "detect"]

#: A kind of target `move` and `reveal` take, as `Target.kind` names it.
TargetKind = Literal["point", "object", "area", "frontier", "link"]

_ALL_TOOLS: list[OptionalTool] = ["reveal", "recall", "path", "notes", "detect"]
_ALL_TARGETS: list[TargetKind] = ["point", "object", "area", "frontier", "link"]


class AgentSettings(BaseModel):
    """Everything the three presets vary: what the round turn carries, which tools are offered
    and which targets `move` and `reveal` accept.

    `of` builds each named setting. An episode records the one it was played under as
    `EpisodeState.settings`, so a replay and the dashboard read what the model was given.
    """

    model_config = ConfigDict(extra="forbid")

    method: AgentPreset = Field(default="agent-graph", description="The preset played.")
    view: RoundView = Field(default_factory=RoundView, description="The round turn's parts.")
    tools: list[OptionalTool] = Field(
        default_factory=lambda: list(_ALL_TOOLS),
        description=(
            "The optional tools offered beside `move` and `finish`; ``notes`` offers the `note`"
            " tool."
        ),
    )
    targets: list[TargetKind] = Field(
        default_factory=lambda: list(_ALL_TARGETS),
        description=(
            "The target kinds `move` and `reveal` accept; a bare category counts as an object."
            " `reveal` also takes a camera pose."
        ),
    )
    conversation: ConversationMode = Field(
        default="per_task", exclude_if=lambda v: v == "per_task",
        description=(
            "How a chained episode's subtasks share a conversation: ``per_task`` plays each"
            " in a conversation of its own, opened by the model's task note followed by"
            " `text_map.with_objects` of the subtask before; ``episode`` plays every subtask"
            " in one conversation with no note."
        ),
    )
    perception: PerceptionName | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="The perception the setting plays on, where it fixes one.",
    )
    steps: bool = Field(
        default=False, exclude_if=lambda v: not v,
        description=(
            "Whether the model steers with `step`, a turn and a forward walk, in place of"
            " `move`, which routes to a target."
        ),
    )

    @classmethod
    def of(cls, method: AgentPreset = "agent-graph") -> "AgentSettings":
        """The named setting of ``method``.

        agent-graph offers each verb's own tool, the map and every target kind, and opens a
        task on the model's task note followed by the observed objects under their areas
        with the model's notes. agent-geometric is agent-graph with no semantic layer: on
        `no detector` perception, with no area fills, area targets, `recall`, `detect` or notes, it
        moves to points and frontiers and sees through the archived frames `reveal` returns.
        agent-unpaced steers with `step` alone on one conversation, on `no detector` perception, and
        reads the camera frame each round with no text.
        """
        if method == "agent-geometric":
            return cls(
                method=method, view=RoundView(areas=False), tools=["reveal", "path"],
                targets=["point", "frontier"], perception="no detector",
            )
        if method == "agent-unpaced":
            return cls(
                method=method, steps=True, tools=[], targets=[], perception="no detector",
                view=RoundView(
                    areas=False, frontiers=False, lines=False, map=False,
                    frame=True, pose=False,
                ),
                conversation="episode",
            )
        return cls()

    def conflicts_with(self, perception: str) -> bool:
        """Whether the setting fixes a perception other than ``perception``."""
        return self.perception is not None and perception != self.perception

    @property
    def name(self) -> str:
        """The name a run reads as: the preset."""
        return self.method

    def withheld(self) -> list[str]:
        """The optional tools this setting leaves out, ``notes`` included."""
        return [tool for tool in _ALL_TOOLS if tool not in self.tools]

    def accepts(self, kind: str) -> bool:
        """Whether `move` and `reveal` take a target of ``kind``; a category is an object."""
        return ("object" if kind == "category" else kind) in self.targets


class RoundContext(BaseModel):
    """How much context one round's provider pass read, and whether a summary followed it."""

    model_config = ConfigDict(extra="forbid")

    round: int = Field(ge=0, description="The rounds the episode had spent after this one.")
    subtask: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="The index of the subtask the round played in; None outside a chain.",
    )
    tokens: int = Field(ge=0, description="The context the pass read, in tokens.")
    reported: bool = Field(
        description=(
            "Whether the provider reported ``tokens`` as the input of the pass's one request;"
            " false where `turn.context_tokens` estimated it."
        ),
    )
    compacted: bool = Field(
        default=False, exclude_if=lambda v: not v,
        description="Whether the conversation was summarised after this round.",
    )
    summary_tokens: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description=(
            "The summary's length, its text at `turn.BYTES_PER_TOKEN`; None with no"
            " summary."
        ),
    )
    after: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description=(
            "The context left after the summary, as `turn.context_tokens` estimates it; None"
            " with no summary."
        ),
    )


class CommunicationBudget(BaseModel):
    """Limits on the frontier aims and standpoints a live candidate batch offers."""

    aim_distance_m: float = Field(default=5.0, gt=0, le=5, description="Maximum observed frontier aim distance.")
    aim_pan_deg: float = Field(default=90.0, gt=0, le=180, description="Maximum aim turn relative to body heading.")
    standpoint_samples: int = Field(default=8, ge=1, le=32, description="Maximum sampled frontier standpoints.")


class EpisodeState(BaseModel):
    """The contents of ``dashboard/state.json``: everything the episode has recorded.

    Area ids here are raw ids; `NavStateDoc` holds the display-id side, through `view`.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    schema_version: Literal[11] = 11
    revision: int = 0
    dataset: str
    house: str
    seed: int
    tag: str | None = Field(default=None, exclude_if=lambda v: v is None)
    batch_seed: int | None = Field(default=None, exclude_if=lambda v: v is None)
    difficulty: Literal[
        "same_room", "next_room", "distant_room", "different_room"
    ] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    benchmark_episode: BenchmarkEpisode | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    subtasks: list[Subtask] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="A chained episode's targets in play order; `mission` is the active one.",
    )
    active_subtask: int = Field(
        default=0, ge=0, exclude_if=lambda v: not v,
        description="Index into ``subtasks`` of the one being played.",
    )
    evaluation_outcome: EvaluationOutcome | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    max_tool_calls: int | None = Field(default=None, ge=1, exclude_if=lambda v: v is None)
    model_tool_calls: int = Field(default=0, ge=0)
    model_tool_call_rounds: int | None = Field(default=None, ge=0)
    communication_budget: CommunicationBudget = Field(default_factory=CommunicationBudget)
    object_handles: dict[str, int] = Field(default_factory=dict, description="Stable compact object ids keyed by observed node identity.")
    persistent_conversation: bool = False
    contexts: list[RoundContext] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description=(
            "One entry per model round `play_episode` played, in order: the context it read and"
            " whether a summary followed. Its peak is the episode's largest context."
        ),
    )
    settings: AgentSettings | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The setting `play_episode` played the episode under; None for a baseline in its"
            " own container."
        ),
    )
    code_commit: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The git commit the episode was opened on, `code_commit`; None where unknown.",
    )
    actions_unlimited: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description=(
            "Whether the episode plays under its method's own step budget: robot actions are"
            " counted and reported, and no task stops or fails at `metrics.MAX_ACTIONS`."
            " A baseline's episode sets it."
        ),
    )
    finished: bool = False
    graph: GraphState
    mission: Mission | None = None
    live: LiveState = Field(default_factory=LiveState)
    navigation_metrics: NavigationMetrics | None = None

    # ── serialization ──

    @property
    def setting(self) -> AgentSettings:
        """The setting the episode plays under: `settings`, or agent-graph's separate tools."""
        return self.settings or AgentSettings()

    @property
    def instruction(self) -> str:
        """The instruction of a chained episode: its subtasks' tasks in play order."""
        return chain_instruction(self.subtasks)

    @property
    def body(self) -> Literal["habitat", "stretch"]:
        """The body the episode moves with, `LiveState.body`."""
        return self.live.body

    @property
    def benchmark_camera_rig(self) -> Literal["wide", "stretch"] | None:
        """The rig the episode's benchmark is played with, or None.

        A GOAT-Bench episode plays the ``wide`` rig and an HM3D episode the ``stretch`` rig,
        the benchmark's own camera. A house with no benchmark episode names none.
        """
        if self.benchmark_episode is None:
            return None
        return "wide" if self.benchmark_episode.benchmark == "goat" else "stretch"

    def is_surveyed(self) -> bool:
        """True once a capture has folded into the live survey."""
        return bool(
            self.live.evidence.semantic
            or self.live.evidence.wall_cells
            or self.live.evidence.nav_wall_cells
            or self.live.evidence.floor_cells
            or self.live.instances
            or self.live.openings
            or self.live.captures
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the canonical, sorted schema-version-11 disk representation."""
        out: dict[str, Any] = {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "dataset": self.dataset,
            "house": self.house,
            "seed": self.seed,
            "tag": self.tag,
            "batch_seed": self.batch_seed,
            "difficulty": self.difficulty,
            **(
                {"benchmark_episode": self.benchmark_episode.model_dump()}
                if self.benchmark_episode else {}
            ),
            **(
                {
                    "subtasks": [subtask.model_dump() for subtask in self.subtasks],
                    "active_subtask": self.active_subtask,
                }
                if self.subtasks else {}
            ),
            "evaluation_outcome": self.evaluation_outcome,
            "max_tool_calls": self.max_tool_calls,
            "model_tool_calls": self.model_tool_calls,
            "model_tool_call_rounds": self.model_tool_call_rounds,
            "persistent_conversation": self.persistent_conversation,
            **({"contexts": [context.model_dump() for context in self.contexts]}
               if self.contexts else {}),
            **({"settings": self.settings.model_dump(mode="json")} if self.settings else {}),
            **({"code_commit": self.code_commit} if self.code_commit else {}),
            **({"actions_unlimited": True} if self.actions_unlimited else {}),
            "communication_budget": self.communication_budget.model_dump(),
            **({"object_handles": dict(self.object_handles)} if self.object_handles else {}),
            "finished": self.finished,
            "graph": {
                "location": self.graph.location,
                "visited_rooms": sorted(self.graph.visited_rooms),
                "traversed_edges": [list(edge) for edge in sorted(self.graph.traversed_edges)],
                "log": [entry.model_dump() for entry in self.graph.log],
                "steps": self.graph.steps,
                "metres": self.graph.metres,
                "visit_order": self.graph.visit_order,
                "area_names": {key: value.model_dump() for key, value in self.graph.area_names.items()},
                "area_aliases": dict(self.graph.area_aliases),
                **({"object_notes": {
                    key: value.model_dump() for key, value in self.graph.object_notes.items()
                }} if self.graph.object_notes else {}),
                **({"frontier_notes": {
                    key: value.model_dump() for key, value in self.graph.frontier_notes.items()
                }} if self.graph.frontier_notes else {}),
                **({"point_notes": [value.model_dump() for value in self.graph.point_notes]}
                   if self.graph.point_notes else {}),
                "concluded_rooms": sorted(self.graph.concluded_rooms),
                **({"call": self.graph.call.model_dump()} if self.graph.call else {}),
            },
            "mission": self.mission.model_dump() if self.mission else None,
            "live": None,
            "navigation_metrics": (
                self.navigation_metrics.model_dump() if self.navigation_metrics else None
            ),
        }
        out["live"] = {
            "floor_index": self.live.floor_index,
            "position": self.live.position,
            "rotation": self.live.rotation,
            "revealed_ids": self.live.revealed_ids,
            "settled_rooms": sorted(self.live.settled_rooms),
            "no_frontier_rooms": sorted(self.live.no_frontier_rooms),
            "pose_history": self.live.pose_history,
            "look_poses": self.live.look_poses,
            "observation_required": self.live.observation_required,
            "metres_since_look": self.live.metres_since_look,
            "turned_deg": self.live.turned_deg,
            "pitched_deg": self.live.pitched_deg,
            "actions": self.live.actions,
            "evidence": {
                "semantic": {
                    str(floor): {str(cell): k for cell, k in sorted(layer.items())}
                    for floor, layer in sorted(self.live.evidence.semantic.items())
                },
                "wall_cells": {
                    str(floor): sorted(layer)
                    for floor, layer in sorted(self.live.evidence.wall_cells.items())
                },
                "nav_wall_cells": {
                    str(floor): sorted(layer)
                    for floor, layer in sorted(self.live.evidence.nav_wall_cells.items())
                },
                "floor_cells": {
                    str(floor): sorted(layer)
                    for floor, layer in sorted(self.live.evidence.floor_cells.items())
                },
                "free_cells": {
                    str(floor): sorted(layer)
                    for floor, layer in sorted(self.live.evidence.free_cells.items())
                },
                "sight_cells": {
                    str(floor): sorted(layer)
                    for floor, layer in sorted(self.live.evidence.sight_cells.items())
                },
                "shadow_cells": {
                    str(floor): sorted(layer)
                    for floor, layer in sorted(self.live.evidence.shadow_cells.items())
                },
                "contact_cells": {
                    str(floor): sorted(layer)
                    for floor, layer in sorted(self.live.evidence.contact_cells.items())
                },
                **({"vocabulary_cells": {
                    str(floor): {str(cell): count for cell, count in sorted(layer.items())}
                    for floor, layer in sorted(self.live.evidence.vocabulary_cells.items())
                }} if self.live.evidence.vocabulary_cells else {}),
            },
            "instances": {
                node_id: instance.model_dump()
                for node_id, instance in sorted(self.live.instances.items())
            },
            "openings": {
                room: [frontier.model_dump() for frontier in frontiers]
                for room, frontiers in sorted(self.live.openings.items())
            },
            **({"frontier_count": self.live.frontier_count} if self.live.frontier_count else {}),
            **({"origin": self.live.origin.model_dump()} if self.live.origin else {}),
            "areas": {
                str(floor): [area.model_dump() for area in found]
                for floor, found in sorted(self.live.areas.items())
            },
            **({"area_hues": {
                str(floor): dict(sorted(hues.items()))
                for floor, hues in sorted(self.live.area_hues.items())
            }} if self.live.area_hues else {}),
            "captures": self.live.captures,
            "camera_rig": self.live.camera_rig,
            **({} if self.live.body == "habitat" else {"body": self.live.body}),
            **({} if self.live.perception == "detector" else {"perception": self.live.perception}),
            **({"vocabulary": list(self.live.vocabulary)} if self.live.vocabulary else {}),
            **({"detected": list(self.live.detected)} if self.live.detected else {}),
            **({"reveal": True} if self.live.reveal else {}),
        }
        for key, value in (self.live.evidence.model_extra or {}).items():
            out["live"]["evidence"].setdefault(key, value)
        for key, value in (self.live.model_extra or {}).items():
            out["live"].setdefault(key, value)
        for key, value in (self.graph.model_extra or {}).items():
            out["graph"].setdefault(key, value)
        for key, value in (self.model_extra or {}).items():
            out.setdefault(key, value)
        return out

    def to_json_text(self) -> str:
        """Return the text ``nav_state.save`` writes to ``dashboard/state.json``."""
        return json.dumps(self.to_dict(), separators=(",", ":"))

    @classmethod
    def from_json_text(cls, text: str) -> "EpisodeState":
        return cls.model_validate(json.loads(text))

    @classmethod
    def load(cls, path: Path) -> "EpisodeState":
        return cls.from_json_text((Path(path) / "dashboard" / "state.json").read_text())

    def save(self, path: Path) -> None:
        """Write this state to ``dashboard/state.json`` in the episode directory ``path``.

        The write goes through `write_atomic`, since the record is read while it is written.
        """
        path = Path(path)
        (path / "dashboard").mkdir(parents=True, exist_ok=True)
        write_atomic(path / "dashboard" / "state.json", self.to_json_text())

    def view(self) -> Any:
        """The `NavStateDoc` this state projects to.

        `agent.mapping.nav` is imported here rather than at module scope: it reads the ground truth
        through `agent.sim.world`, which reads `DATA_ROOT` from this module.
        """
        from agent.mapping import nav  # noqa: PLC0415 -- deferred, see above

        return nav.project(self)


# ── The log: dashboard/status.json ──────────────────────────────────────────


class EpisodeStatus(BaseModel):
    """``dashboard/status.json``: whether the episode is still in progress, and its error."""

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    running: bool = False
    error: str | None = None


def write_atomic(path: Path, text: str) -> None:
    """Write ``text`` to ``path`` so no reader ever sees half of it.

    The record is read while it is written: `agent.actions.dashboard.sync_state` polls
    ``state.json`` every 50 ms and a paced walk saves at every sample. ``Path.write_text``
    truncates the file first, and a reader landing in between gets whatever had been flushed --
    one read in five raised ``JSONDecodeError`` over four seconds against a 0.13 MB
    ``state.json``, which ended the page's state stream and blanked its map. The text lands in
    a sibling temp file that `os.replace` renames over the target, which is atomic on POSIX.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    temporary = Path(name)
    try:
        with os.fdopen(handle, "w") as f:
            f.write(text)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def dashboard_dir(path: Path) -> Path:
    """The episode directory's ``dashboard/``, created if absent.

    The JSON bookkeeping sits here, apart from the episode's archived captures.
    """
    d = Path(path) / "dashboard"
    d.mkdir(parents=True, exist_ok=True)
    return d


def write_status(path: Path, running: bool, error: str | None = None) -> None:
    """Write ``dashboard/status.json`` for the episode directory ``path``."""
    write_atomic(
        dashboard_dir(path) / "status.json",
        EpisodeStatus(running=running, error=error).model_dump_json(),
    )


def read_status(episode_id: str) -> EpisodeStatus:
    """One episode's status, defaulting to not running where the file is absent."""
    status_path = EPISODES_DIR / episode_id / "dashboard" / "status.json"
    if not status_path.exists():
        return EpisodeStatus()
    return EpisodeStatus.model_validate_json(status_path.read_text())


# ── The view: nav_state.md ──────────────────────────────────────────────────
# Room ids below are display ids (``A0``, ``hallway_1``), and every field reports what the
# episode has revealed.

_INDENT = "    "

# `agent.mapping.nav.location_status`' outcomes, keyed by the status reported here.
_LOCATION_STATUS_TEXT: dict[str, str] = {
    "needs_look_around": "NOT fully explored: call look here before anything else",
    "concluded_early": "concluded early (not exhaustive): OK to move on",
    "done": "fully explored: OK to move on",
}

_CONCLUDED_MARKER = "(concluded early by judgment -- NOT exhaustively explored, more may exist)"
_EDGES_HEADER = "## edges"

#: What the model reads for observed objects no named area holds yet: a line in a look report
#: and a section heading in ``nav_state.md``.
UNPLACED_LABEL = "seen, in no area yet"
_UNPLACED_HEADER = f"## {UNPLACED_LABEL}"
_UNKNOWN = "???"
#: A room heading with no type on it. The segmentation is a reading of the floor rather than a
#: room the house declares, so a block carries this until a type claim replaces it.
#: `agent.mapping.wire.live_graph` labels its room nodes the same.
UNNAMED_ROOM = "unknown area"

_RE_FRONTIER = re.compile(r"^(?P<room>.+):F(?P<door>\d+)$")
_RE_FRONTIER_MARK = re.compile(r":F\d+\b")


def frontier_ref(room: str, door: int) -> str:
    """``A0:F2``: the reference naming frontier ``door`` of ``room``."""
    return f"{room}:F{door}"


def split_frontier_ref(ref: str) -> tuple[str, int] | None:
    """``(room, door)`` for ``A0:F2``."""
    match = _RE_FRONTIER.match(ref)
    return (match["room"], int(match["door"])) if match is not None else None


def is_frontier_ref(text: str) -> bool:
    """Whether ``text`` holds an ``A0:F2`` frontier reference."""
    return _RE_FRONTIER_MARK.search(text) is not None
_RE_PLACEMENT = re.compile(
    r"^(?P<head>.*?) at (?P<bearing>-?\d+)°, (?P<distance>\d+(?:\.\d+)?) m"
    r"(?:, (?P<extent>\d+(?:\.\d+)?) m²)?(?:, (?P<width>\d+(?:\.\d+)?) m wide)?$"
)


class Placement(BaseModel):
    """Where a thing stands from the body: world bearing, straight-line distance, extent.

    ``bearing_deg`` shares the frame of the body's facing: degrees of ``atan2(dx, dz)`` in the
    world's XZ plane, in ``(-180, 180]``. A distance is measured from the body's pose when the
    view was projected.
    """

    bearing_deg: int = Field(description="World bearing from the body, in degrees.")
    distance_m: float = Field(description="Straight-line floor distance from the body, in metres.")
    extent_m2: float | None = Field(
        default=None,
        description="Surveyed floor area, in square metres; set on areas alone.",
        exclude_if=lambda value: value is None,
    )
    width_m: float | None = Field(
        default=None,
        description=(
            "Width in metres: a frontier's border cells, or the boundary two connected areas"
            " share, times the voxel size; set on links alone."
        ),
        exclude_if=lambda value: value is None,
    )

    def token(self) -> str:
        """``@<bearing>/<metres>``, or ``@<bearing>/<metres>/<width>`` on a link, the placement
        ``nav_state.md`` writes after a name."""
        text = f"@{self.bearing_deg}/{self.distance_m:.1f}"
        return text if self.width_m is None else f"{text}/{self.width_m:.1f}"

    def render(self) -> str:
        text = f"at {self.bearing_deg}°, {self.distance_m:.1f} m"
        if self.extent_m2 is not None:
            text += f", {self.extent_m2:g} m²"
        return text if self.width_m is None else f"{text}, {self.width_m:.1f} m wide"


def split_placement(text: str) -> tuple[str, Placement | None]:
    """``text`` without a trailing `Placement.render` suffix, and the placement it carried."""
    match = _RE_PLACEMENT.match(text)
    if match is None:
        return text, None
    extent, width = match["extent"], match["width"]
    return match["head"], Placement(
        bearing_deg=int(match["bearing"]),
        distance_m=float(match["distance"]),
        extent_m2=float(extent) if extent is not None else None,
        width_m=float(width) if width is not None else None,
    )


def _placed(text: str, place: Placement | None) -> str:
    """``text`` followed by ``place``'s rendering, where one is set."""
    return text if place is None else f"{text} {place.render()}"
class KnownNode(BaseModel):
    """One revealed node in a room, at its ground-truth indentation.

    ``depth`` stores that indentation in units of four spaces. A
    node whose real parent is still unrevealed appears at depth 2 with no depth-1 line above it.
    ``children`` attaches each node to the nearest preceding shallower one.

    ``unknown_children`` marks the ``???`` placeholder underneath a materialized graph node
    while its area remains open. Live graphs mark uncertainty once per area. The placeholder
    reports nothing about whether this node contains anything.
    """

    label: str
    depth: int
    unconfirmed: bool = Field(
        default=False,
        description="Whether the node-to-area connection is hypothetical.",
        exclude_if=lambda value: not value,
    )
    unknown_children: bool = False
    place: Placement | None = Field(default=None, exclude_if=lambda value: value is None)
    children: list["KnownNode"] = Field(default_factory=list)

    def walk(self) -> Iterator["KnownNode"]:
        """Yield this node and its descendants in file order."""
        yield self
        for child in self.children:
            yield from child.walk()

    def render(self) -> list[str]:
        indent = _INDENT * self.depth
        marker = "~" if self.unconfirmed else ""
        lines = [_placed(f"{indent}{marker}{self.label}", self.place)]
        if self.unknown_children:
            lines.append(f"{indent}{_INDENT}{_UNKNOWN}")
        for child in self.children:
            lines.extend(child.render())
        return lines


def category_tree(nodes: list[KnownNode], depth: int = 0) -> list[str]:
    """Indented lines for ``nodes``, collapsing same-category leaf siblings into ``category xN``.

    A node with children or a ``???`` placeholder keeps its own line, label, and placement, so
    ``wall_1`` and ``wall_2`` each show what hangs on them. Leaves of one category merge, and the
    group carries its nearest member's placement. Unconfirmed nodes group apart from confirmed
    ones and carry ``~``. `RoomView.render` folds through it on request; recall lists every member.
    """
    groups: dict[tuple[str, bool, str], list["KnownNode"]] = {}
    for node in nodes:
        key = node.label if node.children or node.unknown_children else ""
        groups.setdefault(
            (re.sub(r"_\d+$", "", node.label), node.unconfirmed, key), [],
        ).append(node)
    lines = []
    for (category, unconfirmed, _parent), members in groups.items():
        name = members[0].label if len(members) == 1 else f"{category} x{len(members)}"
        placed = [member.place for member in members if member.place is not None]
        nearest = min(placed, key=lambda place: place.distance_m, default=None)
        line = f"{'    ' * depth}{'~' if unconfirmed else ''}{name}"
        lines.append(line if nearest is None else f"{line} {nearest.render()}")
        if any(member.unknown_children for member in members):
            lines.append(f"{'    ' * (depth + 1)}???")
        lines.extend(category_tree(
            [child for member in members for child in member.children], depth + 1,
        ))
    return lines


class RoomView(BaseModel):
    """One area block headed by its display id and an optional semantic label.

    ``label`` remains structural when it equals `UNNAMED_ROOM`, but the heading omits that
    redundant text. ``kitchen?`` renders the model's own label for the area.

    ``entered`` is false for an area a live capture has only glimpsed through a frontier. The
    heading carries no redundant status text; parsing recovers entered areas from ``location``
    and walked edges.
    """

    display_id: str
    label: str
    is_current: bool = False
    entered: bool = True
    place: Placement | None = Field(default=None, exclude_if=lambda value: value is None)
    nodes: list[KnownNode] = Field(default_factory=list)
    concluded_early: bool = False
    unknown_remaining: bool = Field(
        default=False,
        description="Whether further observations may reveal more in this area.",
    )
    unsearched: dict[str, int] = Field(
        default_factory=dict,
        exclude_if=lambda value: not value,
        description=(
            "Detector vocabulary words, in the order added, that captures searched for over"
            " less than all of the area's floor, each with the whole percent of its floor cells"
            " they searched."
        ),
    )

    def render(self, *, fold: bool = False) -> list[str]:
        """The area block; ``fold`` collapses leaf siblings as `category_tree` does."""
        label = "" if self.label == UNNAMED_ROOM else f": {self.label}"
        lines = [_placed(f"## {self.display_id}{label}", self.place)]
        if fold:
            lines.extend(f"{_INDENT}{line}" for line in category_tree(self.nodes))
        else:
            lines.extend(line for node in self.nodes for line in node.render())
        if self.concluded_early:
            lines.append(f"{_INDENT}{_CONCLUDED_MARKER}")
        return lines

    def render_model(self) -> str:
        """Render room members and known object-parent relationships.

        Nodes with no known immediate object parent appear in the bare room list.
        Depths retain unknown parentage; JSON quoting escapes label delimiters.
        """
        label = "" if self.label == UNNAMED_ROOM else f": {self.label}"
        lines = [f"## {self.display_id}{label}"]
        parents: dict[str, list[str]] = {}
        members: list[str] = []
        unconfirmed: list[str] = []
        for root in self.nodes:
            if root.unconfirmed:
                unconfirmed.append(root.label)
                continue
            members.append(_graph_label(root.label))
            for node in root.walk():
                for child in node.children:
                    if child.depth == node.depth + 1:
                        parents.setdefault(_graph_label(node.label), []).append(
                            _graph_label(child.label)
                        )
                    else:
                        members.append(_graph_label(child.label))
        if members:
            lines.append(", ".join(members))
        lines.extend(f"{parent}: {', '.join(children)}" for parent, children in parents.items())
        lines.extend(f"{_INDENT}~{node}" for node in unconfirmed)
        if self.unknown_remaining or any(
            node.unknown_children for root in self.nodes for node in root.walk()
        ):
            lines.append("observation: open")
        if self.concluded_early:
            lines.append("explored: yes")
        return "\n".join(lines)


def _graph_label(label: str) -> str:
    """Quote graph delimiters and reserved parent names in action labels."""
    if re.fullmatch(r"[\w./-]+", label) and label not in {
        "observation", "explored",
    }:
        return label
    return json.dumps(label, ensure_ascii=False)


class TraversedEdge(BaseModel):
    """``bathroom_4:entryway_foyer_lobby_0`` -- a door already walked through, with both
    endpoints known."""

    kind: Literal["traversed"] = "traversed"
    a: str
    b: str
    place: Placement | None = Field(
        default=None,
        description="Where ``b``'s centroid stands from ``a``'s.",
        exclude_if=lambda value: value is None,
    )

    def render(self) -> str:
        return _placed(f"{self.a}:{self.b}", self.place)


class ObservedEdge(BaseModel):
    """Two surveyed areas visibly joined across their shared floor boundary."""

    kind: Literal["observed"] = "observed"
    a: str
    b: str
    place: Placement | None = Field(
        default=None,
        description="Where ``b``'s centroid stands from ``a``'s.",
        exclude_if=lambda value: value is None,
    )

    def render(self) -> str:
        return _placed(f"{self.a}~{self.b}", self.place)


class OpenDoor(BaseModel):
    """A numbered surveyed-floor boundary of ``room`` into unseen space that no walk has
    crossed, ``A0:F2``: no area exists across it yet."""

    kind: Literal["open_door"] = "open_door"
    room: str
    door: int
    unseen_boundary: bool = Field(default=False, exclude_if=lambda value: not value)
    place: Placement | None = Field(default=None, exclude_if=lambda value: value is None)

    def render(self) -> str:
        return _placed(frontier_ref(self.room, self.door), self.place)


EdgeLine = TraversedEdge | ObservedEdge | OpenDoor


class MissionView(BaseModel):
    """The ``instruction:`` line, present for an episode carrying one.

    One line in two parts joined by ``" -- "``: the instruction, and the answer once `finish`
    has named one.
    """

    instruction: str
    answer: list[str] = Field(default_factory=list, description="Labels, as the view reads them.")
    answered_step: int | None = None

    def render(self) -> str:
        head = f"instruction: {self.instruction!r}"
        if self.answered_step is None:
            return f"{head} -- unanswered"
        named = ", ".join(self.answer) if self.answer else "nothing"
        return f"{head} -- ANSWERED with {named}, step {self.answered_step}"


class NavStateDoc(BaseModel):
    """The fog-of-war view of an episode, in display ids.

    `render` writes it as Markdown text. To change what a step reads, mutate
    `EpisodeState` and let `agent.mapping.nav.project` re-derive this; `render` serves reading, diffing
    and tests.
    """

    dataset: str
    house: str
    location: str  # display id
    location_status: str = Field(
        default="done",
        description="Derived area status for programmatic consumers; omitted from the report.",
    )
    mission: MissionView | None = None
    progress: NavigationProgress | None = None
    edges: list[EdgeLine] = Field(default_factory=list)
    unplaced: list[str] = Field(
        default_factory=list,
        description=(
            "Observed non-structural objects no named area holds yet, by display name. A"
            " capture files the objects around a body whose own area is not segmented under"
            " the empty location, so no room block lists them."
        ),
    )
    rooms: list[RoomView] = Field(default_factory=list)
    def room(self, display_id: str) -> RoomView | None:
        return next((r for r in self.rooms if r.display_id == display_id), None)

    @property
    def current_room(self) -> RoomView | None:
        return self.room(self.location)

    def model_blocks(self) -> dict[str, str]:
        """Return compact model report sections in document order."""
        head = ["# nav_state.md", f"location: {self.location}"]
        if self.mission:
            head.append(self.mission.render())
        if self.progress is not None:
            head.extend(self.progress.render(for_model=True))
        blocks = {
            "state": "\n".join(head),
            "edges": "\n".join([_EDGES_HEADER, *(e.render() for e in self.edges)]),
        }
        if self.unplaced:
            blocks["unplaced"] = "\n".join(
                [_UNPLACED_HEADER, *(f"{_INDENT}{name}" for name in self.unplaced)]
            )
        blocks.update((f"room {room.display_id}", "\n".join(room.render())) for room in self.rooms)
        return blocks

    def render(self, *, for_model: bool = False) -> str:
        """Render the document, omitting diagnostic progress from model reports.

        The default form carries the full progress fields.
        Model reports retain route and observation feedback.
        """
        if for_model:
            return "\n\n".join(self.model_blocks().values()) + "\n"
        out = [
            "# nav_state.md",
            f"GT = {self.dataset}/{self.house}/",
            f"location: {self.location}",
        ]
        if self.mission:
            out.append(self.mission.render())
        if self.progress is not None:
            if for_model:
                out.extend(self.progress.render(for_model=True))
            else:
                out.extend(["", "## progress", *self.progress.render()])
        out.append("")
        out.append(_EDGES_HEADER)
        out.extend(e.render() for e in self.edges)
        if self.unplaced:
            out.extend(["", _UNPLACED_HEADER, *(f"{_INDENT}{name}" for name in self.unplaced)])
        for room in self.rooms:
            out.append("")
            out.extend(room.render())
        return "\n".join(out) + "\n"


# ── The whole episode ───────────────────────────────────────────────────────


class Episode(BaseModel):
    """One episode directory: the record, the view, and the log.

    ``view`` is the projection of ``state``, `EpisodeState.view`.
    """

    model_config = ConfigDict(extra="allow", validate_assignment=True)

    episode_id: str
    state: EpisodeState
    view: NavStateDoc | None = None
    status: EpisodeStatus = Field(default_factory=EpisodeStatus)

    @property
    def steps(self) -> int:
        """Steps taken, from `GraphState.steps`. A declined call costs no step."""
        return self.state.graph.steps


def episode_dir(episode_id: str) -> Path:
    return EPISODES_DIR / episode_id


def list_episodes() -> list[str]:
    """Every episode with a saved state, the definition ``nav_state.list_episodes`` uses."""
    if not EPISODES_DIR.exists():
        return []
    return sorted(p.parent.parent.name for p in EPISODES_DIR.glob("*/dashboard/state.json"))


class EpisodeHeader(BaseModel):
    """The identifying scalars `EpisodeState` serializes before its first nested value."""

    dataset: str
    house: str
    seed: int
    tag: str | None = None


#: Bytes of ``state.json`` that hold `EpisodeHeader`'s fields.
HEADER_BYTES = 4096

_HEADER_FIELD = re.compile(r'"(dataset|house|seed|tag)"\s*:\s*("(?:[^"\\]|\\.)*"|-?\d+|null)')


def read_episode_header(episode_id: str) -> EpisodeHeader | None:
    """Parse `EpisodeHeader` from the head of a saved state without reading the rest.

    The scan stops at the first nested object or list, so a nested ``tag`` key is never read.
    Returns ``None`` for a missing record or a head lacking ``dataset``, ``house`` or ``seed``.
    """
    try:
        with (episode_dir(episode_id) / "dashboard" / "state.json").open("rb") as record:
            head = record.read(HEADER_BYTES).decode("utf-8", "ignore")
    except OSError:
        return None
    scalars = re.split(r"[{\[]", head.lstrip()[1:], maxsplit=1)[0]
    fields = {name: json.loads(value) for name, value in _HEADER_FIELD.findall(scalars)}
    try:
        return EpisodeHeader.model_validate(fields)
    except ValueError:
        return None


def load_episode_state(episode_id: str) -> EpisodeState | None:
    """Read the episode's state."""
    return EpisodeState.load(episode_dir(episode_id))


def load_episode(episode: str | Path) -> Episode:
    """Load by episode id or directory path. ``dashboard/state.json`` is required; the status
    is optional."""
    path = Path(episode) if isinstance(episode, Path) else episode_dir(episode)
    dashboard = path / "dashboard"
    status_path = dashboard / "status.json"
    state = EpisodeState.load(path)
    return Episode(
        episode_id=path.name,
        state=state,
        view=state.view(),
        status=(
            EpisodeStatus.model_validate_json(status_path.read_text())
            if status_path.exists()
            else EpisodeStatus()
        ),
    )

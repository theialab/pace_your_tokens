"""Type the values that cross more than one action's ports.

A type introduced and read by exactly one action lives in that action's
``agent/actions/<group>/<action>.py``. A type carried by several actions, or returned by
`agent.engine` below them, lives here: putting it under ``actions/`` would make
`agent.engine` import ``actions/__init__.py``, which imports the actions, which import
`agent.engine`. A model an episode record stores, such as `MoveResult` on
`agent.state.StepRecord.value` or `AgentSettings`, lives in `agent.state`,
which this module imports, and is re-exported here.

Two kinds of value, carried differently by the schemas that declare them.

**Grouped literals.** An action's scalar arguments -- a room type, a reason, a door reference
-- travel together in one model on one port. `a11.actions.describe.json_schema_for` derives a
port's JSON Schema from its ``typeinfo`` alone, so a description written on an
`a11.ActionPortSchema` carrying a bare ``str`` never reaches a model reading the tool
definition, while a field description on a `pydantic.BaseModel` does. Grouping is what makes
the arguments self-describing.

**Objects.** A prediction and a pose are values in their own right, so each has its own port.
Where an action takes many of them, the port is a stream and the handler reads it as it fills.

A port carrying one of these declares the model's dotted name through
its dotted registry name, exposing its structure to a caller.
"""

from __future__ import annotations

import copy
import re
from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel, ConfigDict, Field, model_validator,
)

from agent import state as episode_state
from agent.state import (
    AgentPreset, AgentSettings, AreaName, CallValue, Detected, DetectedWord,
    BenchmarkEpisode, FloorRoute, Mission, MoveResult, NodeRef,
    PerceptionName, Recall,
    RecallEntry, Revealed, RevealedFrame, ROUTE_STRETCH_M, RouteLine, Routes,
    RoundView, UNSEEN_FLOOR,
)

#: What a model sends is validated whole: an unrecognised field fails the call instead of
#: being dropped. Spread onto every model a caller fills in.
STRICT = ConfigDict(extra="forbid")

#: The first field of a playable request. It defaults to the episode
#: `agent.engine.pinned` binds, so a model's tool definitions omit it; an unbound
#: caller names it, or the empty default fails validation.
EpisodeId = Annotated[str, Field(
    min_length=1,
    validate_default=True,
    default_factory=lambda: episode_state.PINNED.get() or "",
    description="The episode this call is about. Defaults to the bound episode.",
)]


#: How `note` describes its ``notes`` field.
NOTES = (
    "Up to 8 notes to keep, written before the call runs at no cost: a target to a note of a few"
    " words, an area's purpose in one to three, shown after the target wherever it is"
    " listed. An empty note clears one."
)


def lone_target(data: Any, field: str) -> Any:
    """``data`` with a lone ``target`` string read as the one entry of the list ``field``, the
    form a model sends where it names one target; any other input is left as it came."""
    if isinstance(data, dict) and isinstance(data.get("target"), str) and field not in data:
        return {**{key: value for key, value in data.items() if key != "target"},
                field: [data["target"]]}
    return data


def without_fields(
    definition: dict[str, Any], fields: tuple[str, ...] = ("episode_id",),
) -> dict[str, Any]:
    """A tool ``definition`` with ``fields`` dropped from its ``request`` model.

    A bound registry defaults `EpisodeId` to its own episode, so a model never fills it; a
    setting withholding ``notes`` drops that field of `move` and `finish` the same way.
    """
    inputs = definition.get("input_schema") or {}
    request = (inputs.get("properties") or {}).get("request")
    if not isinstance(request, dict):
        return definition
    inputs = copy.deepcopy(inputs)
    request = inputs["properties"]["request"]
    if "$ref" in request:
        request = inputs.get("$defs", {}).get(request["$ref"].rsplit("/", 1)[-1], {})
    for field in fields:
        request.get("properties", {}).pop(field, None)
    required = [name for name in request.pop("required", []) if name not in fields]
    if required:
        request["required"] = required
    return {**definition, "input_schema": inputs}


def call_fields(arguments: Any) -> dict[str, Any]:
    """A recorded tool call's request fields, sent flat or inside ``request``."""
    if not isinstance(arguments, dict):
        return {}
    request = arguments.get("request")
    return request if isinstance(request, dict) else arguments


#: MSGNav in its own container, perceiving as the episode's `PerceptionName` says.
MsgnavType = Literal["msgnav"]

#: 3D-Mem in its own container, perceiving as the episode's `PerceptionName` says.
Mem3dType = Literal["3d-mem"]

#: A `agent.sim.CAMERA_RIGS` entry: ``habitat``, habitat-lab's agent camera,
#: ``wide``, 3D-Mem's and MSGNav's, or ``stretch``, the Stretch head camera of HM3D and GOAT-Bench.
CameraRigName = episode_state.CameraRigName

#: A method a run can be launched under: the map agent's presets (`AgentPreset`), which play
#: through `play_episode`'s loop. MSGNav and 3D-Mem run in their own containers, outside it.
MethodType = AgentPreset


class EvidenceLine(BaseModel):
    """One indivisible observed relation or state fact in a decision projection."""

    text: str
    area: str = ""
    references: list[str] = Field(default_factory=list)


class FrontierFacts(BaseModel):
    """Measured facts about one unwalked frontier, from observed state alone."""

    route_status: str = Field(description="`FloorRoute.status` of the route from here.")
    route_m: float | None = Field(default=None, description="Route length in metres.")
    unsurveyed_m: float | None = Field(
        default=None, description="Route metres over floor no capture surveyed.",
    )
    width_m: float = Field(description="The opening's border cells times the voxel size, in metres.")
    arrived: int = Field(default=0, ge=0, description="`Frontier.arrived`.")
    gained_m2: float | None = Field(default=None, description="`Frontier.gained_m2`.")

    def render(self) -> str:
        route = (
            f"route={self.route_m:.1f}m" if self.route_m is not None
            else f"route={self.route_status}"
        )
        if self.unsurveyed_m:
            route += f" unsurveyed={self.unsurveyed_m:.1f}m"
        text = f"{route} width={self.width_m:.1f}m"
        if self.arrived:
            text += f" arrived={self.arrived}"
        if self.gained_m2 is not None:
            text += f" gained={self.gained_m2:.1f}m²"
        return text


class Target(BaseModel):
    """One entry of the shared target set, resolved against an episode snapshot.

    `agent.episode.points.resolve` reads ``@(x,y)``, ``category@(x,y)``, ``A<n>``,
    ``F<n>`` (or ``A0:F1`` under its area), ``A1:A2`` and a bare category.
    """

    kind: Literal["point", "object", "area", "frontier", "link", "category"]
    ref: str = Field(description="The canonical text naming it, such as `object@(1.8,-2.6)`.")
    point: list[float] = Field(
        default_factory=list,
        description="Its point in world metres, ``[x, y, z]``; empty for a category.",
    )
    node_id: str = Field(default="", description="The object's live instance id.")
    area: str = Field(default="", description="The raw area id: the area, or a link's first.")
    other: str = Field(default="", description="A link's second raw area id.")
    opening: str = Field(default="", description="The frontier's `Frontier.id`.")
    category: str = Field(default="", description="The category an object or category names.")


class GraphMatch(BaseModel):
    """An observed object or surveyed frontier named by the navigation view."""

    ref: str = Field(description="Exact qualified reference accepted by walk.")
    kind: Literal["object", "frontier"]
    category: str = Field(description="Observed category, or frontier.")
    area: str = Field(description="Display id of the area containing this reference.")


class GraphMatches(BaseModel):
    """Exact matches and an optional area subgraph from one episode snapshot."""

    revision: int
    matches: list[GraphMatch] = Field(default_factory=list)
    document: GraphDocument | None = Field(
        default=None,
        description="Observed subgraph for the requested area.",
        exclude_if=lambda value: value is None,
    )
    area_name: AreaName | None = None
    connections: list[str] = Field(default_factory=list)

    def render(self) -> str:
        if self.document is not None:
            lines = [self.document.render()]
            if self.area_name is not None:
                lines.extend([
                    "", f"model name: {self.area_name.display_alias}?",
                    f"name reason: {self.area_name.reason}",
                ])
                if self.area_name.evidence:
                    lines.append("name evidence: " + ", ".join(self.area_name.evidence))
                for claim in self.area_name.inherited:
                    lines.extend([
                        f"inherited name: {claim.alias}?",
                        f"inherited reason: {claim.reason}",
                    ])
                    if claim.evidence:
                        lines.append("inherited evidence: " + ", ".join(claim.evidence))
            if self.connections:
                lines.extend(["", "connections: " + ", ".join(self.connections)])
            frontiers = [item.ref for item in self.matches if item.kind == "frontier"]
            if frontiers:
                lines.extend(["", "observed frontiers: " + ", ".join(frontiers)])
            return "\n".join(lines)
        lines = [f"Observed graph, revision {self.revision}:"]
        lines.extend(f"{item.ref}: {item.category} ({item.kind})" for item in self.matches)
        if not self.matches:
            lines.append("No observed matches.")
        return "\n".join(lines)


class SpatialGrounding(BaseModel):
    """Surveyed-floor meaning of one resolved graph reference."""

    revision: int
    reference: str
    kind: Literal["pose", "area", "object", "frontier", "view", "boundary"]
    floor_index: int
    cells: set[int] = Field(
        default_factory=set,
        description="Surveyed walkable cells where the body may satisfy the reference.",
    )
    heading: float | None = Field(
        default=None,
        description="World heading required at the selected cell for an observation.",
    )


class GraphDocument(BaseModel):
    """One observed area's deterministic ranking document."""

    area: str
    objects: list[str] = Field(default_factory=list)
    nearby_context: list[str] = Field(
        default_factory=list,
        description="Observed nearby objects used as context, not evidence inside this branch.",
        exclude_if=lambda value: not value,
    )
    relations: list[str] = Field(default_factory=list)
    connected: list[str] = Field(default_factory=list)
    text: str = Field(
        description="Rendered nested area graph indexed by ranking."
    )

    def render(self) -> str:
        lines = [self.text]
        if self.connected:
            lines.append("connected: " + ", ".join(self.connected))
        return "\n".join(lines)


GraphMatches.model_rebuild()


def collapse_categories(objects: list[str]) -> list[str]:
    """Collapse same-category objects into ``category xN``, in first-seen order.

    A category with one object keeps that object's exact label, as `agent.state.category_tree`.
    """
    groups: dict[str, list[str]] = {}
    for label in objects:
        groups.setdefault(re.sub(r"_\d+$", "", label), []).append(label)
    return [
        members[0] if len(members) == 1 else f"{category} x{len(members)}"
        for category, members in groups.items()
    ]


def normalize_category(value: str) -> str:
    """Fold a category to the form scoring compares.

    Case, surrounding and internal whitespace, hyphens and underscores are removed, so
    ``night stand``, ``Night-Stand`` and ``night_stand`` compare equal. Stems, plurals and
    synonyms are left alone: those are judgments belonging to whoever is playing.
    """
    return re.sub(r"[\s_-]+", "", value.strip().lower())


# ── What a call is about ────────────────────────────────────────────────────


class RenderProgress(BaseModel):
    """How far a replay render has drawn: frames done out of frames planned."""

    drawn: int = Field(ge=0, description="Frames drawn so far.")
    total: int = Field(ge=0, description="Frames the render plans in all.")


class FileName(BaseModel):
    """The name a rendered file is saved under."""

    name: str = Field(min_length=1, description="File name with its extension.")


class EpisodeRequest(BaseModel):
    """The episode a call acts on, and nothing else.

    Every action an episode is played or read through takes one ``request`` model whose first
    field is ``episode_id``, so a call says which episode it is about. An action carrying more scalars declares its own ``*Request``
    model with the same first field; this is the shared one for an action carrying none.
    """

    model_config = STRICT

    episode_id: str = Field(min_length=1, description="The episode this call is about.")


class ToolCallRecord(BaseModel):
    """One model tool call, placed in time by the conversation that made it.

    ``started_at`` and ``ended_at`` bracket the call's run, so a `StepRecord` whose ``at``
    falls between them was written by this call.
    """

    id: str = Field(description="The provider's tool call id, as a presentation block carries it.")
    name: str = Field(description="The action the call named.")
    reason: str = Field(default="", exclude_if=lambda v: not v)
    result: str = Field(
        default="", description="The call's report, or its error message.",
        exclude_if=lambda v: not v,
    )
    failed: bool = Field(default=False, exclude_if=lambda v: not v)
    started_at: float = Field(description="When the model named the call, in epoch seconds.")
    ended_at: float = Field(description="When the call's output was recorded, in epoch seconds.")


# ── Starting an episode ─────────────────────────────────────────────────────


class NewEpisode(BaseModel):
    """Which house to explore and what the agent is asked to find."""

    model_config = STRICT

    dataset: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Dataset the house belongs to, HM3D-Live. Required.",
    )
    house: str | None = Field(
        default=None, exclude_if=lambda v: v is None, description="The materialized house id. Required."
    )
    seed: int = Field(
        default=0,
        ge=0,
        exclude_if=lambda v: not v,
        description="Seeds the spawn and floor, so the same house and seed start the body in the same place.",
    )
    instruction: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description=(
            "What the agent is asked to do, as open text that binds no goal. A benchmark"
            " episode writes its own instruction, which this must then match."
        ),
    )
    floor_index: int | None = Field(
        default=None,
        ge=0,
        exclude_if=lambda v: v is None,
        description=(
            "Floor for an HM3D-Live episode, numbered from zero. Omitted, the seed picks one"
            " of the house's floors, each about as often. The episode remains on this floor."
        ),
    )
    episode_id: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Name for the episode, refused where one already holds it. Omitted, a fresh name is"
            " minted from the dataset, house, seed and the time the run started, so two runs of"
            " one house and seed are two records."
        ),
    )
    tag: str | None = Field(
        default=None,
        max_length=64,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        exclude_if=lambda v: v is None,
        description="Batch identifier stored with the episode for grouped dashboard reads.",
    )
    batch_seed: int | None = Field(
        default=None,
        ge=0,
        exclude_if=lambda v: v is None,
        description=(
            "The batch seed this run plays under: a sweep plays each episode once per seed,"
            " and a summary reads its spread over them."
        ),
    )
    benchmark_episode: BenchmarkEpisode | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "HM3D or GOAT-Bench episode to open an HM3D-Live house from: its start pose and"
            " its subtasks, played in order. Instruction, if given,"
            " must be its tasks joined by ' → '."
        ),
    )
    camera_rig: CameraRigName | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Camera an HM3D-Live episode is played with: habitat, 0.88 m up, 79 degrees,"
            " 640x480, level; wide, 1.5 m up, 120 degrees, 1280x1280, 30 degrees down; or"
            " stretch, 1.31 m up, 42 degrees, 360x640, level, seeing 3 m. Omitted, a benchmark"
            " episode plays its benchmark's rig, wide for GOAT-Bench and stretch for HM3D, and"
            " any other episode wide, the rig MSGNav and 3D-Mem play with."
        ),
    )
    perception: PerceptionName = Field(
        default="detector",
        exclude_if=lambda v: v == "detector",
        description=(
            "Where an HM3D-Live episode's objects come from: detector, YOLO-World and SAM"
            " detections prompted with ScanNet-200's classes and merged into 3D objects; or"
            " no detector, none: every depth return is floor, wall or other object by its"
            " height."
        ),
    )


class EpisodeOpened(BaseModel):
    """A new episode, ready to play."""

    episode_id: str = Field(description="The id every later call names.")
    dataset: str
    house: str
    floor_index: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The fixed floor of an HM3D-Live episode.",
    )
    mission: Mission | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The instruction and its dashboard-visible fixed grounding.",
    )
    report: str = Field(description="The starting navigation state.")


# ── Claims a step carries ───────────────────────────────────────────────────


#: The context size in tokens at which a play compacts its conversation, unless its request
#: names a context window whose share `agent.actions.turn.SUMMARY_SHARE` is smaller.
COMPACT_TOKENS = 200_000


class BatchJobSpec(BaseModel):
    """One new episode and chat a backend batch job runs."""

    model_config = STRICT

    index: int = Field(ge=0, description="Stable row index in the batch plan.")
    type: MethodType = Field(
        description="The environment and model-input contract used for this run.",
    )

    house: NewEpisode = Field(description="New episode this run opens.")
    max_tool_calls: int | None = Field(
        default=None, ge=1, le=300, title="Max Tool Calls",
        description=(
            "The model rounds each task may spend; a round is one reply, however many calls it"
            " carries. None gives each task 100."
        ),
    )
    context_window: int | None = Field(
        default=None, ge=1_000, exclude_if=lambda v: v is None,
        description=f"Tokens in the playing model's context window; see PlayRequest. Omitted, the play compacts at {COMPACT_TOKENS}.",
    )

    @model_validator(mode="after")
    def _played_on_its_perception(self) -> BatchJobSpec:
        """Refuse a run on a perception its method cannot play: a preset fixing another."""
        perception = self.house.perception
        setting = AgentSettings.of(self.type)
        if setting.conflicts_with(perception):
            raise ValueError(f"an {self.type} run plays on {setting.perception} perception")
        return self


#: The methods a batch sweep launches.
LaunchedMethod = Literal["agent-graph", "agent-geometric", "agent-unpaced"]


#: A batch split, named by its benchmark and the benchmark's own split.
BenchmarkSplit = Literal[
    "hm3d_val_seen", "hm3d_val_seen_synonyms", "hm3d_val_unseen", "goat_val_unseen"
]

#: An episode's benchmark.
Benchmark = Literal["hm3d", "goat"]

#: Each `BenchmarkSplit`'s benchmark and the split directory its episode files sit in, which
#: `BenchmarkEpisode.split` names.
BENCHMARK_SPLITS: dict[str, tuple[Benchmark, str]] = {
    "hm3d_val_seen": ("hm3d", "val_seen"),
    "hm3d_val_seen_synonyms": ("hm3d", "val_seen_synonyms"),
    "hm3d_val_unseen": ("hm3d", "val_unseen"),
    "goat_val_unseen": ("goat", "val_unseen"),
}


#: The rounds each task of a sweep may spend unless it names its limits, as
#: `agent.benchmarks.metrics.MAX_ROUNDS`, which imports this module's dependants.
SWEEP_ROUNDS = 100


class BatchSweep(BaseModel):
    """Every eligible benchmark episode of one split, each planned just before it runs, played
    once per seed by every method.

    ``goat_val_unseen`` runs every episode of each scene. Each HM3D split runs the episodes
    MTU3D's released set lists for it, 120 over its scenes.
    """

    model_config = STRICT

    split: BenchmarkSplit = Field(
        default="goat_val_unseen",
        description=(
            "The split whose episodes the job runs: GOAT-Bench val_unseen (goat_val_unseen), or"
            " HM3D val_seen (hm3d_val_seen), val_seen_synonyms (hm3d_val_seen_synonyms) or"
            " val_unseen (hm3d_val_unseen)."
        ),
    )
    types: list[LaunchedMethod] = Field(
        min_length=1,
        description=(
            "HM3D-Live methods each planned episode runs under, in this order, before the"
            " next episode is planned."
        ),
    )
    seeds: int = Field(
        default=1,
        ge=1,
        le=10,
        description=(
            "Runs of each method on each episode, one per seed, recorded as"
            " NewEpisode.batch_seed 0, 1, ...; a summary reports the mean and standard"
            " deviation over them, and bootstrap intervals over the episodes."
        ),
    )
    max_tool_calls: int = Field(
        default=SWEEP_ROUNDS, ge=1, le=300, title="Max Tool Calls",
        exclude_if=lambda v: v == SWEEP_ROUNDS,
        description=f"Round limit each task of a planned episode runs under. Defaults to {SWEEP_ROUNDS}.",
    )
    context_window: int | None = Field(
        default=None, ge=1_000, exclude_if=lambda v: v is None,
        description=f"Tokens in the playing model's context window; see PlayRequest. Omitted, the play compacts at {COMPACT_TOKENS}.",
    )
    camera_rig: CameraRigName | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Camera every planned episode is played with; see NewEpisode.camera_rig. Omitted,"
            " each episode plays its benchmark's rig."
        ),
    )
    perception: PerceptionName = Field(
        default="detector",
        exclude_if=lambda v: v == "detector",
        description=(
            "Perception every planned episode is played with, but a method's own where its"
            " setting fixes one; see NewEpisode.perception."
        ),
    )
    resume: bool = Field(
        default=False,
        exclude_if=lambda v: not v,
        description=(
            "Keep the done and failed runs of the tag's stopped job and play every other run"
            " of the sweep: the stopped ones and the ones never planned."
        ),
    )

class BatchLaunch(BaseModel):
    """A sweep handed to one batch job on its worker processes."""

    model_config = STRICT

    tag: str = Field(
        min_length=1,
        max_length=64,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$",
        description="Batch identifier shared by every new episode.",
    )
    sweep: BatchSweep = Field(description="Split episodes the job plans one at a time.")
    workers: int = Field(
        default=1,
        ge=1,
        le=5,
        exclude_if=lambda v: v == 1,
        description=(
            "Worker processes playing the job's runs at once, each with its own simulator."
            " A worker free of a run claims the sweep's next unclaimed one."
        ),
    )


class BatchJobRun(BaseModel):
    """Durable progress for one planned row."""

    model_config = STRICT

    index: int
    state: Literal["running", "done", "failed", "stopped"] = Field(
        default="running",
        description=(
            "A stopped run ended with its job or its backend process before the run did; a"
            " failed run ended on its own."
        ),
    )
    episode_id: str | None = Field(default=None, exclude_if=lambda v: v is None)
    error: str | None = Field(default=None, exclude_if=lambda v: v is None)
    spec: BatchJobSpec | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The run this progress entry describes.",
    )


class BatchJob(BaseModel):
    """Progress a page can reconnect to after its socket closes.

    A sweep job appends each run as it plans it, so ``runs`` grows while the job runs.
    """

    model_config = STRICT

    job_id: str
    tag: str
    state: Literal["running", "done", "stopped"] = "running"
    workers: int = Field(
        default=1, exclude_if=lambda v: v == 1, description="Worker processes the job runs on."
    )
    ended_workers: int = Field(
        default=0,
        exclude_if=lambda v: v == 0,
        description="Workers that found no run left; the job is done when all have.",
    )
    runs: list[BatchJobRun]
    error: str | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Why the job ended before its last run, when planning failed.",
    )


class Pose(BaseModel):
    """Where an agent stands in a live house, and which way it faces.

    One spelling for what `look` and `walk` carry.
    ``rotation`` is habitat's own quaternion coefficient order and ``heading`` the same facing
    as an angle in the world's XZ plane, so a caller reading a map uses the angle and one
    driving the simulator uses the quaternion.
    """

    model_config = STRICT

    position: list[float] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="World metres, ``[x, y, z]``.",
    )
    rotation: list[float] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="Habitat quaternion coefficients, ``[x, y, z, w]``. Absent keeps the facing.",
    )
    # Retain zero because it is valid for headings and floor indices.
    heading: float = Field(
        default=0.0, description="The facing as an angle in the world's XZ plane, in radians."
    )
    floor_index: int = Field(
        default=0, description="Which of the house's grids this pose sits on."
    )


class Report(BaseModel):
    """A complete prose response from a read-only action."""

    report: str

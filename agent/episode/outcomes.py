"""Model what a verb and a move did.

Every function in `agent.episode` returns one of these. `agent.episode.render` turns them
into the text a step reads, so a caller reading a fact reads a field.

A refusal travels as an `a11.Status`: a canonical code a caller can branch on, and the message
the call site wrote. `status` defaults to OK, so an outcome that refused nothing carries
nothing about refusals -- every field here defaults out of a serialised value.

`agent.types` holds the models an action's ports carry; these are the domain's own.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import types

#: The walk stops that reach the destination, as `WalkOutcome.reached` reads them.
ARRIVED = frozenset({"arrived", "target_reached"})


class Glimpse(BaseModel):
    """One real sensor glance, on a live episode."""

    instances: int = Field(description="Instances the glance rendered above the pixel floor.")
    from_neighbours: int = Field(
        default=0,
        description="Instances standing in another area, seen across an opening.",
        exclude_if=lambda v: not v,
    )
    openings: int = Field(
        default=0,
        description="Ways out of this area the survey has found, walked or not.",
        exclude_if=lambda v: not v,
    )


class WalkOutcome(BaseModel):
    """One `walk`: where it started, the rooms it entered, and the ground it covered."""

    from_room: str = Field(description="Display id of the room the walk left.")
    observation: LookOutcome | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="The final observation, including instances captured along the route.",
    )
    to_room: str = Field(description="Display id of the room it ended in.")
    path: list[str] = Field(
        default_factory=list,
        description=(
            "Display ids of the rooms entered, in order, a room entered twice appearing twice."
            " Empty where the walk crossed no boundary."
        ),
    )
    entered: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="Display ids of the rooms this walk was the first to enter.",
    )
    toward: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description="The destination the caller named.",
    )
    reached: bool = Field(
        default=True,
        exclude_if=lambda v: v,
        description="False where a live walk stopped before reaching its destination.",
    )
    stopped_by: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description=(
            "`arrived` where the destination was reached, `closest_approach` at the surveyed"
            " cell nearest an object no reached floor within the success radius approaches,"
            " `segment_limit` after one playable segment, `control` where a caller stopped it,"
            " `deadline` where time ran out, `floor_boundary` before another floor,"
            " `survey_boundary` at the edge of observed floor, `blocked` where no route"
            " continued."
        ),
    )
    observation_required: bool = Field(
        default=False, exclude_if=lambda v: not v,
        description="Call look left, right, up, or down before further translation.",
    )
    new_surveyed_cells: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Previously unsurveyed floor cells added by this live walk.",
    )
    contact_cells: int = Field(
        default=0, ge=0, exclude_if=lambda v: not v,
        description="Cells the collision that ended this walk added to the contact evidence.",
    )
    reroutes: int = Field(
        default=0, ge=0, exclude_if=lambda v: not v,
        description="Fresh routes the walk took after collisions on the way.",
    )
    metres_since_look: float | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Route distance walked since the last sensor capture.",
    )
    remaining_metres: float = Field(
        default=0.0,
        exclude_if=lambda v: not v,
        description="Metres of the solved route left where the destination was not reached.",
    )
    target_distance_m: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Horizontal metres from where the body stopped to the observed box of the object"
            " a live walk named. Absent for any other destination."
        ),
    )
    target_in_sight: bool | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Whether a line from the stop to that object's box crosses no sensed wall. Absent"
            " with `target_distance_m`."
        ),
    )
    target_rendered: bool | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Whether the walk's terminal capture rendered that object. Absent without a"
            " terminal capture or with `target_distance_m`."
        ),
    )
    target_shown: bool | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "Whether `reveal` showed that object, as `queries.target_shown` reads it."
        ),
    )
    metres: float = Field(
        default=0.0,
        exclude_if=lambda v: not v,
        description="Ground the body covered. Zero on a house with no simulator behind it.",
    )
    heading: float | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description=(
            "The direction the body faces where the walk ended, radians in the world's XZ"
            " plane. Absent on a house with no simulator behind it."
        ),
    )


class RevealedNode(BaseModel):
    """One node a look turned up."""

    label: str = Field(description="As a step reads it: ``mug@92/1.5`` in a live house.")
    id: str = Field(
        default="", exclude_if=lambda v: not v,
        description="The live node id, which a sweep merges its captures by.",
    )


class Rotated(BaseModel):
    """One rotation: the body faced another way, spending no step."""

    room: str = Field(default="", description="Display id of the room it rotated in.")
    degrees: float = Field(default=0.0, description="How far it rotated.")
    heading: float = Field(
        default=0.0, description="The direction it now faces, radians in the world's XZ plane."
    )
    status: a11.Status = Field(
        default_factory=a11.Status.ok,
        description="A canonical code and the reason, or OK where nothing was refused.",
        exclude_if=lambda value: value.is_ok(),
    )


class LookOutcome(BaseModel):
    """One `look`."""

    room: str = Field(description="Display id.")
    revealed: list[RevealedNode] = Field(default_factory=list, exclude_if=lambda v: not v)
    elsewhere: list[RevealedNode] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "Things this capture turned up in another room, which a live glance renders through"
            " an opening. Each is named where it stands and is walked to by that name."
        ),
    )
    visible: list[RevealedNode] = Field(
        default_factory=list, exclude_if=lambda v: not v,
        description="Instances visible in the current area, including previously known ones.",
    )
    new_instances: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Instance IDs first observed anywhere in the episode by this capture.",
    )
    new_surveyed_cells: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Previously unsurveyed floor cells added by this capture.",
    )
    pose_repeated: bool = Field(
        default=False,
        description=(
            "A live camera already captured this pose, so this look rendered nothing and a step"
            " or a move comes before the next one."
        ),
        exclude_if=lambda v: not v,
    )
    glimpse: Glimpse | None = Field(
        default=None,
        description="What a live episode's real sensor glance saw.",
        exclude_if=lambda v: v is None,
    )


class FinishOutcome(BaseModel):
    """One `finish`."""

    episode_id: str
    covered: bool = Field(
        default=False,
        description="Every visited room identified and fully walked.",
        exclude_if=lambda v: not v,
    )
    answer: list[types.NodeRef] = Field(
        default_factory=list,
        description="The nodes the caller named as satisfying the instruction.",
        exclude_if=lambda v: not v,
    )
    next_step: str = Field(
        default="",
        description="Where the caller, giving up, said it would go next.",
        exclude_if=lambda v: not v,
    )
    next_task: str = Field(
        default="",
        description=(
            "In an episode with several tasks, the instruction now active; empty once the"
            " episode is over."
        ),
        exclude_if=lambda v: not v,
    )

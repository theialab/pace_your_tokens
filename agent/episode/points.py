"""Place things in the episode frame and resolve the shared target set.

A point reads ``@(x,y)`` in metres to 0.1, measured from the start pose: +y along the start
facing, +x to its right. A thing's point is its own cell nearest the mean of its cells
(`frontier.middle_cell`), so it lies on the thing: a frontier's cells, a link's seam, an
object's evidence cells, an area's floor. A target is a point, an object token
``category@(x,y)``, an area ``A<n>``, a frontier ``F<n>`` or a link ``A1:A2``.
"""

from __future__ import annotations

import math
import re

import a11

from agent import sim, types
from agent.mapping import nav, frontier
from agent.sim.session import cell_of
from agent.state import (
    EpisodeFrame, EpisodeState, LiveArea, LiveInstance, Frontier, PointNote, category_slug,
    split_frontier_ref,
)

#: Metres within which an object token's point reaches its object's evidence cells.
TOKEN_REACH_M = 0.5

_NUMBER = r"-?\d+(?:\.\d+)?"
#: ``@(x,y)``; the parentheses are optional on input.
_AT = rf"@\s*\(?\s*({_NUMBER})\s*,\s*({_NUMBER})\s*\)?"
_POINT = re.compile(rf"^{_AT}$")
_TOKEN = re.compile(rf"^(?:A\d+:\s*)?(?P<category>[^@]+?)\s*(?P<point>{_AT})$")
_FRONTIER = re.compile(rf"^F(\d+)(?:\s*{_AT})?$")
_POSE = re.compile(rf"^({_AT})\s+facing=\s*({_NUMBER})$")
_LINK = re.compile(rf"^(A\d+):(A\d+)(?:\s*{_AT})?$")
_AREA_FRONTIER = re.compile(rf"^(A\d+:F\d+)(?:\s*{_AT})?$")
_AREA = re.compile(rf"^(A\d+)\s*{_AT}$")
#: The word the prompt's examples put where a token's category goes, ``object@(x,y)``.
PLACEHOLDER = "object"


def frame(state: EpisodeState) -> EpisodeFrame:
    """The episode's start pose, ``LiveState.origin``.

    A state with no recorded origin derives it: the first trail point, facing the first
    capture's heading, or the current rotation where there is none.
    """
    if state.live.origin is not None:
        return state.live.origin
    trail = state.live.pose_history
    position = list((trail[0] if trail else state.live.position) or [0.0, 0.0, 0.0])
    looks = state.live.look_poses
    heading = (
        looks[0][3] if looks and len(looks[0]) >= 4
        else sim.heading_of(state.live.rotation)
    )
    return EpisodeFrame(position=position[:3], heading=math.pi if heading is None else heading)


def to_frame(origin: EpisodeFrame, world: list[float]) -> tuple[float, float]:
    """A world ``[x, y, z]`` as episode-frame ``(x, y)`` metres."""
    forward_x, forward_z = math.sin(origin.heading), math.cos(origin.heading)
    dx, dz = world[0] - origin.position[0], world[2] - origin.position[2]
    return -dx * forward_z + dz * forward_x, dx * forward_x + dz * forward_z


def to_world(origin: EpisodeFrame, x: float, y: float) -> list[float]:
    """Episode-frame ``(x, y)`` metres as a world ``[x, y, z]`` at the start's height."""
    forward_x, forward_z = math.sin(origin.heading), math.cos(origin.heading)
    return [
        origin.position[0] - x * forward_z + y * forward_x,
        origin.position[1],
        origin.position[2] + x * forward_x + y * forward_z,
    ]


def facing(state: EpisodeState, heading: float) -> int:
    """A world heading as whole degrees in the episode frame, in ``(-180, 180]``.

    0 faces +y and 90 faces +x, clockwise seen from above, so ``facing`` reads as a compass
    against the frame's wall axis.
    """
    degrees = math.degrees(frame(state).heading - heading)
    turned = round(degrees % 360.0)
    return turned - 360 if turned > 180 else turned


def body_facing(state: EpisodeState) -> int:
    """Where the body faces, in the episode frame; 0 where it carries no rotation."""
    heading = sim.heading_of(state.live.rotation)
    return facing(state, frame(state).heading if heading is None else heading)


def parse_pose(text: str) -> tuple[float, float, float] | None:
    """The ``(x, y, facing)`` a camera pose ``@(x,y) facing=θ`` names, or None for other text."""
    match = _POSE.match(text.strip())
    if match is None:
        return None
    x, y = parse_point(match.group(1))
    return x, y, float(match.group(4))


def format_point(x: float, y: float) -> str:
    """``@(x,y)`` to 0.1 m, with no negative zero."""
    return "@({:.1f},{:.1f})".format(*(round(value, 1) + 0.0 for value in (x, y)))


def parse_point(text: str) -> tuple[float, float] | None:
    """The ``(x, y)`` an ``@(x,y)`` names, or None for other text."""
    match = _POINT.match(text.strip())
    return None if match is None else (float(match.group(1)), float(match.group(2)))


def point_text(state: EpisodeState, world: list[float]) -> str:
    """A world position as its ``@(x,y)``."""
    return format_point(*to_frame(frame(state), world))


def snap(grid: dict, world: list[float]) -> int:
    """The 4 cm cell holding a world position, or -1 outside the grid."""
    return cell_of(grid, world[0], world[2])


def middle(grid: dict, cells: list[int]) -> list[float]:
    """The world centre of ``cells``' own cell nearest their mean."""
    return frontier.world_of(grid, frontier.middle_cell(sorted(cells), int(grid["gw"])))


def category_key(text: str) -> str:
    """A category as matched: case-folded, with underscores and runs of spaces as one space."""
    return " ".join(text.replace("_", " ").casefold().split())


def objects(state: EpisodeState) -> dict[str, LiveInstance]:
    """Observed objects with evidence on the body's floor; floors, walls and ceilings excluded."""
    floor = state.live.floor_index or 0
    return {
        node_id: instance for node_id, instance in state.live.instances.items()
        if instance.surface_kind is None and instance.evidence_cells.get(floor)
    }


def object_point(state: EpisodeState, grid: dict, instance: LiveInstance) -> list[float]:
    """An object's point: its evidence cell on the body's floor nearest their mean."""
    return middle(grid, instance.evidence_cells[state.live.floor_index or 0])


def names(instance: LiveInstance) -> list[str]:
    """Every class ``instance``'s detections gave it, most frequent first, then its category
    where they leave it out, as matched."""
    found: list[str] = []
    for label in [*instance.labels, instance.category]:
        if category_key(label) not in found:
            found.append(category_key(label))
    return found


def added_names(state: EpisodeState) -> list[str]:
    """The classes added to the detector, latest first: words the model named with `detect`
    (`LiveState.detected`), then the goal class of each object task opened so far, as a
    `detect` of it would add it, then goal words outside its classes (`LiveState.vocabulary`).
    Within a task the model's `detect` calls follow the goal it opened on."""
    goals = [
        subtask.mission.goal.category for subtask in state.subtasks
        if subtask.task == "object" and subtask.start is not None and subtask.mission.goal
    ] if state.subtasks else [state.mission.goal.category] if (
        state.mission is not None and state.mission.goal is not None
    ) else []
    found: list[str] = []
    for word in [*state.live.detected[::-1], *goals[::-1], *state.live.vocabulary[::-1]]:
        if category_key(word) not in found:
            found.append(category_key(word))
    return found


def shown_names(state: EpisodeState, instance: LiveInstance) -> list[str]:
    """The names a token reads, and a bare category resolves by: the most frequent of `names`,
    then the latest of `added_names` the detector also gave it, where there is one."""
    found = names(instance)
    return found[:1] + [name for name in added_names(state) if name in found[1:]][:1]


def shown_text(state: EpisodeState, instance: LiveInstance) -> str:
    """`shown_names` as a token reads them, ``chair`` or ``chair/armchair``."""
    return "/".join(category_slug(name) for name in shown_names(state, instance))


def holder(state: EpisodeState, instance: LiveInstance) -> str:
    """The raw id of the area an object reads under: the one holding it where the episode's
    setting shows areas (`types.RoundView.areas`); "" otherwise."""
    settings = state.settings
    shown = settings is not None and settings.view.areas
    return instance.room if shown and instance.room in areas(state) else ""


def area_name(state: EpisodeState, raw: str, point: str = "") -> str:
    """An area's id, followed by ``point`` where one is given, with the model's label,
    ``A2 "kitchen?"``, or without it where there is none."""
    label = state.graph.area_names.get(raw)
    return with_note(nav.room_display_id(state, raw) + point,
                     f"{label.display_name.rstrip('?')}?" if label else "")


def area_id(text: str) -> str:
    """``text`` with the point an area's listing follows its id with dropped, ``A2`` for
    ``A2@(1.2,0.4)``; other text unchanged."""
    match = _AREA.match(text.strip())
    return match.group(1) if match else text


def under_area(state: EpisodeState, raw: str, text: str) -> str:
    """``text`` read under area ``raw``, ``A2:chair@(x,y)`` or ``A2:F1@(x,y)``; bare for ""."""
    return f"{nav.room_display_id(state, raw)}:{text}" if raw else text


def token(state: EpisodeState, grid: dict, instance: LiveInstance, within: str = "") -> str:
    """An object as the model reads it, ``class@(x,y)``, or ``class/word@(x,y)`` with a `detect`
    word (`shown_names`), under its `holder` unless that is ``within``, the area a list it
    sits in names: ``A2:chair@(x,y)``. A target naming one of `shown_names` resolves to it, and
    a token with a point also by the category it was first seen as, which its token showed
    before its most frequent class changed."""
    named = shown_text(state, instance)
    raw = holder(state, instance)
    named = under_area(state, raw if raw != within else "", named)
    return named + point_text(state, object_point(state, grid, instance))


def with_note(text: str, note: str) -> str:
    """``text`` followed by the note left on it, ``chair@(3.6,-3.0) "not white"``, or
    ``text`` alone where there is none. The space keeps the token whole for copying."""
    return f'{text} "{note}"' if note else text


def noted_token(state: EpisodeState, grid: dict, instance: LiveInstance,
                within: str = "") -> str:
    """`token` with the object's note."""
    note = state.graph.object_notes.get(instance.node_id)
    return with_note(token(state, grid, instance, within), note.note if note else "")


def marks(state: EpisodeState) -> list[PointNote]:
    """The point notes on the body's floor, in the order they were left."""
    floor = state.live.floor_index or 0
    return [mark for mark in state.graph.point_notes if mark.floor_index == floor]


def mark_text(state: EpisodeState, mark: PointNote) -> str:
    """A point note as the model reads it: ``@(1.2,3.4) "come back"``."""
    return with_note(point_text(state, mark.position), mark.note)


def frontier_note(state: EpisodeState, way_out: Frontier) -> str:
    """The note left on a frontier, or ""."""
    note = state.graph.frontier_notes.get(way_out.id)
    return note.note if note else ""


def frontiers(state: EpisodeState) -> list[Frontier]:
    """Unwalked frontiers on the body's floor, by number."""
    floor = state.live.floor_index or 0
    return sorted(
        (
            way_out for held in state.live.openings.values() for way_out in held
            if way_out.floor_index == floor and not way_out.walked
        ),
        key=lambda way_out: (nav.frontier_number(way_out.id), way_out.id),
    )


def frontier_ref(state: EpisodeState, way_out: Frontier) -> str:
    """``F<n>``: frontier numbers run across the episode's areas and floors."""
    return f"F{nav.frontier_number(way_out.id)}"


def frontier_point(grid: dict, way_out: Frontier) -> list[float]:
    """A frontier's point on its own cells."""
    return middle(grid, way_out.cells) if way_out.cells else list(way_out.position)


def areas(state: EpisodeState) -> dict[str, LiveArea]:
    """The body's floor's segmented areas, by raw id."""
    return {area.id: area for area in state.live.areas.get(state.live.floor_index or 0) or []}


def area_point(grid: dict, area: LiveArea) -> list[float]:
    """An area's point on its own floor."""
    return middle(grid, area.cells) if area.cells else list(area.position)


def link_pair(state: EpisodeState, one: str, other: str) -> tuple[str, str]:
    """Two raw area ids, the earlier-discovered first."""
    order = state.graph.visit_order
    first, second = sorted((one, other), key=lambda raw: (
        order.index(raw) if raw in order else len(order), raw,
    ))
    return first, second


def link_ref(state: EpisodeState, one: str, other: str) -> str:
    """``A1:A2`` for two raw area ids, the earlier-discovered first."""
    first, second = link_pair(state, one, other)
    return f"{nav.room_display_id(state, first)}:{nav.room_display_id(state, second)}"


def link_point(state: EpisodeState, grid: dict, one: str, other: str) -> list[float] | None:
    """A link's point on its seam: the first area's cells sharing an edge with the other's.

    None where the two areas share no cell edge.
    """
    held = areas(state)
    if one not in held or other not in held:
        return None
    first, second = link_pair(state, one, other)
    seam, _across = frontier.seam_cells(int(grid["gw"]), held[first].cells, held[second].cells)
    return middle(grid, seam) if seam else None


def links(state: EpisodeState) -> set[tuple[str, str]]:
    """Raw area pairs a walk crossed or a shared surveyed boundary joins."""
    return {tuple(sorted(pair)) for pair in state.graph.traversed_edges} | nav.visible_area_edges(state)


def cell_distance(grid: dict, cells: list[int], world: list[float]) -> float:
    """Metres from a world position to the nearest centre of ``cells``."""
    return min(
        math.hypot(point[0] - world[0], point[2] - world[2])
        for point in (frontier.world_of(grid, cell) for cell in cells)
    )


def body_point(state: EpisodeState) -> list[float]:
    """Where the body stands, in world metres."""
    return list(state.live.position or frame(state).position)


def floor_grid(state: EpisodeState) -> dict:
    """The body's floor grid, refusing a house with none."""
    grid = nav.floor_grid(state)
    if grid is None:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=f"{state.dataset}/{state.house} has no floor grid to place points on",
        ).to_exception()
    return grid


def resolve(state: EpisodeState, text: str, bare: str = "object") -> types.Target:
    """The target ``text`` names on the body's floor.

    ``category@(x,y)`` is the object of that category whose evidence cells lie nearest the point,
    within `TOKEN_REACH_M`, so a point quoted before the survey moved it still resolves. A bare
    category is, with ``bare="object"``, the object of it nearest the body, and with
    ``bare="category"`` the category itself. ``F1`` names a frontier, with or without the point
    that follows it in a listing (``F1@(x,y)``, resolved by its number), ``A0:F1`` one under the
    area holding it, as a link line reads it, with or without its point, ``A2`` an area, with
    or without its point, ``A1:A2`` a link, with or without its point, and ``A2:chair@(x,y)`` the
    object whatever area prefixes it. ``object@(x,y)``, the prompt's own placeholder, names the
    nearest object of any category where no observed object is named `PLACEHOLDER`. A
    name that matches nothing raises ``NOT_FOUND``, and a point outside the floor's grid
    ``INVALID_ARGUMENT``.
    """
    clean = area_id(text.strip())
    grid = floor_grid(state)
    found = parse_point(clean)
    if found is not None:
        cell = snap(grid, to_world(frame(state), *found))
        if cell < 0:
            _refuse(f"{clean} lies outside the map", a11.StatusCode.INVALID_ARGUMENT)
        world = frontier.world_of(grid, cell)
        return types.Target(kind="point", ref=point_text(state, world), point=world)
    if match := _FRONTIER.match(clean):
        number = int(match.group(1))
        for way_out in frontiers(state):
            if nav.frontier_number(way_out.id) == number:
                return _frontier(state, grid, way_out)
        _refuse(f"{clean} names no open frontier")
    framed = _AREA_FRONTIER.match(clean)
    if (pair := split_frontier_ref(framed.group(1) if framed else clean)) is not None:
        raw = nav.resolve_room_display_id(state, pair[0])
        for way_out in frontiers(state):
            if (way_out.id.rsplit("/", 1)[0] == raw
                    and nav.frontier_number(way_out.id) == pair[1]):
                return _frontier(state, grid, way_out)
        _refuse(f"{clean} names no open frontier")
    if match := _LINK.match(clean):
        one, other = (nav.resolve_room_display_id(state, part) for part in match.group(1, 2))
        if one is None or other is None or tuple(sorted((one, other))) not in links(state):
            _refuse(f"{clean} names no link between observed areas")
        point = link_point(state, grid, one, other)
        first, second = link_pair(state, one, other)
        return types.Target(kind="link", ref=link_ref(state, one, other),
                            point=point or [], area=first, other=second)
    raw = nav.resolve_room_display_id(state, clean)
    if raw is not None and raw in areas(state):
        return types.Target(kind="area", ref=nav.room_display_id(state, raw),
                            point=area_point(grid, areas(state)[raw]), area=raw)
    if raw is not None or re.fullmatch(r"A\d+", clean):
        _refuse(f"{clean} names no area on this floor")
    match = _TOKEN.match(clean)
    asked = [
        category_key(part) for part in (match.group("category") if match else clean).split("/")
        if part.strip()
    ] or [category_key(clean)]
    category = asked[0]
    same = {
        node_id: instance for node_id, instance in objects(state).items()
        if set(shown_names(state, instance)) & set(asked)
        or match is not None and category_key(instance.category) in asked
    }
    if match is not None and not same and asked == [PLACEHOLDER]:
        same = objects(state)
    if match is None and bare == "category":
        if not same:
            _refuse(f"{clean}: no observed object of this category")
        return types.Target(kind="category", ref=category_slug(category), category=category)
    if match is None:
        near = body_point(state)
    else:
        near = to_world(frame(state), *parse_point(match.group("point")))
    reach = {
        node_id: cell_distance(grid, instance.evidence_cells[state.live.floor_index or 0], near)
        for node_id, instance in same.items()
    }
    if match is not None:
        reach = {node_id: metres for node_id, metres in reach.items() if metres <= TOKEN_REACH_M}
    if not reach:
        _refuse(f"{clean}: no observed object of this category"
                + (f" within {TOKEN_REACH_M} m" if match is not None and same else ""))
    node_id = min(reach, key=lambda key: (reach[key], key))
    return _object_target(state, grid, node_id, same[node_id])


def _object_target(
    state: EpisodeState, grid: dict, node_id: str, instance: LiveInstance,
) -> types.Target:
    """``instance`` as the object target its token names."""
    return types.Target(
        kind="object", ref=token(state, grid, instance), point=object_point(state, grid, instance),
        node_id=node_id, area=instance.room, category=instance.category,
    )


#: How a refusal names each target kind.
_KIND_WORDS = {
    "point": "a point @(x,y)", "object": "an object", "area": "an area A<n>",
    "frontier": "a frontier F<n>", "link": "a link A1:A2",
}


def resolve_offered(state: EpisodeState, text: str) -> types.Target:
    """`resolve` ``text``, refusing with ``INVALID_ARGUMENT`` a target whose kind the episode's
    `EpisodeState.settings` does not accept for `move` and `reveal`."""
    target = resolve(state, text)
    settings = state.setting
    if not settings.accepts(target.kind):
        kind = "object" if target.kind == "category" else target.kind
        _refuse(
            f"{text.strip()} names {_KIND_WORDS[kind]}; {settings.name} takes "
            + ", ".join(_KIND_WORDS[one] for one in settings.targets),
            a11.StatusCode.INVALID_ARGUMENT,
        )
    return target


def route_ref(state: EpisodeState, target: types.Target) -> str:
    """The reference `queries.VisiblePaths` routes ``target`` by.

    An area and a link route by their display ids, a frontier as ``A0:F1`` under the area
    holding it, an object by its ``<area>/<label>`` reference and a point, or an object outside
    every rendered area, as ``point@<x>,<z>`` world metres.
    """
    if target.kind == "frontier":
        number = nav.frontier_number(target.opening)
        return f"{nav.room_display_id(state, target.area)}:F{number}"
    if target.kind in {"area", "link"}:
        return target.ref
    if target.kind == "object" and (ref := nav.object_references(state).get(target.node_id)):
        return ref
    if not target.point:
        _refuse(f"{target.ref} names no place on this floor", a11.StatusCode.INVALID_ARGUMENT)
    return f"point@{target.point[0]:.2f},{target.point[2]:.2f}"


def _frontier(state: EpisodeState, grid: dict, way_out: Frontier) -> types.Target:
    return types.Target(
        kind="frontier", ref=frontier_ref(state, way_out), point=frontier_point(grid, way_out),
        area=way_out.id.rsplit("/", 1)[0], opening=way_out.id,
    )


def _refuse(message: str, code: a11.StatusCode = a11.StatusCode.NOT_FOUND) -> None:
    raise a11.Status(code=code, message=message).to_exception()

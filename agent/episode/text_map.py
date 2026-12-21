"""Project observed structure into the text a playing model reads.

`round_text` writes the text of every round turn beside the semantic map: the body's pose,
one line per link, and one line per area with its frontiers indented under it. Every point
reads ``@(x,y)`` in the episode frame (`agent.episode.points`); `agent.episode.results` writes
the tool results in the same grammar. `with_objects` closes a task note or a summary with every
observed object and point note. A note `move` or `finish` left on an object, a point or a
frontier follows its token in quotes.
"""

from __future__ import annotations

import re
from typing import NamedTuple

from agent import types
from agent.mapping import nav
from agent.episode import points
from agent import state as models


def estimate(text: str) -> int:
    """Return a conservative UTF-8 byte estimate, separate from provider token usage."""
    return len(text.encode("utf-8"))


def category_of(label: str) -> str:
    """``label`` without its instance index: ``tv_1`` reads ``tv``."""
    return re.sub(r"_\d+$", "", label)


def _order(display: str) -> tuple[int, str]:
    """Sort key placing ``A2`` before ``A10``."""
    digits = re.sub(r"\D", "", display)
    return (int(digits) if digits else -1, display)


def _by_id(state: models.EpisodeState, raws) -> list[str]:
    """Raw area ids in display order, ``A2`` before ``A10``."""
    return sorted(raws, key=lambda raw: _order(nav.room_display_id(state, raw)))


def task_line(state: models.EpisodeState) -> str:
    """The instruction in play, numbered among a chained episode's tasks on its start floor.

    The number of tasks is left out, as GOAT-Bench gives a player one goal at a time.
    """
    instruction = state.mission.instruction if state.mission else "Explore the observed house."
    if not state.subtasks:
        return instruction
    played = [index for index, subtask in enumerate(state.subtasks)
              if not subtask.unplayed]
    position = played.index(state.active_subtask) + 1 if state.active_subtask in played else 1
    return f"{instruction} (task {position})"


def object_lines(state: models.EpisodeState) -> list[str]:
    """Every object observed on the body's floor, one line per category in category order;
    none for a house with no floor grid.

    Objects with no note read as their count, ``chair x3``, where the line's area and
    category hold several, and as the token, ``chair@(3.6,-3.0)``, where it holds one; each
    object with a note follows as its token and note: ``chair x3 chair@(1.2,0.4) "ruled out"``.
    Where an area holds objects (`points.holder`), each such area opens a line as the area
    line names it, ``A1 "kitchen?"``, and its categories follow indented; objects no
    area holds close the list under ``no area``.
    """
    grid = nav.floor_grid(state)
    if grid is None:
        return []
    grouped: dict[str, dict[str, list[models.LiveInstance]]] = {}
    for instance in points.objects(state).values():
        raw = points.holder(state, instance)
        grouped.setdefault(raw, {}).setdefault(points.shown_text(state, instance), []).append(instance)
    headed = any(grouped)
    lines: list[str] = []
    for raw in [*_by_id(state, [raw for raw in grouped if raw]), *([""] if "" in grouped else [])]:
        if headed:
            lines.append(points.area_name(state, raw) if raw else "no area")
        for category, instances in sorted(grouped[raw].items()):
            noted = [i for i in instances if i.node_id in state.graph.object_notes]
            plain = sorted({points.token(state, grid, i, raw) for i in instances
                            if i.node_id not in state.graph.object_notes})
            parts = [f"{category} x{len(plain)}"] if len(plain) > 1 else plain
            parts += sorted({points.noted_token(state, grid, i, within=raw) for i in noted})
            lines.append(("  " if headed else "") + " ".join(parts))
    return lines


def with_objects(text: str, state: models.EpisodeState) -> str:
    """``text``, a model's task note or summary, followed by `object_lines` under
    ``objects seen:`` and the point notes under ``notes:``, so no observed object or note
    depends on the model's memory. A setting taking no object target lists no objects."""
    parts = [text.strip()]
    if state.setting.accepts("object"):
        lines = object_lines(state)
        parts.append("objects seen:\n" + "\n".join(lines) if lines else "objects seen: none")
    marks = [points.mark_text(state, mark) for mark in points.marks(state)]
    if marks:
        parts.append("notes:\n" + "\n".join(marks))
    return "\n\n".join(part for part in parts if part)


# ── Round turn ──────────────────────────────────────────────────────────────

#: The ask a round turn carries unless the controller asks for something else.
MOVE = "finish or move"

#: The request a task's detect turn closes with.
DETECT = (
    "call `detect` with the object names the detector should look for while this task is in"
    " play, besides its goal category"
)

def pose_line(state: models.EpisodeState) -> str:
    """The body's point and compass reading in the episode frame: ``@(2.1,-0.4) facing=108``."""
    return f"{points.point_text(state, points.body_point(state))} facing={points.body_facing(state)}"


def area_parts(state: models.EpisodeState) -> list[str]:
    """Every area of the body's floor as `points.area_name` names it, ``A2 "kitchen?"``: its
    id, with the model's label where it carries one."""
    return [points.area_name(state, raw) for raw in _by_id(state, points.areas(state))]


def frontier_entries(state: models.EpisodeState, view: types.RoundView) -> list[tuple[str, str]]:
    """Every frontier of the body's floor with ``view.frontiers``, as the raw id of the area
    holding it ("" where none does) and its line: its id and point, ``F1@(3.0,-2.2)``. A noted
    frontier reads its note after its point, ``F1@(6.1,2.2) "a bathroom"``."""
    if not view.frontiers:
        return []
    grid = nav.floor_grid(state)
    held = points.areas(state)
    entries: list[tuple[str, str]] = []
    for frontier in points.frontiers(state):
        line = points.frontier_ref(state, frontier)
        if grid:
            line += points.point_text(state, points.frontier_point(grid, frontier))
        owner = frontier.id.rsplit("/", 1)[0]
        entries.append((owner if owner in held else "",
                        points.with_note(line, points.frontier_note(state, frontier))))
    return entries


def area_lines(state: models.EpisodeState, entries: list[tuple[str, str]]) -> list[str]:
    """One line per area of the body's floor, ``A0 "living room?"``, each followed by the
    lines of its frontiers indented two spaces; the frontiers no area holds close the list,
    indented under a ``no area`` line."""
    lines: list[str] = []
    for raw in _by_id(state, points.areas(state)):
        lines.append(points.area_name(state, raw))
        lines.extend("  " + line for owner, line in entries if owner == raw)
    loose = ["  " + line for owner, line in entries if not owner]
    return lines + (["no area", *loose] if loose else [])


def link_lines(state: models.EpisodeState) -> list[str]:
    """One line per link between two areas of the body's floor, its id and its seam's
    point, ``A6:A14@(7.4,-2.0)``."""
    grid = nav.floor_grid(state)
    held = points.areas(state)
    lines: list[tuple[tuple, str]] = []
    for one, other in points.links(state):
        if one not in held or other not in held:
            continue
        ref = points.link_ref(state, one, other)
        point = points.link_point(state, grid, one, other) if grid else None
        key = tuple(_order(part) for part in ref.split(":"))
        lines.append((key, ref + (points.point_text(state, point) if point else "")))
    return [line for _key, line in sorted(lines)]


def _task_blocks(state: models.EpisodeState, briefing: str, task_note: str) -> list[str]:
    """The task line, then the briefing and the task note where given."""
    blocks = ["task: " + task_line(state)]
    if briefing:
        blocks.append("briefing: " + briefing)
    if task_note:
        blocks.append("notes from the previous task:\n" + task_note)
    return blocks


def detect_text(state: models.EpisodeState, briefing: str = "") -> str:
    """The text of the turn opening the first task on detector perception: the task, the
    briefing, the words the detector already searches for beyond its classes, and the
    `DETECT` request. It reads no pose, point or frontier, so the opening look may still turn
    the episode frame to the walls after it."""
    return "\n\n".join([*_task_blocks(state, briefing, ""), *_added_words(state),
                        "request: " + DETECT])


def _detects(state: models.EpisodeState) -> bool:
    """Whether the episode offers `detect`."""
    return "detect" in state.setting.tools


def _added_words(state: models.EpisodeState) -> list[str]:
    """The line naming the words the detector searches for beyond its classes; none for none."""
    words = state.live.vocabulary
    return ["detector words added: " + ", ".join(words)] if words else []


class Shown(NamedTuple):
    """The areas the area line named, the frontier lines and the digest of the map a round
    turn stood on; ``map`` is empty where the conversation holds no map to stand on."""

    areas: list[str] = []
    frontiers: list[str] = []
    map: str = ""


def round_text(
    state: models.EpisodeState,
    view: types.RoundView,
    *,
    task: bool = False,
    request: str = "",
    summary: str = "",
    briefing: str = "",
    task_note: str = "",
) -> tuple[str, Shown]:
    """The text of one round turn, and its area and frontier lines.

    The state block reads the pose line and, in full on every turn, with ``view.areas`` the
    link lines and each area's line over its indented frontier lines, and without it the
    frontier lines alone. ``task`` opens the turn with the task in play, as the turn
    opening a task does. ``summary`` is the progress summary of an action the model did not
    call, such as the runner's opening-turn move, ``briefing`` the run's briefing and ``task_note``
    the note the previous subtask closed with, `with_objects` included. ``request``
    other than `MOVE` adds a ``request:`` line.
    Nothing matches observed objects against the goal.
    """
    blocks = [summary] if summary else []
    if task:
        blocks.extend(_task_blocks(state, briefing, task_note))
    elif briefing or task_note:
        blocks.extend(_task_blocks(state, briefing, task_note)[1:])
    if task and _detects(state):
        blocks.extend(_added_words(state))
    if request and request != MOVE:
        blocks.append("request: " + request)
    lines = [pose_line(state)] if view.pose else []
    entries = frontier_entries(state, view) if view.lines else []
    named = area_parts(state) if view.areas and view.lines else []
    if view.areas and view.lines:
        lines.extend(link_lines(state))
        lines.extend(area_lines(state, entries))
    else:
        lines.extend(line for _owner, line in entries)
    if lines:
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks), Shown(named, [line for _owner, line in entries])

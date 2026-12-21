"""Read the engine's observed state back for `recall`, in the ``@(x,y)`` point grammar.

Each entry is a target of the shared set (`agent.episode.points.resolve`) or a bare
category. Nothing is matched against the goal: an entry names what it reads.
"""

from __future__ import annotations

import math

from a11 import status as a11_status

from agent import types
from agent.mapping import nav
from agent.episode import points
from agent.state import EpisodeState, LiveArea, category_slug


#: The entry that reads as the body's own point: its area, frontiers and objects nearby.
HERE = "here"


class Reading:
    """One snapshot's objects, areas and frontiers on the body's floor, read for recall."""

    def __init__(self, state: EpisodeState, radius: float) -> None:
        self.state = state
        self.radius = radius
        self.grid = points.floor_grid(state)
        self.floor = state.live.floor_index or 0
        self.objects = points.objects(state)
        self.areas = points.areas(state)
        #: The area whose block is being listed; its own objects read without its prefix.
        self.listing = ""

    def entry(self, text: str) -> types.RecallEntry:
        """The lines one entry reads, or its refusal as a ``missing`` entry. `HERE` reads as
        the body's own point."""
        try:
            target = points.resolve(
                self.state, self.here() if text.strip() == HERE else text, bare="category",
            )
        except a11_status.StatusException as error:
            return types.RecallEntry(entry=text, kind="missing", lines=[error.status.message])
        lines = getattr(self, target.kind)(target)
        return types.RecallEntry(entry=text, kind=target.kind, lines=lines)

    def here(self) -> str:
        """The body's point, ``@(x,y)``."""
        return points.point_text(self.state, points.body_point(self.state))

    # ── one renderer per target kind ──

    def point(self, target: types.Target) -> list[str]:
        cell = points.snap(self.grid, target.point)
        holder = self.holder(cell)
        near = self.near({cell})
        return [
            " ".join([target.ref, *([self.area_name(holder.id)] if holder else ["no area"]),
                      f"radius={self.radius:.1f}m"]),
            self.listed("frontiers", [
                self.frontier_text(frontier) for frontier in points.frontiers(self.state)
                if near & set(frontier.cells)
            ]),
            self.listed("objects", self.tokens(self.within(near))),
        ]

    def area(self, target: types.Target) -> list[str]:
        raw = target.area
        lines = [points.area_name(self.state, raw, points.point_text(self.state, target.point))]
        held = [node_id for node_id, instance in self.objects.items() if instance.room == raw]
        self.listing = raw
        lines += [" " + self.placed(node_id) for node_id in self.ordered(held)]
        self.listing = ""
        lines.append(self.listed("frontiers", [
            self.frontier_text(frontier) for frontier in points.frontiers(self.state)
            if frontier.id.rsplit("/", 1)[0] == raw
        ]))
        lines.append(self.listed("links", [
            self.link_text(*pair) for pair in sorted(
                (points.link_pair(self.state, *pair) for pair in points.links(self.state)
                 if raw in pair and all(one in self.areas for one in pair)),
                key=lambda pair: points.link_ref(self.state, *pair),
            )
        ]))
        marks = [
            points.mark_text(self.state, mark) for mark in points.marks(self.state)
            if getattr(self.holder(points.snap(self.grid, mark.position)), "id", None) == raw
        ]
        return [*lines, "notes " + " ".join(marks)] if marks else lines

    def frontier(self, target: types.Target) -> list[str]:
        frontier = next(
            frontier for frontier in points.frontiers(self.state) if frontier.id == target.opening
        )
        room = frontier.id.rsplit("/", 1)[0]
        grown = (
            "no stop-look" if frontier.gained_m2 is None
            else f"stop-look grew it {frontier.gained_m2:.1f}m²"
        )
        return [
            " ".join([self.frontier_text(frontier),
                      self.area_name(room) if room in self.areas else "no area", grown]),
            self.listed(f"objects within {self.radius:.1f}m",
                        self.tokens(self.within(self.near(set(frontier.cells))))),
        ]

    def link(self, target: types.Target) -> list[str]:
        lines = [self.link_text(target.area, target.other)]
        cells = {points.snap(self.grid, target.point)} if target.point else set()
        near = self.within(self.near(cells))
        for raw in (target.area, target.other):
            side = [node_id for node_id in near if self.objects[node_id].room == raw]
            lines.append(self.listed(f"{nav.room_display_id(self.state, raw)} side",
                                     self.tokens(side)))
        return lines

    def object(self, target: types.Target) -> list[str]:
        lines = [" ".join([target.ref, *self.held_by(target.node_id)])]
        support = self.support(target.node_id)
        if support:
            lines.append(" " + support)
        held = [node_id for node_id, other in self.objects.items() if other.supporter == target.node_id]
        lines.append(self.listed(" holds", self.tokens(held)))
        return lines

    def category(self, target: types.Target) -> list[str]:
        """Every observed object of the category, nearest the body first, one line each: its
        token under its area, then what it rests on, ``A1:book@(2.1,0.0) on bed@(2.0,0.3)``.
        The supporter reads without the area its object already names."""
        body = points.body_point(self.state)
        same = [
            node_id for node_id, instance in self.objects.items()
            if target.category in points.shown_names(self.state, instance)
        ]
        same.sort(key=lambda node_id: (points.cell_distance(
            self.grid, self.objects[node_id].evidence_cells[self.floor], body), node_id))
        lines = []
        for node_id in same:
            raw = self.objects[node_id].room
            self.listing = raw if raw in self.areas else ""
            text = points.under_area(self.state, self.listing, self.token(node_id))
            lines.append(" ".join(filter(None, [text, self.support(node_id)])))
        self.listing = ""
        return lines

    # ── shared pieces ──

    def holder(self, cell: int) -> LiveArea | None:
        """The area of this floor holding ``cell``, or None."""
        return next((area for area in self.areas.values() if cell in area.cells), None)

    def area_name(self, raw: str) -> str:
        return nav.room_display_id(self.state, raw)

    def held_by(self, node_id: str) -> list[str]:
        """The id of the area holding an object, where one on this floor does and its token
        does not already read under it."""
        instance = self.objects[node_id]
        if instance.room not in self.areas or points.holder(self.state, instance):
            return []
        return [self.area_name(instance.room)]

    def token(self, node_id: str) -> str:
        return points.noted_token(self.state, self.grid, self.objects[node_id], self.listing)

    def tokens(self, node_ids: list[str]) -> list[str]:
        return [self.token(node_id) for node_id in self.ordered(node_ids)]

    def ordered(self, node_ids: list[str]) -> list[str]:
        """Objects by category, then by point."""
        return sorted(node_ids, key=lambda node_id: (
            category_slug(self.objects[node_id].category), self.token(node_id),
        ))

    def placed(self, node_id: str) -> str:
        """An object with what it rests on."""
        return " ".join([self.token(node_id), *filter(None, [self.support(node_id)])])

    def support(self, node_id: str) -> str:
        """``on <supporter>``, where observed."""
        supporter = self.state.live.instances.get(self.objects[node_id].supporter or "")
        if supporter is not None and self.objects[node_id].supporter in self.objects:
            return "on " + self.token(self.objects[node_id].supporter)
        if supporter is not None:
            return "on " + category_slug(supporter.category)
        return ""

    def near(self, cells: set[int]) -> set[int]:
        """The cells whose centres lie within the radius of a centre of ``cells``."""
        width, height = int(self.grid["gw"]), int(self.grid["gh"])
        reach = int(self.radius / float(self.grid["voxel_m"]))
        disk = [(row, col) for row in range(-reach, reach + 1) for col in range(-reach, reach + 1)
                if math.hypot(row, col) <= reach]
        out = set()
        for cell in cells:
            row, col = divmod(cell, width)
            out.update(
                (row + d_row) * width + col + d_col for d_row, d_col in disk
                if 0 <= row + d_row < height and 0 <= col + d_col < width
            )
        return out

    def within(self, near: set[int]) -> list[str]:
        """Objects with an evidence cell among ``near``."""
        return [
            node_id for node_id, instance in self.objects.items()
            if near.intersection(instance.evidence_cells[self.floor])
        ]

    def frontier_text(self, frontier) -> str:
        return points.with_note(points.frontier_ref(self.state, frontier) + points.point_text(
            self.state, points.frontier_point(self.grid, frontier)),
            points.frontier_note(self.state, frontier))

    def link_text(self, one: str, other: str) -> str:
        point = points.link_point(self.state, self.grid, one, other)
        return points.link_ref(self.state, one, other) + (
            points.point_text(self.state, point) if point else "")

    @staticmethod
    def listed(name: str, items: list[str]) -> str:
        return f"{name} {', '.join(items) if items else 'none'}"


def recall(state: EpisodeState, entries: list[str], radius: float) -> types.Recall:
    """What each entry reads on the body's floor, in order."""
    reading = Reading(state, radius)
    return types.Recall(
        revision=state.revision, entries=[reading.entry(text) for text in entries],
    )

"""Record where the body stands as captures segment the survey into areas.

An area takes its display id the first time surveyed floor forms it, and a walked crossing
between two areas records an edge. Connectivity is walked, never read from the house.
"""

from __future__ import annotations

from collections.abc import Iterable

from agent.state import EpisodeState


def register_area(state: EpisodeState, area: str) -> None:
    """Give ``area`` the display id `agent.mapping.nav.room_display_id` renders.

    ``visit_order`` fixes the numeral when surveyed floor first forms the area. Entering it,
    revealing contents in it, or extending its survey later does not renumber it.
    """
    if area not in state.graph.visit_order:
        state.graph.visit_order.append(area)


def reveal(state: EpisodeState, node_ids: Iterable[str], room: str) -> dict[str, str]:
    """Record what one capture rendered, each node in the area its own samples put it in.

    An area holding a node is registered whether or not a walk has entered it, so a thing seen
    through a frontier draws in the block it really stands in. A node whose evidence lies
    outside segmented floor stays unplaced. ``room`` holds a node with no instance record.
    An instance a `reveal` verdict rejected is skipped.

    Returns each node's home area, which is what a caller reporting the glimpse counts over.
    """
    homes: dict[str, str] = {}
    for node_id in node_ids:
        held = state.live.instances.get(node_id)
        if held is not None and held.rejected:
            continue
        home = held.room if held is not None else room
        homes[node_id] = home
        known = state.live.revealed_ids.setdefault(home, [])
        if node_id not in known:
            known.append(node_id)
        if home:
            register_area(state, home)
    state.live.revealed_ids = {
        area: sorted(set(ids)) for area, ids in state.live.revealed_ids.items()
    }
    return homes


def enter_room(state: EpisodeState, dest: str) -> None:
    """Record a crossing from the current location into ``dest``, and stand there.

    The crossing alone: the edge, the visit and the location, with nothing appended to
    ``history``. A walk records a crossing without spending a step, since a body on a navmesh crosses a threshold whether or not a turn was taken.
    """
    location = state.graph.location
    state.graph.traversed_edges.add(tuple(sorted((location, dest))))
    state.graph.visited_rooms.add(dest)
    register_area(state, dest)
    state.graph.location = dest


def stand_in(state: EpisodeState, room: str) -> None:
    """Put the body in ``room`` with no crossing recorded.

    The first room of a live episode, which the first capture names once the floor segments.
    There is nowhere it was walked from, so no edge is written.
    """
    state.graph.visited_rooms.add(room)
    register_area(state, room)
    state.graph.location = room


#: The raw id of a live body's start point while no segmented area holds it. It takes the
#: first ``visit_order`` slot, so it renders as ``A0``.
SPAWN = "spawn"


def register_areas(state: EpisodeState, holding: str, others: Iterable[str]) -> None:
    """Give every current area a display id, ``holding``, the area under the body, first.

    A first capture that segments no area under the body registers `SPAWN` in the first slot.
    The fold names an area later forming under a body still standing there `SPAWN` too, so
    that area keeps ``A0``.
    """
    if not holding and not state.graph.visit_order:
        register_area(state, SPAWN)
    for area in [holding, *others] if holding else others:
        register_area(state, area)


def settle(state: EpisodeState, here: str) -> None:
    """Stand a still body in ``here``, the area under it, or at `SPAWN` where none is."""
    if not here:
        if not state.graph.location:
            stand_in(state, SPAWN)
    elif here != state.graph.location:
        enter_room(state, here) if state.graph.location else stand_in(state, here)

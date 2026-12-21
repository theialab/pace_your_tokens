"""Build and render what `move`, `reveal` and `path` return, in the ``@(x,y)`` grammar.

A `move` reads::

    move F1 arrived walked=3.2m @(3.0,-2.1) facing=-20
    new chair@(3.6,-3.0), table@(4.1,-2.6)
    stop chair@(3.6,-3.0), table@(4.1,-2.6), sofa@(2.0,-3.5)

``new`` lists the objects first seen during the call and ``stop`` the objects the captures at
the final pose show, each nearest the body first, a noted object followed by its note in
quotes. A `reveal` captions each frame it attaches,
in order, and closes on `QUESTION`. A `path` reads one line per target. No result names an
area tag, a revision or a goal.
"""

from __future__ import annotations

import math

from agent import types
from agent.episode import points
from agent.state import EpisodeState

#: The line closing every `reveal` result.
QUESTION = "Which is better to reach the goal?"


def objects_seen(state: EpisodeState, captures: set[int]) -> list[str]:
    """Tokens of the objects any of ``captures`` rendered, nearest the body first."""
    return _tokens(state, [
        node_id for node_id, instance in points.objects(state).items()
        if not instance.rejected and captures & set(instance.seen_captures)
    ])


def objects_new(before: EpisodeState, after: EpisodeState) -> list[str]:
    """Tokens of the objects ``after`` holds and ``before`` did not, nearest the body first."""
    return _tokens(after, [
        node_id for node_id, instance in points.objects(after).items()
        if not instance.rejected and node_id not in before.live.instances
    ])


def object_notes(state: EpisodeState, tokens: list[str]) -> dict[str, str]:
    """The note on each object of ``tokens`` that has one, by its token."""
    if not state.graph.object_notes or not tokens:
        return {}
    grid = points.floor_grid(state)
    noted = {
        points.token(state, grid, instance): state.graph.object_notes[node_id].note
        for node_id, instance in points.objects(state).items()
        if node_id in state.graph.object_notes
    }
    return {token: noted[token] for token in tokens if token in noted}


def stop_captures(state: EpisodeState, since: int) -> set[int]:
    """The captures after count ``since``, all taken at the final pose; the latest capture
    where none followed it, since a pose captured before takes no new one."""
    taken = set(range(since + 1, state.live.captures + 1))
    return taken or ({state.live.captures} if state.live.captures else set())


def _tokens(state: EpisodeState, node_ids: list[str]) -> list[str]:
    if not node_ids:
        return []
    grid = points.floor_grid(state)
    body = points.body_point(state)
    floor = state.live.floor_index or 0
    instances = state.live.instances
    near = sorted(node_ids, key=lambda node_id: (
        points.cell_distance(grid, instances[node_id].evidence_cells[floor], body), node_id,
    ))
    return [points.token(state, grid, instances[node_id]) for node_id in near]


def move(value: types.MoveResult, objects: bool = True) -> str:
    """One `move`'s result text, naming each object once: ``new`` the ones first seen on the
    way and out of the final pose's view, ``stop`` the ones it shows, ``+`` marking the new.
    Without ``objects``, a setting taking no object target, both lists are left out."""
    head = ["move"]
    if value.to:
        head.append(value.to)
    if value.face:
        head.append(f"face={value.face}")
    if value.status:
        head.append(value.status)
    if value.walked_m is not None:
        head.append(f"walked={value.walked_m:.1f}m")
    head.extend([value.point, f"facing={value.facing}"])
    new = set(value.new)

    def noted(token: str) -> str:
        return points.with_note(token, value.object_notes.get(token, ""))

    listed = [
        "new " + (", ".join(noted(token) for token in value.new if token not in value.stop)
                  or "none"),
        "stop " + (", ".join(("+" if token in new else "") + noted(token) for token in value.stop)
                   or "none"),
    ] if objects else []
    return "\n".join([" ".join(head), *listed, *value.notes])


def _missing(name: str, why: str) -> str:
    """Why ``name`` has no answer, naming it once."""
    return why if why.startswith(name) else f"{name}: {why}"


def frame_caption(frame: types.RevealedFrame) -> str:
    """``F1: frame @(x,y) facing=θ, 4.1 m away``, or why no frame shows the target."""
    if not frame.capture:
        return _missing(frame.target, frame.missing)
    away = "" if frame.distance is None else f", {frame.distance:.1f} m away"
    return f"{frame.target}: frame {frame.point} facing={frame.facing}{away}"


def reveal(value: types.Revealed) -> str:
    """One `reveal`'s text: a caption per target, in the order the frames follow, then
    `QUESTION`."""
    return "\n".join([*(frame_caption(frame) for frame in value.frames), QUESTION])


def view_repeated(pose: str, revealable: bool) -> str:
    """The refusal of a `move` whose view at camera pose ``pose``, ``@(x,y) facing=θ``, repeats
    one already captured; where ``revealable``, it names the `reveal` that shows that frame."""
    if revealable:
        return (f"the view {pose} was already captured; reveal {pose} shows its frame,"
                " or choose another target or face")
    return f"the view {pose} was already captured; choose another target or face"


def links_crossed(through: list[str]) -> list[str]:
    """``A1:A2`` for each step between two areas a route's `FloorRoute.through` names."""
    areas = [step for step in through if step != types.UNSEEN_FLOOR]
    return [f"{one}:{other}" for one, other in zip(areas, areas[1:]) if one != other]


def route(line: types.RouteLine) -> str:
    """One `path` line: ``F1 route=3.2m links=A0:A2 unsurveyed=1.1m``."""
    if line.route is None:
        return _missing(line.target, line.missing)
    if line.route.status != "reachable" or line.route.distance_m is None:
        return f"{line.target} route=none"
    text = f"{line.target} route={line.route.distance_m:.1f}m"
    if line.links:
        text += " links=" + ",".join(line.links)
    if line.route.unseen_m and math.isfinite(line.route.unseen_m) and line.route.unseen_m >= 0.05:
        text += f" unsurveyed={line.route.unseen_m:.1f}m"
    return text


def path(value: types.Routes) -> str:
    """One `path`'s text, a line per target."""
    return "\n".join(route(line) for line in value.routes)

"""Run the verbs that change what an episode has observed: look and rotate.

Each takes an `agent.state.EpisodeState`, mutates it, and returns ``(state, outcome)``.

Nothing is checked before a verb runs, so where the agent goes and how long it stays are its
own decisions. A verb checks its own arguments and raises `a11.StatusCode.INVALID_ARGUMENT` on
one that names nothing; the transaction aborts, so a refused call leaves the record as it was
and `agent.episode.steps` writes the refusal to the log.
"""

from __future__ import annotations

import math

import a11

from agent import sim as sim_package
from agent import state as episode_state
from agent.mapping import nav
from agent.sim import sim as live_sim
from agent.sim import world
from agent.episode import moves, outcomes, render
from agent.state import (
    EpisodeState,
    NavigationProgress,
)

# ── look ────────────────────────────────────────────────────────────────────


def _named(
    state: EpisodeState, node_ids: list[str], grid: dict | None,
) -> list[outcomes.RevealedNode]:
    """``node_ids`` as `nav.object_name` names them, ``mug@92/1.5``."""
    return [outcomes.RevealedNode(id=node_id, label=nav.object_name(state, node_id, grid))
            for node_id in node_ids]


def _outside(state: EpisodeState, outside: list[tuple[str, str]]) -> list[str]:
    """The node ids of ``outside``, structure left out.

    A capture through a frontier renders the far room's walls and floor as readily as the things
    standing in it, and those carry nothing a step acts on.
    """
    return [
        node_id for _home, node_id in outside
        if not world.is_surface_category(
            getattr(state.live.instances.get(node_id), "category", "") or "")
    ]


def look(
    state: EpisodeState,
    episode_id: str = "",
    *,
    record: bool = True,
    pitch_degrees: float = 0.0,
    direction: str = "ahead",
    reason: str = "",
    rebuild_topology: bool = True,
    preview: bool = True,
    steps: int = 1,
) -> tuple[EpisodeState, outcomes.LookOutcome]:
    """Take one sensor capture and fold its evidence into the live episode.

    A live capture records an instance immediately, in the area its own depth samples put it.
    A sofa seen across an archway is recorded where it stands rather than dropped, so the graph
    holds sensor evidence and not what an annotated region allows. Instances a
    walk captured on the way to this pose (`state.live.en_route_ids`) are reported alongside
    this capture's own, so the reveal covers everything seen since the last look.

    The capture folds into the episode's own survey through
    `agent.sim.session.absorb`: the per-cell semantic layer a map draws, the areas the
    floor segments into, the observed instances the graph groups, and each area's frontiers. The
    body's own area is read back after the fold, since the capture may have re-segmented it.

    Each look takes its requested level or pitched sensor capture. Directional `look` turns the
    body, and a capture from a pose already taken here is refused. A recorded look spends
    ``steps``, 0 where it closes a `move` whose walk spent the call's step.
    """
    # These import `agent.episode`, so they load on use.
    from agent.mapping import visual_memory  # noqa: PLC0415
    from agent.sim import session as live_session  # noqa: PLC0415

    room = state.graph.location
    display = nav.room_display_id(state, room)
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if not grids:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=(
                f"{state.dataset}/{state.house} carries no live_map_grids to fold a capture"
                " into. Materialize it with `python scripts/datasets/hm3d.py materialize`."
            ),
        ).to_exception()
    position = list(state.live.position or [])
    rotation = list(state.live.rotation or [])
    pose = [*position[:3], sim_package.heading_of(rotation) or 0.0]
    if pitch_degrees:
        pose.append(pitch_degrees)
    taken = _poses_here(state, position)
    if any(_same_pose(seen, pose) for seen in taken):
        # The render from a pose already captured is the frame that look folded in, so a sweep
        # back onto its own first heading ends here. Make the action itself enforce the
        # boundary instead of trusting a model to infer it from prose.
        return state, outcomes.LookOutcome(room=display, pose_repeated=True)
    scene = live_session.scene_for(state.dataset, state.house, state.live.camera_rig, state.body)
    floor_index = live_sim.floor_for(grids, position[1] if len(position) > 1 else 0.0)
    materialized_grid = grids[max(0, min(floor_index, len(grids) - 1))]
    grid = live_session.affine_of(materialized_grid)
    known_before = {node_id for ids in state.live.revealed_ids.values() for node_id in ids}
    floor_before = set(state.live.evidence.floor_cells.get(floor_index, set()))
    first = state.live.captures == 0 and not state.live.look_poses
    stop = live_session.frontier_stop(state) if record else None
    captures = [(position, pitch_degrees)]
    capture = None
    frames = None
    seen: set[str] = set()
    detect = live_session.detector(episode_id, state)
    for index, (capture_position, pitch_degrees) in enumerate(captures):
        capture, frames = scene.capture(
            capture_position,
            rotation or [0.0, 0.0, 0.0, 1.0],
            materialized_grid,
            floor_index,
            detect,
            preview=preview and index == len(captures) - 1,
            pitch_degrees=pitch_degrees,
        )
        state.live.pitched(pitch_degrees)
        resegmented = rebuild_topology and index == len(captures) - 1
        if resegmented:
            live_session.absorb(episode_id, state, capture, materialized_grid)
        else:
            live_session.absorb(
                episode_id,
                state,
                capture,
                materialized_grid,
                rebuild_topology=False,
            )
        seen.update(live_session.visible_instance_ids(state, capture))
        visual_memory.keep(
            episode_state.episode_dir(episode_id),
            state.live.captures,
            capture,
            state,
            materialized_grid,
            frames,
            resegmented=resegmented,
        )
        look_pose = [*capture_position[:3], sim_package.heading_of(rotation) or 0.0]
        if pitch_degrees:
            look_pose.append(pitch_degrees)
        state.live.look_poses = [*state.live.look_poses, look_pose]
    assert capture is not None
    final_position = list(captures[-1][0])
    live_session.remember_capture(
        episode_id,
        live_session.LatestCapture(
            capture=capture,
            grid=grid,
            sequence=state.live.captures,
            room=room,
            colour=(frames or {}).get("colour", b""),
            depth=(frames or {}).get("depth", b""),
        ),
    )
    state.live.position = final_position
    state.live.rotation = list(rotation)
    state.live.observation_required = False
    state.live.metres_since_look = 0.0
    # One trail entry per look, which is what a map draws the visited points from.
    if not first or final_position != position:
        state.live.pose_history.append(final_position)
    # The fold re-segments the floor, so where the body stands is read back from it.
    moves.settle(state, live_session.area_at(state, floor_index, final_position))
    room = state.graph.location or room
    display = nav.room_display_id(state, room) if room else display
    # A walk to this pose may have seen instances along the way. Report those beside
    # instances in this terminal capture.
    seen = sorted(seen | set(state.live.en_route_ids))
    state.live.en_route_ids = []
    homes = moves.reveal(state, seen, room)
    elsewhere = sum(1 for home in homes.values() if home != room)
    outside = [
        (home, node_id)
        for node_id, home in homes.items()
        if home != room and node_id not in known_before
    ]
    rendered = set(seen)
    fresh = sorted(
        node_id for node_id in state.live.revealed_ids.get(room, []) if node_id in rendered
    )
    new_here = [node_id for node_id in fresh if node_id not in known_before]
    # A capture from a new pose that turns up nothing new settles the area; one that turns up
    # something unsettles it, however long it has stood.
    settled = set(state.live.settled_rooms)
    if new_here:
        settled.discard(room)
        state.graph.concluded_rooms.discard(room)
    else:
        settled.add(room)
    state.live.settled_rooms = settled
    live_session.record_gain(state, stop)
    evidence = nav.floor_grid(state)
    outcome = outcomes.LookOutcome(
        room=display,
        revealed=_named(state, new_here, evidence),
        visible=_named(state, fresh, evidence),
        new_instances=len(rendered - known_before),
        new_surveyed_cells=len(set(state.live.evidence.floor_cells.get(floor_index, set())) - floor_before),
        elsewhere=_named(state, _outside(state, outside), evidence),
        glimpse=outcomes.Glimpse(
            instances=len(seen),
            from_neighbours=elsewhere,
            openings=len(state.live.openings.get(room) or []),
        ),
    )
    if record:
        state.graph.spend(
            "look",
            render.look(outcome),
            steps=steps,
            because=reason,
            progress=NavigationProgress(
                action="look", destination=direction,
                new_instances=outcome.new_instances,
                new_surveyed_cells=outcome.new_surveyed_cells,
            ),
            pose=state.live.position,
            heading=facing(state),
            in_view=live_session.nodes_for(state, set(rendered)),
            capture=state.live.captures,
            trail=len(state.live.pose_history),
        )
    return state, outcome


#: How close two capture points count as one, in metres.
_POINT_TOLERANCE = 1e-4

#: How close two headings count as one, in radians -- 0.06 degrees. Wide enough that the
#: quaternion drift of four accumulated 90-degree turns still closes the circle, and far under
#: any turn a caller asks for.
_HEADING_TOLERANCE = 1e-3


def new_headings(state: EpisodeState, headings: list[float]) -> list[bool]:
    """Whether a level capture where the body stands, facing each of ``headings`` in turn,
    would be new, counting the headings before it in the list as captured."""
    position = list(state.live.position or [])
    taken = _poses_here(state, position)
    fresh = []
    for heading in headings:
        pose = [*position[:3], heading]
        fresh.append(not any(_same_pose(seen, pose) for seen in taken))
        taken.append(pose)
    return fresh


def _poses_here(state: EpisodeState, position: list[float]) -> list[list[float]]:
    """Recorded captures at this position on the episode's selected floor."""
    return [seen for seen in state.live.look_poses if _same_point(seen, position)]


def _same_point(one: list[float], other: list[float]) -> bool:
    """Whether two poses stand on the same ``[x, y, z]``."""
    if len(one) < 3 or len(other) < 3:
        return False
    return all(abs(one[i] - other[i]) <= _POINT_TOLERANCE for i in range(3))


def _same_pose(one: list[float], other: list[float]) -> bool:
    """Whether two captured body headings and sensor pitches name one view.

    The heading is compared around the circle, so a sweep of four 90-degree turns reads its
    fifth capture as the first heading again.
    """
    if len(one) < 4 or len(other) < 4 or not _same_point(one, other):
        return False
    gap = abs(one[3] - other[3]) % (2 * math.pi)
    same_heading = min(gap, 2 * math.pi - gap) <= _HEADING_TOLERANCE
    one_pitch = one[4] if len(one) > 4 else 0.0
    other_pitch = other[4] if len(other) > 4 else 0.0
    return same_heading and abs(one_pitch - other_pitch) <= _HEADING_TOLERANCE


def facing(state: EpisodeState) -> float | None:
    """Which way the body faces, radians in the world's XZ plane, or None where it has no pose.

    Recorded beside a call's pose, so a replay points its view cone where the body looked.
    """
    if not state.live.rotation:
        return None
    faced = sim_package.heading_of(state.live.rotation)
    return None if faced is None else round(faced, 4)


def rotate(
    state: EpisodeState, degrees: float
) -> tuple[EpisodeState, outcomes.Rotated]:
    """Face the body ``degrees`` further round, and report where it now looks.

    The new pose is what the next `look` renders from; a rotation onto a heading already captured from this
    point leaves that look refused.
    """
    # `agent.sim.session` imports `agent.episode`, so it loads on use.
    from agent.sim import session as live_session  # noqa: PLC0415

    scene = live_session.scene_for(state.dataset, state.house, state.live.camera_rig, state.body)
    faced = scene.rotate(
        list(state.live.position or []), list(state.live.rotation or []), float(degrees)
    )
    state.live.turned(sim_package.yaw_between(state.live.rotation, faced["rotation"]))
    state.live.acted(math.ceil(round(abs(float(degrees)) / sim_package.TURN_ANGLE_DEG, 6)))
    state.live.position = list(faced["position"])
    state.live.rotation = list(faced["rotation"])
    outcome = outcomes.Rotated(
        room=nav.room_display_id(state, state.graph.location),
        degrees=round(float(degrees), 2),
        heading=round(sim_package.heading_of(state.live.rotation) or 0.0, 4),
    )
    # Nothing appended to ``history``: `agent.episode.steps` counts a step per entry,
    # and facing another way costs none. The transcript still carries the rendered row.
    return state, outcome

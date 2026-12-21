"""Declare and run `move`: walk to a target, turn where the body stands, and capture.

A move walks to ``to`` where it names one, capturing every `mapping.SURVEY_GAP_M` off surveyed
floor, then turns as ``face`` says, capturing every `sim_package.TURN_CAPTURE_DEGREES`. Without
``face`` it sweeps `sim_package.FAN_DEGREES` either side, or turns to face the object it walked to.
A move costs one step: the walk spends it, and a closing look spends it only where the move
did not walk. It runs inside `engine.call`, so the walk and the looks write one `move`
record.

The report is `agent.episode.results.move`'s text. The sensor ports carry the last
capture's frames and cells for the dashboard; no frame reaches the playing model.
"""

from __future__ import annotations

import asyncio
import time

import a11
from a11 import status as a11_status
from pydantic import BaseModel, Field

from agent import benchmarks, engine, mapping, sim as sim_package
from agent.episode import text_map
from agent.mapping import nav
from agent.records import repository
from agent import types
from agent.sim import world
from agent.actions import control, deadline, turn
from agent.episode import outcomes, points, queries, render, results
from agent.mapping import wire
from agent.sim import session, sim, walker
from agent.state import EpisodeState, LiveInstance, NavigationProgress, NavStateDoc, is_frontier_ref

#: The ``face`` words that turn or tilt the body rather than aim it at a target.
DIRECTIONS = ("left", "right", "around", "up", "down")

#: Least wall time between two record writes a live walk makes between its ends.
ROUTE_PUBLISH_INTERVAL_S = 1.0

class MoveRequest(BaseModel):
    """Where to walk and face, and why."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    to: str = Field(
        default="", exclude_if=lambda value: not value,
        description=(
            "Where to walk, a target as the system prompt's Points read it; a link stops on its"
            " seam facing its second area. Omitted, the body stays where it stands."
        ),
    )
    face: str = Field(
        default="", exclude_if=lambda value: not value,
        description=(
            "Where to face once there: left or right turns 90°, around a full circle, up or"
            " down tilts the camera 30°, and a target as in `to` turns toward it. Omitted, a"
            " walk to an object turns to face it and any other move sweeps 60° either side."
        ),
    )
    reason: str = Field(
        min_length=1,
        description="What this move should reveal and why that serves the task.",
    )


MOVE_SCHEMA = a11.ActionSchema(
    name="move",
    description=(
        "Walk to a target and turn where the body stops, capturing on the way and on arrival."
        " Reports how the walk stopped, the metres walked, where the body"
        " stands and faces, the objects first seen on the way out of the final view (`new`)"
        " and the objects the final pose shows (`stop`), `+` marking those first seen."
        " Hidden obstacles can stop the walk early."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{MoveRequest.__module__}.{MoveRequest.__qualname__}",
            typeinfo=MoveRequest,
            required=True,
            unary=True,
            description="Where to walk and face, and why.",
        ),
        "control_events": control.walk_control_port(),
    },
    outputs={
        "progress": a11.ActionPortSchema(
            name="progress",
            type=f"{walker.WalkSample.__module__}.{walker.WalkSample.__qualname__}",
            typeinfo=walker.WalkSample,
            description=(
                "One typed pose per live-walk sample. Arrival and observation stops publish"
                " a terminal sample."
            ),
        ),
        "result": a11.ActionPortSchema(
            name="result",
            type="agent.types.MoveResult",
            typeinfo=types.MoveResult,
            required=True,
            unary=True,
            description="What the move did and what it saw.",
        ),
        "report": a11.ActionPortSchema(
            name="report", type="text/plain", required=True, unary=True,
            description="The move's result in the `@(x,y)` grammar.",
        ),
        "view": a11.ActionPortSchema(
            name="view",
            type=f"{NavStateDoc.__module__}.{NavStateDoc.__qualname__}",
            typeinfo=NavStateDoc,
            required=True,
            unary=True,
            description="The navigation state as the move left it.",
        ),
        "view_cone": a11.ActionPortSchema(
            name="view_cone", type="image/jpeg", unary=True,
            description="The last capture's colour frame, JPEG. Closed where none was new.",
        ),
        # Untyped because `mapping.wire` requires numpy; the wire type stays explicit.
        "capture": a11.ActionPortSchema(
            name="capture",
            type="application/x-msgpack",
            unary=True,
            description=(
                "Cells the last capture set on the house's occupancy grid, as parallel arrays"
                " (`agent.mapping.wire.CaptureDelta`). Closed where none was new."
            ),
        ),
    },
    output_to_json_field={"report": "$"},
)


@turn.in_order
async def move(action: a11.Action) -> None:
    """Walk where the request names, turn as it says, and report what the captures found."""
    request = await action["request"].consume(MoveRequest, timeout=deadline.remaining(action))
    engine.count_tool_call(request.episode_id, engine.call_key("move", request))
    with engine.call(request.episode_id, "move"):
        value, report, before = await carry(action, request)
        engine.record_report(
            request.episode_id, len(before.graph.log), report, value, request.reason
        )
        await publish(action, request.episode_id, before)
        await action["result"].finalize(value)
        await action["report"].finalize(report, mimetype="text/plain")


async def publish(action: a11.Action, episode_id: str, before: EpisodeState | None) -> None:
    """Finalise the sensor ports with the last capture since ``before``, closing them where
    ``before`` is None because the body did not move, and the view port."""
    if before is None:
        for name in ("view_cone", "capture"):
            await action[name].close()
    else:
        await _sensors(action, episode_id, before)
    await action["view"].finalize(engine.view(episode_id))


async def carry(
    action: a11.Action, request: MoveRequest,
) -> tuple[types.MoveResult, str, EpisodeState]:
    """Walk and turn as the request says, and return what the move did, its
    report and the state before it. ``action`` holds a ``progress`` port, which the walk
    publishes on and this finalises. A refused move is recorded and raised."""
    episode_id = request.episode_id
    before = engine.load_state(episode_id)
    walked: outcomes.WalkOutcome | None = None
    target: types.Target | None = None
    stop_from = before.live.captures
    try:
        try:
            target = points.resolve_offered(before, request.to) if request.to else None
            face = _face(before, request.face)
            if target is not None:
                walked, _view, stop_from = await _walk_live(
                    action, episode_id, points.route_ref(before, target), request.reason,
                    target,
                )
        except a11_status.StatusException as refused:
            engine.record_refusal(episode_id, "move", refused.status.message, request.reason)
            await action.logf("move %s: refused: %s", episode_id, refused.status.message)
            raise
    finally:
        await action["progress"].finalize()
    notes = await _close(action, request, before, walked, face, target)
    after = engine.load_state(episode_id)
    new = results.objects_new(before, after)
    stop = results.objects_seen(after, results.stop_captures(after, stop_from))
    value = types.MoveResult(
        to=target.ref if target is not None else "",
        kind=target.kind if target is not None else None,
        face=request.face.strip(),
        status=walked.stopped_by if walked is not None else "",
        walked_m=walked.metres if walked is not None else None,
        point=points.point_text(after, points.body_point(after)),
        facing=points.body_facing(after),
        new=new,
        stop=stop,
        object_notes=results.object_notes(after, [*new, *stop]),
        notes=notes,
    )
    await action.logf(
        "move %s: %s%s, %d new", episode_id, value.to or "here",
        f" {value.status} {value.walked_m:.1f} m" if walked is not None else "", len(value.new),
    )
    return value, results.move(value, objects=after.setting.accepts("object")), before


def stays(state: EpisodeState, target: types.Target) -> bool:
    """Whether a walk to ``target`` would not move the body: the route it plans from where the
    body stands, as `_walk_live` plans it, reaches the target's grounding in the body's own
    cell."""
    route = engine.visible_route(
        state, _destination(state, points.route_ref(state, target)), closest=True,
    )
    return route.status == "reachable" and len(route.points) <= 1


def _destination(state: EpisodeState, to: str) -> str:
    """The reference `queries.VisiblePaths` routes a walk to ``to``, a `points.route_ref`, by."""
    return nav.reference_token(nav.resolve_object_handle(state, to))


def _face(state: EpisodeState, face: str) -> str | types.Target:
    """``face`` as one of `DIRECTIONS`, a resolved target, or "" for none."""
    clean = face.strip()
    if not clean or clean in DIRECTIONS:
        return clean
    return points.resolve_offered(state, clean)


async def _close(
    action: a11.Action, request: MoveRequest, before: EpisodeState,
    walked: outcomes.WalkOutcome | None, face: str | types.Target,
    target: types.Target | None,
) -> list[str]:
    """Take the move's `_closing_looks` and return its notes.

    After a walk a refused look is a note, and each look listed after a refused one is tried in
    its place; a move that did not walk raises it.
    """
    episode_id = request.episode_id
    cost = 0 if walked is not None else 1
    state = engine.load_state(episode_id)
    instance = state.live.instances.get(target.node_id) if target and target.node_id else None
    looks = _closing_looks(state, face, target, walked is not None)
    notes: list[str] = []
    start = len(before.graph.log)
    for look in looks:
        try:
            if look == "fan":
                engine.fan_look(episode_id, request.reason, cost=cost)
            elif isinstance(look, types.Target):
                engine.face_look(episode_id, look.point, look.ref, request.reason, cost=cost)
            else:
                engine.look_toward(episode_id, look, request.reason, cost=cost)
        except a11_status.StatusException as refused:
            if walked is None:
                raise
            notes = [f"face {_named(look)} refused: {refused.status.message}"]
            continue
        notes = []
        if not face and look is target and instance is not None:
            rendered = _faced_rendered(episode_id, state.live.captures, instance)
            if rendered is not None:
                engine.record_target_rendered(episode_id, start, rendered)
        break
    if instance is not None and walked is not None:
        shown = queries.target_shown(instance)
        if shown is not None:
            engine.record_target_shown(episode_id, start, shown)
        notes.append(_beside(engine.load_state(episode_id), target).strip())
    return [note for note in notes if note]


def _closing_looks(
    state: EpisodeState, face: str | types.Target, target: types.Target | None, walked: bool,
) -> list[str | types.Target]:
    """The looks a move ends with, each taken only where every one before it is refused.

    A requested ``face`` is the one look. Unrequested, a walk to an object turns to face it
    unless a capture from its stop already does, and any other move sweeps `engine.fan_look`.
    """
    if face:
        return [face]
    instance = state.live.instances.get(target.node_id) if target and target.node_id else None
    if instance is None or not walked:
        return ["fan"]
    return [] if queries.faced(state, instance.node_id) else [target, "fan"]


def _named(look: str | types.Target) -> str:
    return look.ref if isinstance(look, types.Target) else look


def _faced_rendered(episode_id: str, captures: int, instance: LiveInstance) -> bool | None:
    """Whether the newest capture shows ``instance``, or None where no capture followed the
    ``captures`` count a walk ended on."""
    state = engine.load_state(episode_id)
    latest = session.latest_capture(episode_id)
    if state.live.captures <= captures or latest is None or latest.sequence != state.live.captures:
        return None
    return instance.node_id in session.visible_instance_ids(state, latest.capture)


def _beside(state: EpisodeState, target: types.Target) -> str:
    """`benchmarks.beside_target` for an object ``target``."""
    instance = points.objects(state).get(target.node_id)
    if instance is None:
        return ""
    return benchmarks.beside_target(
        points.token(state, points.floor_grid(state), instance),
        *queries.target_gap(state, instance),
    )


async def _sensors(action: a11.Action, episode_id: str, before: EpisodeState) -> None:
    """The last capture's frames and cells, or the three ports closed where the move took none.

    A live capture leaves its render on `agent.sim.session`; the bytes are no fact
    about the episode, so the record keeps none.
    """

    after = engine.load_state(episode_id)
    latest = session.latest_capture(episode_id)
    if (
        after.live.captures <= before.live.captures
        or latest is None
        or latest.sequence != after.live.captures
    ):
        for name in ("view_cone", "capture"):
            await action[name].close()
        return
    if latest.colour:
        await action["view_cone"].finalize(latest.colour, mimetype="image/jpeg")
    else:
        await action["view_cone"].close()
    delta = wire.capture_delta(latest.capture, after, latest.grid)
    await action["capture"].finalize(delta, mimetype="application/x-msgpack")


def _target_instance(state: EpisodeState, target: str) -> LiveInstance | None:
    """The observed object the routed reference ``target`` names, or None for any other."""
    hits = nav.find_node_ref(state, target)
    return state.live.instances.get(hits[0][1]) if hits else None


def _final_heading(state: EpisodeState, route: types.FloorRoute) -> float | None:
    """The route's own heading, or, for an object, the heading from its stop to the point a
    look toward the object aims at, `nav.instance_heading`."""
    instance = _target_instance(state, route.target)
    if route.heading is not None or instance is None:
        return route.heading
    return nav.instance_heading(state, instance.node_id, list(route.points[-1]))


def _target_check(
    state: EpisodeState, destination: str, grids: list[dict],
) -> walker.TargetCheck | None:
    """`walker.reached` for an object destination, `walker.closed` for a frontier, else None."""
    instance = _target_instance(state, destination)
    if instance is not None:
        return walker.reached(state, instance)
    if not is_frontier_ref(destination):
        return None
    room, frontier_id = nav.resolve_room_edge_ref(state, destination)
    frontier = next((
        frontier for frontier in state.live.openings.get(room or "", [])
        if frontier.id == frontier_id
    ), None)
    if frontier is None or not 0 <= frontier.floor_index < len(grids):
        return None
    return walker.closed(state, grids[frontier.floor_index], frontier)


def _refusal(state: EpisodeState, route: types.FloorRoute, target: types.Target | None) -> str:
    """A refused walk's message: the route as `path` reports it, the body's distance to an
    object target, and, for no route or an object, the other frontiers.

    The route names the links it crosses only where the episode's settings accept a link
    target, so a refusal names no kind of target the player cannot send.
    """
    name = target.ref if target is not None else route.target
    crossed = (results.links_crossed(route.through)
               if state.settings is None or state.settings.accepts("link") else [])
    lines = [results.route(types.RouteLine(target=name, route=route, links=crossed))]
    if target is not None and target.kind == "object":
        lines.append(_beside(state, target).strip())
    if route.status == "no_known_path" or (target is not None and target.kind == "object"):
        others = [
            points.frontier_ref(state, frontier) for frontier in points.frontiers(state)
            if target is None or frontier.id != target.opening
        ]
        lines.append("other frontiers " + (", ".join(others) or "none"))
    return "\n".join(line for line in lines if line)


async def _walk_live(
    action: a11.Action, episode_id: str, to: str, reason: str,
    target: types.Target | None = None,
) -> tuple[outcomes.WalkOutcome, NavStateDoc, int]:
    """Drive a live body to the routed reference ``to`` and record the walk.

    Returns the walk's outcome, the view it left, the capture count before its terminal
    capture, after which every capture stands at the final pose.

    Each accepted call costs one step.
    `walker.Walk` records crossings between surveyed areas. Route samples off surveyed floor
    and the terminal pose capture level, forward evidence; surveyed floor is crossed with no
    capture, its motion still counted. Each tick yields so control commands and live-state
    readers can run without delaying the route to match a playback clock. Route captures reach
    the record at most once per `ROUTE_PUBLISH_INTERVAL_S`, and once more where the route ends
    with captures unwritten.
    """
    with repository.episodes.mutating(episode_id):
        state = engine.read_live(episode_id)
        destination = _destination(state, to)
        engine.check_live_walk(state, destination, target.ref if target is not None else to)
        floor_before = set(state.live.evidence.floor_cells.get(state.live.floor_index or 0, set()))
        grids = world.live_map_grids(state.dataset, state.house, state.body)
        sim.require()
        started = nav.room_display_id(state, state.graph.location)
        visited = set(state.graph.visited_rooms)
        with session.using_scene(
            state.dataset, state.house, state.live.camera_rig, state.body,
        ) as scene:
            route = engine.visible_route(state, destination, closest=True)
            if route.status != "reachable":
                raise a11.Status(
                    code=a11.StatusCode.FAILED_PRECONDITION,
                    message=_refusal(state, route, target),
                ).to_exception()
            point = route.points[-1]

            def replan() -> tuple[list[list[float]], float | None] | None:
                nonlocal route
                fresh = engine.visible_route(state, destination, closest=True)
                if fresh.status != "reachable" or len(fresh.points) < 2:
                    return None
                route = fresh
                return fresh.points, _final_heading(state, fresh)

            walk = walker.Walk(
                state,
                scene,
                point,
                grids,
                episode_id=episode_id,
                surveyed_only=True,
                route_points=route.points,
                final_heading=_final_heading(state, route),
                replan=replan,
                target_check=_target_check(state, destination, grids),
                familiar="none",
            )
            actions_before = state.live.actions
            published, unpublished = -ROUTE_PUBLISH_INTERVAL_S, False
            async with control.Control(action) as watch:
                while not walk.done:
                    if watch.stopping:
                        walk.stop(watch.stopped_by)
                        break
                    await watch.wait_while_paused()
                    if watch.stopping:
                        walk.stop(watch.stopped_by)
                        break
                    sample = walk.step()
                    unpublished = unpublished or walk.captured
                    if (
                        unpublished
                        and time.monotonic() - published >= ROUTE_PUBLISH_INTERVAL_S
                    ):
                        repository.episodes.publish_state(episode_id, state)
                        published, unpublished = time.monotonic(), False
                    if sample is not None:
                        await action["progress"].put(sample)
                    # Habitat supplies the simulated clock. Yield for control and state readers
                    # without adding that clock to the action's wall time.
                    await asyncio.sleep(0)
        if unpublished:
            repository.episodes.publish_state(episode_id, state)
        crossed = walk.crossings
        if walk.en_route_ids:
            state.live.en_route_ids = sorted(set(state.live.en_route_ids) | set(walk.en_route_ids))
        stop_from = state.live.captures
        observation = None
        observation_error = None
        try:
            observation = engine.observe_walk(state, episode_id)
        except Exception as exc:
            observation_error = exc
            state.live.observation_required = True
        if (
            observation is not None
            and observation.pose_repeated
            and route.heading is not None
            and walk.distance_m <= walker.PROGRESS_TOLERANCE_M
        ):
            message = (
                results.view_repeated(
                    text_map.pose_line(state),
                    queries.verifies(state),
                )
                if walk.stopped_by == "arrived"
                else f"the walk stopped by {walk.stopped_by} before moving from a pose"
                f" already captured; {target.ref if target else destination} was not reached."
                " Choose another target"
            )
            raise a11.Status(code=a11.StatusCode.FAILED_PRECONDITION, message=message).to_exception()
        # A walk ending on a closest-approach route stood where it aimed without nearing the
        # object's success radius, which the outcome reports rather than an arrival.
        stopped_by = (
            "closest_approach" if walk.stopped_by == "arrived" and route.closest
            else walk.stopped_by
        )
        fresh = list(dict.fromkeys(room for room in crossed if room not in visited))
        here = state.graph.location
        new_cells = len(
            set(state.live.evidence.floor_cells.get(state.live.floor_index or 0, set())) - floor_before
        )
        aimed = _target_instance(state, route.target)
        target_distance, target_in_sight = (
            (None, None) if aimed is None else queries.target_gap(state, aimed)
        )
        seen = set(walk.en_route_ids)
        now: set[str] = set()
        latest = session.latest_capture(episode_id)
        captured = bool(
            observation is not None and latest and latest.sequence == state.live.captures
        )
        if captured:
            now = set(session.visible_instance_ids(state, latest.capture))
            seen.update(now)
        outcome = outcomes.WalkOutcome(
            observation=observation,
            from_room=started,
            to_room=nav.room_display_id(state, here),
            path=[nav.room_display_id(state, room) for room in crossed],
            entered=[nav.room_display_id(state, room) for room in fresh],
            toward=target.ref if target is not None else destination,
            observation_required=state.live.observation_required,
            new_surveyed_cells=new_cells,
            contact_cells=getattr(walk, "contacts_added", 0),
            reroutes=getattr(walk, "reroutes", 0),
            metres_since_look=round(state.live.metres_since_look, 2),
            reached=stopped_by in outcomes.ARRIVED,
            stopped_by=stopped_by,
            remaining_metres=(
                round(float(walk.pose.get("remaining_m", 0.0)), 2) if walk.pose is not None
                else 0.0
            ),
            target_distance_m=target_distance,
            target_in_sight=target_in_sight,
            target_rendered=(
                aimed.node_id in now
                if aimed is not None and target_distance is not None and captured
                else None
            ),
            metres=round(walk.distance_m, 2),
            heading=None if (facing := sim_package.heading_of(state.live.rotation)) is None
            else round(facing, 4),
        )
        state.graph.spend(
            "walk",
            render.walk(outcome),
            because=reason,
            progress=NavigationProgress(
                action="walk",
                destination=destination,
                standpoint_token=queries.route_standpoint(state, route),
                status=outcome.stopped_by,
                remaining_metres=outcome.remaining_metres,
                reroutes=outcome.reroutes,
                target_distance_m=outcome.target_distance_m,
                target_in_sight=outcome.target_in_sight,
                target_rendered=outcome.target_rendered,
                metres_since_look=outcome.metres_since_look,
                new_surveyed_cells=outcome.new_surveyed_cells,
                observation_required=outcome.observation_required,
            ),
            pose=state.live.position,
            heading=outcome.heading,
            path=crossed,
            capture=state.live.captures,
            in_view=session.nodes_for(state, seen),
            in_view_now=session.nodes_for(state, now),
            trail=len(state.live.pose_history),
            steps=1,
            actions=(state.live.actions or 0) - (actions_before or 0),
        )
        session.count_arrival(state)
        repository.episodes.publish_state(episode_id, state)
        if observation_error is not None:
            if isinstance(observation_error, a11_status.StatusException):
                raise observation_error
            raise a11.Status(
                code=a11.StatusCode.INTERNAL,
                message=f"walk observations saved; terminal capture failed: {observation_error}",
            ).to_exception() from observation_error
    return outcome, engine.view(episode_id), stop_from

"""Declare and run `step`: turn where the body stands, then walk forward.

A step turns ``angle`` degrees, left positive, capturing every `sim_package.TURN_CAPTURE_DEGREES`,
then walks ``distance`` metres the way the body faces, capturing every `mapping.SURVEY_GAP_M`.
No planner, target or detector takes part: the body goes where it faces until the distance is
covered, the robot actions left run out or a collision stops it. Each whole forward step of
`metrics.FORWARD_STEP_M` walked is one robot action. A step costs one step, and `walker.Walk`
counts the robot actions of its turn and walk. It runs inside `engine.call`, so the turn and the walk write one
`step` record.

The report is empty: the playing model reads no text about a step, and the next round turn
carries the camera frame. The record keeps the walk's metres, stop and pose; the sensor ports
carry the last capture for the dashboard.
"""

from __future__ import annotations

import asyncio
import math
import time

import a11
from a11 import status as a11_status
from pydantic import BaseModel, Field

from agent import engine, sim as sim_package, types
from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent.actions import control, deadline, turn
from agent.actions.skills import move as move_action
from agent.benchmarks import metrics
from agent.episode import outcomes, points, render
from agent.sim import session, sim, walker
from agent.state import EpisodeState, NavigationProgress

#: Metres one step may walk, four forward actions.
MAX_DISTANCE_M = 1.0


class StepRequest(BaseModel):
    """How far to turn and how far to walk, and why."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    distance: float = Field(
        default=0.0, ge=0.0, le=MAX_DISTANCE_M, exclude_if=lambda value: value == 0.0,
        description="Metres to walk forward after the turn; a collision ends the walk early.",
    )
    angle: float = Field(
        default=0.0, ge=-180.0, le=180.0, exclude_if=lambda value: value == 0.0,
        description="Degrees to turn first: left positive, right negative.",
    )
    reason: str = Field(min_length=1, description="What this step should reveal.")


STEP_SCHEMA = a11.ActionSchema(
    name="step",
    description=(
        "Turn by `angle` degrees, left positive, then walk `distance` metres forward the way"
        " the body faces. Obstacles stop the walk early."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{StepRequest.__module__}.{StepRequest.__qualname__}",
            typeinfo=StepRequest,
            required=True,
            unary=True,
            description="How far to turn and walk, and why.",
        ),
        "control_events": control.walk_control_port(),
    },
    outputs={
        name: port for name, port in move_action.MOVE_SCHEMA.outputs.items() if name != "frames"
    },
    output_to_json_field={"report": "$"},
)


@turn.in_order
async def step(action: a11.Action) -> None:
    """Turn, walk and report where the body stands."""
    request = await action["request"].consume(StepRequest, timeout=deadline.remaining(action))
    engine.count_tool_call(request.episode_id, engine.call_key("step", request))
    with engine.call(request.episode_id, "step"):
        value, report, before = await carry(action, request)
        engine.record_report(
            request.episode_id, len(before.graph.log), report, value, request.reason
        )
        await move_action.publish(action, request.episode_id, before)
        await action["result"].finalize(value)
        await action["report"].finalize(report, mimetype="text/plain")


async def carry(
    action: a11.Action, request: StepRequest,
) -> tuple[types.MoveResult, str, EpisodeState]:
    """Turn and walk as the request says, and return what the step did, its report and the
    state before it. A refused step is recorded and raised."""
    episode_id = request.episode_id
    before = engine.load_state(episode_id)
    walked: outcomes.WalkOutcome | None = None
    try:
        try:
            if not request.angle and not request.distance:
                raise a11.Status(
                    code=a11.StatusCode.INVALID_ARGUMENT, message="a step turns or walks",
                ).to_exception()
            if request.angle:
                engine.turn_look(
                    episode_id, request.angle, "step", request.reason,
                    cost=0 if request.distance else 1,
                )
            if request.distance:
                walked = await _walk_forward(action, episode_id, request)
        except a11_status.StatusException as refused:
            engine.record_refusal(episode_id, "step", refused.status.message, request.reason)
            await action.logf("step %s: refused: %s", episode_id, refused.status.message)
            raise
    finally:
        await action["progress"].finalize()
    after = engine.load_state(episode_id)
    value = types.MoveResult(
        face=f"{request.angle:g}°" if request.angle else "",
        status=walked.stopped_by if walked is not None else "",
        walked_m=walked.metres if walked is not None else None,
        point=points.point_text(after, points.body_point(after)),
        facing=points.body_facing(after),
    )
    await action.logf(
        "step %s: turned %g°%s", episode_id, request.angle,
        f", {value.status} {value.walked_m:.1f} m" if walked is not None else "",
    )
    return value, "", before


async def _walk_forward(
    action: a11.Action, episode_id: str, request: StepRequest,
) -> outcomes.WalkOutcome:
    """Walk ``request.distance`` metres the way the body faces and record the walk, as
    `move._walk_live` records a routed one: the walk captures as it goes, and a terminal
    capture folds into the record."""
    with repository.episodes.mutating(episode_id):
        state = engine.read_live(episode_id)
        grids = world.live_map_grids(state.dataset, state.house, state.body)
        sim.require()
        started = nav.room_display_id(state, state.graph.location)
        actions_before = state.live.actions
        with session.using_scene(
            state.dataset, state.house, state.live.camera_rig, state.body,
        ) as scene:
            walk = walker.Walk(
                state, scene, None, grids, episode_id=episode_id,
                forward_m=min(
                    request.distance, metrics.actions_left(state) * metrics.FORWARD_STEP_M),
            )
            published = -move_action.ROUTE_PUBLISH_INTERVAL_S
            async with control.Control(action) as watch:
                while not walk.done:
                    await watch.wait_while_paused()
                    if watch.stopping:
                        walk.stop(watch.stopped_by)
                        break
                    sample = walk.step()
                    if time.monotonic() - published >= move_action.ROUTE_PUBLISH_INTERVAL_S:
                        repository.episodes.publish_state(episode_id, state)
                        published = time.monotonic()
                    if sample is not None:
                        await action["progress"].put(sample)
                    await asyncio.sleep(0)
        if state.live.actions is not None:
            # The forward walk runs by metres; each whole forward step is one robot action.
            state.live.actions += math.ceil(round(walk.distance_m / metrics.FORWARD_STEP_M, 6))
        if walk.en_route_ids:
            state.live.en_route_ids = sorted(set(state.live.en_route_ids) | set(walk.en_route_ids))
        observation = engine.observe_walk(state, episode_id)
        outcome = outcomes.WalkOutcome(
            observation=observation,
            from_room=started,
            to_room=nav.room_display_id(state, state.graph.location),
            stopped_by=walk.stopped_by,
            reached=walk.stopped_by in outcomes.ARRIVED,
            metres=round(walk.distance_m, 2),
            heading=None if (facing := sim_package.heading_of(state.live.rotation)) is None
            else round(facing, 4),
        )
        state.graph.spend(
            "walk", render.walk(outcome), because=request.reason,
            progress=NavigationProgress(
                action="walk", status=outcome.stopped_by,
                metres_since_look=round(state.live.metres_since_look, 2),
            ),
            pose=state.live.position, heading=outcome.heading,
            capture=state.live.captures, trail=len(state.live.pose_history), steps=1,
            actions=(state.live.actions or 0) - (actions_before or 0),
        )
        session.count_arrival(state)
        repository.episodes.publish_state(episode_id, state)
    return outcome

"""Declare and run `sync_state` to publish a live episode's current map.

`agent.mapping.mapshot` and `frontend/src/lib/live/render.ts` render the state published
here. The record on disk is authoritative and changes after model steps, human looks, and
walks.

**Values.** One `states` value carries the complete authoritative map. Every
`deltas` value
carries what changed and the revision it applies to, so a reader that holds that revision can
apply it. A reader with a different revision requests a state. ``revision`` is the record's
modification time in nanoseconds and orders both streams without a separate counter.

**Control.** ``control_events`` takes two commands and no others:
``{"command": "request_state"}`` for the whole state on `states`, and
``{"command": "stop"}`` to end the stream, which closes both ports normally and reports OK.
This follows ``kControlPort`` and ``StopSignal`` in the A11 standard library's
``cpp/sdk/flow/actions/stop.h``.

The stream emits one state before any delta, because a delta against nothing cannot be applied.
Every later state is in answer to a ``request_state``.

**Sensor readings.** `readings` carries the three current sensor frames. A gameplay capture is
sent immediately. Every five seconds, an already-open simulator renders a dashboard-only sample
at the current pose without folding evidence or spending a step. Without an open simulator, the
held capture is sent again; each reading reports the age of the render it carries.

**Poses.** `poses` carries where the body stands, read from
`agent.sim.session.latest_pose` rather than from the record. A walk writes a pose per
tick, so this port reports movement at the tick rate while `deltas` stays at the record write
rate. ``pose_interval_ms`` sets how often the process is read.

**Timestamps.** Each value goes out as a chunk carrying
`a11.ChunkMetadata.timestamp`, the
moment the backend read the record, and a ``revision`` attribute holding the same number the
payload does. A reader can order and age what it holds without parsing anything.
"""

from __future__ import annotations

import asyncio

import a11
from a11.data import serialization
from pydantic import BaseModel, Field

from agent import engine, types
from agent.records import repository
from agent.actions import deadline
from agent.actions.dashboard import get_live_map
from agent.actions import control
from agent.mapping import wire
from agent.sim import session as live_session
from agent.state import EpisodeState

#: Default interval for batching state commits and checking transient sensor publications.
DEFAULT_POLL_MS = 250

#: Allowed polling interval range in milliseconds.
POLL_RANGE_MS = (50, 10_000)

#: Default pose reading interval. A pose comes from the process, so this costs one dict read
#: and no file access. `agent.sim.sim.WALK_TICK_MS` is the rate a walk writes one.
DEFAULT_POSE_MS = 33

#: Allowed pose interval range in milliseconds.
POSE_RANGE_MS = (10, 1_000)

#: Interval between fresh dashboard sensor renders.
SENSOR_INTERVAL_MS = 5_000


class SyncRequest(BaseModel):
    """Which episode's map to follow, and how closely."""

    model_config = types.STRICT

    episode_id: str = Field(min_length=1, description="The episode this call is about.")
    poll_interval_ms: int = Field(
        default=DEFAULT_POLL_MS,
        ge=POLL_RANGE_MS[0],
        le=POLL_RANGE_MS[1],
        description=(
            "Milliseconds between readings of the episode's record. A reading that finds no"
            " write emits nothing, so this bounds delta latency."
        ),
    )
    pose_interval_ms: int = Field(
        default=DEFAULT_POSE_MS,
        ge=POSE_RANGE_MS[0],
        le=POSE_RANGE_MS[1],
        description=(
            "Milliseconds between readings of the process's own current pose. A pose is a"
            " memory read, so a local reader animates a walk at this rate while the record"
            " keeps its own slower cadence."
        ),
    )


SYNC_STATE_SCHEMA = a11.ActionSchema(
    name="sync_state",
    description=(
        "Follow one HM3D-Live episode's map and emit each change. Costs no step, writes nothing,\n"
        "needs no simulator, and reads the episode record.\n\n"
        "`readings` carries fresh sensor frames every five seconds while the serving process\n"
        "holds the simulator, and immediately when a gameplay capture changes. `poses` carries\n"
        "where the body stands\n"
        "every `pose_interval_ms`, so a walk animates without one record write per frame.\n\n"
        "One `states` value carries the complete map state before any delta. Every `deltas`\n"
        "value names its source and destination revisions. A reader with a different source\n"
        "revision requests a complete state. Each value's chunk carries the record-read time.\n\n"
        'Write {"command": "request_state"} on `control_events` for another complete state, and\n'
        '{"command": "stop"} to end the stream -- the ports close normally and the call reports\n'
        "OK. Leaving that port empty is valid and runs the stream until the caller's deadline."
    ),
    inputs={
        "request": a11.ActionPortSchema(name="request", type=f"{SyncRequest.__module__}.{SyncRequest.__qualname__}", typeinfo=SyncRequest, required=True, unary=True, description="Which episode's map to follow."),
        "control_events": control.sync_control_port(),
    },
    outputs={
        "deltas": a11.ActionPortSchema(
            name="deltas",
            type="application/x-msgpack",
            typeinfo=wire.MapDelta,
            description="What changed, and the revision it applies to.",
        ),
        "states": a11.ActionPortSchema(
            name="states",
            type="application/x-msgpack",
            typeinfo=wire.MapState,
            description="The complete map state: one at the start, and one per request.",
        ),
        "readings": a11.ActionPortSchema(
            name="readings",
            type="application/x-msgpack",
            typeinfo=wire.SensorReading,
            description="The three current sensor frames, and how old they are.",
        ),
        "poses": a11.ActionPortSchema(
            name="poses",
            type="application/x-msgpack",
            typeinfo=wire.PoseUpdate,
            description="Where the body stands, one value per change, read from the process.",
        ),
    },
)


async def sync_state(action: a11.Action) -> None:
    """Emit one state, then a delta whenever the record moves and a pose whenever it changes.

    One loop, two cadences. The pose is a memory read and runs every ``pose_interval_ms``. The
    record is a file read and runs every ``poll_interval_ms``, which is the slower of the two.
    """
    request = await action["request"].consume(
        SyncRequest, timeout=deadline.remaining(action)
    )
    state = engine.read_live(request.episode_id)  # refuses a house with no map to follow
    deltas, states = action["deltas"], action["states"]
    readings, poses = action["readings"], action["poses"]
    house = (state.dataset, state.house)
    emitted, moved, ended = 0, 0, "the caller's deadline"
    sent_capture, sent_pose = -1, -1
    tick = min(request.pose_interval_ms, request.poll_interval_ms) / 1000
    sensor_elapsed_ms = 0.0
    try:
        held, revision = await _resend(action, states, request.episode_id)
        updates = repository.episodes.subscribe(request.episode_id, revision)
        next_update = asyncio.create_task(anext(updates))
        sent_capture = await _read_sensors(action, readings, request.episode_id, -1)
        sent_pose, moved = await _read_pose(action, poses, request.episode_id, house, -1, moved)
        due = 0.0
        async with control.Control(action) as watch:
            while not watch.stopping:
                if _asked_for_state(watch):
                    # Adopt the requested state as the next delta base.
                    held, revision = await _resend(action, states, request.episode_id)
                    next_update.cancel()
                    await asyncio.gather(next_update, return_exceptions=True)
                    await updates.aclose()
                    updates = repository.episodes.subscribe(request.episode_id, revision)
                    next_update = asyncio.create_task(anext(updates))
                    sent_capture = await _read_sensors(
                        action, readings, request.episode_id, -1
                    )
                    sensor_elapsed_ms = 0.0
                    continue
                await asyncio.sleep(tick)
                previous_pose = sent_pose
                sent_pose, moved = await _read_pose(
                    action, poses, request.episode_id, house, sent_pose, moved
                )
                if sent_pose != previous_pose and await _sample_sensors(
                    action, readings, request.episode_id, stationary_only=True
                ):
                    sensor_elapsed_ms = 0.0
                due += tick * 1000
                if due < request.poll_interval_ms:
                    continue
                due = 0.0
                sensor_elapsed_ms += request.poll_interval_ms
                resend_sensors = sensor_elapsed_ms >= SENSOR_INTERVAL_MS
                previous_capture = sent_capture
                sent_capture = await _read_sensors(
                    action,
                    readings,
                    request.episode_id,
                    sent_capture,
                )
                changed = sent_capture != previous_capture
                if resend_sensors and not changed:
                    refreshed = await _sample_sensors(
                        action, readings, request.episode_id
                    )
                    if not refreshed:
                        sent_capture = await _read_sensors(
                            action, readings, request.episode_id, sent_capture, resend=True
                        )
                if resend_sensors or changed:
                    sensor_elapsed_ms = 0.0
                if not next_update.done():
                    continue
                snapshot = next_update.result()
                fresh = snapshot.state
                now = fresh.revision
                next_update = asyncio.create_task(anext(updates))
                if now == revision:
                    continue
                delta = wire.map_delta(request.episode_id, held, fresh, revision, now)
                held, revision = fresh, now
                if delta.is_empty():
                    continue
                await _emit(action, deltas, delta)
                emitted += 1
            ended = watch.stopped_by or ended
    finally:
        if "next_update" in locals():
            next_update.cancel()
            await asyncio.gather(next_update, return_exceptions=True)
            await updates.aclose()
        await asyncio.gather(
            deltas.finalize(), states.finalize(), readings.finalize(), poses.finalize()
        )
    await action.logf(
        "sync_state %s: ended by %s after %d delta(s) and %d pose(s), revision %d",
        request.episode_id,
        ended,
        emitted,
        moved,
        revision,
    )


async def _read_pose(
    action: a11.Action,
    poses: a11.AsyncNode,
    episode_id: str,
    house: tuple[str, str],
    sent: int,
    counted: int,
) -> tuple[int, int]:
    """Send the current pose where its sequence is not the one already sent.

    ``sent`` is the sequence the reader holds, and ``-1`` asks for whatever the process holds.
    Returns the sequence now sent and the running count of poses sent.
    """

    pose = live_session.latest_pose(episode_id)
    if pose is None or pose.sequence == sent:
        return sent, counted
    update = wire.pose_update(episode_id, pose, live_session.elapsed_s(*house))
    await _emit(action, poses, update, revision=update.sequence)
    return pose.sequence, counted + 1


async def _read_sensors(
    action: a11.Action,
    readings: a11.AsyncNode,
    episode_id: str,
    sent: int,
    *,
    resend: bool = False,
) -> int:
    """Send the newest capture's frames when changed or explicitly requested again.

    ``sent`` is the capture the reader was last given, and ``-1`` asks for the newest whatever
    it is -- which is what a reader that has just attached, or just asked for a state, needs.
    ``resend`` publishes that same capture again for the dashboard's ten-second cadence.
    Returns the capture now sent, or ``sent`` when the process holds no capture.
    """

    latest = live_session.latest_capture(episode_id)
    if latest is None or (latest.sequence == sent and not resend):
        return sent
    reading = wire.sensor_reading(episode_id, latest)
    await _emit(action, readings, reading, revision=reading.capture)
    await action.logf(
        "sync_state %s: sensors of capture %d sent, %d ms old",
        episode_id,
        reading.capture,
        reading.age_ms,
    )
    return latest.sequence


async def _sample_sensors(
    action: a11.Action,
    readings: a11.AsyncNode,
    episode_id: str,
    *,
    stationary_only: bool = False,
) -> bool:
    """Render and send current frames without folding them into episode evidence."""

    state = engine.load_state(episode_id)
    pose = live_session.latest_pose(episode_id)
    position = list(pose.position if pose is not None else state.live.position or [])
    rotation = list(pose.rotation if pose is not None else state.live.rotation or [])
    if stationary_only and (pose is None or pose.walking):
        return False
    if len(position) < 3 or len(rotation) < 4:
        return False
    frames = live_session.sensor_frames(
        state.dataset, state.house, position, rotation
    )
    if frames is None:
        return False
    reading = wire.sensor_sample(
        episode_id,
        state.live.captures,
        pose.room if pose is not None else state.graph.location,
        frames,
    )
    await _emit(action, readings, reading, revision=reading.capture)
    await action.logf(
        "sync_state %s: current sensors at capture %d sent",
        episode_id,
        reading.capture,
    )
    return True


def _asked_for_state(watch: control.Control) -> bool:
    """Whether a ``request_state`` is waiting, every other command reported and dropped.

    `control.Control` acts on ``stop`` itself and queues the rest, so this reads the queue down
    to the first request and answers once for however many arrived together: a reader asking
    twice wants the state once.
    """
    asked = False
    while not watch.requests.empty():
        command = watch.requests.get_nowait()
        asked = asked or command == "request_state"
    return asked


async def _resend(
    action: a11.Action, states: a11.AsyncNode, episode_id: str
) -> tuple[EpisodeState, int]:
    """Read the revision and record, then emit the complete state as the next delta base."""
    held = engine.load_state(episode_id)
    revision = held.revision
    await _emit(
        action, states, wire.map_state(episode_id, held, revision, _map_of(episode_id, held))
    )
    await action.logf(
        "sync_state %s: state sent at revision %d, %d captures",
        episode_id,
        revision,
        held.live.captures,
    )
    return held, revision


def _map_of(episode_id: str, held: EpisodeState) -> wire.LiveMap:
    """Build the geometry, classified cells, and trail for one state reading."""
    return get_live_map.live_map_of(episode_id, held)


async def _emit(
    action: a11.Action, node: a11.AsyncNode, value: BaseModel, revision: int | None = None
) -> None:
    """Put one value on ``node`` as a chunk stamped with the moment it was read.

    `a11.AsyncNode.put` takes no metadata, so the chunk is built here and put whole:
    `ChunkMetadata.timestamp` carries the reading's own time and a ``revision`` attribute
    carries the number the payload names, which lets a reader order and age what it holds
    without deserialising anything. ``revision`` names it for a value with no revision of its
    own -- a `wire.SensorReading` is ordered by the capture it came from.
    """
    registry = serialization.get_global_serialization_registry()
    chunk = registry.to_chunk(value, "application/x-msgpack")
    chunk.metadata.timestamp = a11.now()
    stamped = value.revision if revision is None else revision
    chunk.metadata.set_attribute("revision", str(stamped).encode())
    await node.put_chunk(chunk)

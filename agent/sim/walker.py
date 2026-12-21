"""Walk a live episode's body over the navmesh, and keep the record and the process current.

One walker serves every movement: `move` walks the body to a target or a frontier along a
planned route.

`agent.sim.sim.Scene.walk_route`, or `act_route` on a record counting its actions, supplies
the poses. `Walk` adds what an episode needs from them:

- **The pose, per tick.** `agent.sim.session.remember_pose` publishes it for the
  process, which is what `sync_state` reads on its ``poses`` port. A pose therefore reaches a
  page at the tick rate and not at the record write rate.
- **Route captures.** A capture follows every `mapping.SURVEY_GAP_M` walked, and turns also
  capture every `sim_package.TURN_CAPTURE_DEGREES`; visible instance ids collect on
  `en_route_ids` for a caller to fold into its own reveal.
- **The record, per sample.** The map, pose, trail, and crossings enter
  `agent.state.EpisodeState`; the caller makes the one record write.

The walk runs on the thread that opened the scene. Habitat holds a GL context per thread, and a
step from a worker thread stops the process on ``GL::Context::current(): no current context``.
`Walk.step` is therefore synchronous, and an async caller sleeps between steps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any, Literal

from pydantic import BaseModel, Field

from agent import state as episode_state
from agent import benchmarks, mapping, sim as sim_package, types
from agent.mapping import nav
from agent.episode import moves as episode_moves
from agent.episode import queries
from agent.benchmarks import metrics
from agent.mapping import visual_memory, floor_paths, frontier
from agent.sim import session, sim
from agent.state import EpisodeState, LiveInstance, Frontier

#: Milliseconds of walk between samples on the record. One `sim.WALK_TICK_MS` tick is the
#: smallest step, and `sync_state` publishes each pose from the process at its own rate.
DEFAULT_SAMPLE_INTERVAL_MS = 200

#: Metres between trail points. The trail draws the route walked, and a point per tick at
#: 1.65 m/s adds 25 points a second to the record.
TRAIL_STEP_M = 0.25

#: Coordinate drift below which a route made no positional progress.
PROGRESS_TOLERANCE_M = 1e-4

#: Fresh routes one walk takes after collisions before it stops at one.
MAX_REROUTES = 2

#: Fresh routes one walk takes after route captures showed obstacles on its remaining route.
MAX_CAPTURE_REPLANS = 8

#: What a due capture takes on familiar floor, `Walk._on_familiar_floor`: a full capture, or
#: none.
FamiliarFloor = Literal["full", "none"]

#: A check a walk runs after each route capture: ``(reason, heading)`` to end the walk there,
#: turning to ``heading`` first unless it is None, or None to walk on.
TargetCheck = Callable[[], tuple[str, float | None] | None]


class WalkSample(BaseModel):
    """One pose on the way, as the walk passes it."""

    pose: types.Pose = Field(description="Where the body is, and which way it faces.")
    room: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description="Raw region id the pose falls in, on its own floor.",
    )
    distance_m: float = Field(description="Metres walked so far.")
    remaining_m: float = Field(default=0.0, description="Metres of the route left.")
    elapsed_ms: int = Field(description="Milliseconds of walk so far.")
    terminal: bool = Field(
        default=False,
        description="This is the final pose. The walk leaves its look to the model.",
    )


class Walk:
    """One navmesh walk in progress.

    Build it, then call `step` until `done`. Each call advances `sim.WALK_TICK_MS` of walk and
    returns a sample on a sample boundary, or ``None`` between boundaries.

    ``forward_m`` walks that many metres the way the body faces instead of routing to
    ``target``. The two differ only in the pose generator; every tick's
    publication and record write is the same. ``max_distance_m`` ends this walker at a
    sample carrying ``segment_limit`` without changing the simulator's route-wide cap.

    A real capture folds in every `mapping.SURVEY_GAP_M` metres travelled, so the survey never
    falls more than that far behind the body -- the walk itself keeps looking as it goes
    rather than stopping to ask the caller to. With ``surveyed_only``, every advance stays on
    `session.routing_floor_cells`, surveyed floor and the unknown floor no sensor evidence blocks.

    ``familiar`` names what a capture due on familiar floor takes, a pose whose route stays on
    surveyed floor for the next `mapping.SURVEY_GAP_M`. ``full`` reads that floor again.
    ``none`` takes no capture: the body moves and turns there, and its motion counts toward
    `metrics.actions_taken`, but no sensor reads the floor it already surveyed; the first
    pose whose route ahead leaves surveyed floor takes the capture that fell due on the way,
    before the body steps off it. Floor surveyed before the vocabulary gained a word is not
    familiar, so its captures search for that word.

    ``replan`` returns a fresh route to the walk's destination, its points and final heading,
    or None where none is reachable. A collision that records contact evidence asks it for one,
    and so does a route capture showing an obstacle on the remaining supplied route,
    `_reroute`; the walk continues along it from that pose, and distance and elapsed time run
    on across the routes.

    ``target_check`` runs after each route capture, `TargetCheck`. A reason it returns ends the
    walk where the capture stood, after an in-place turn to its heading where it gives one,
    and names what ended it: `reached` and `closed` build the two checks.
    """

    def __init__(
        self,
        state: EpisodeState,
        scene: Any,
        target: list[float] | None,
        grids: list[dict[str, Any]],
        episode_id: str = "",
        speed_m_s: float | None = None,
        sample_interval_ms: int = DEFAULT_SAMPLE_INTERVAL_MS,
        max_distance_m: float | None = None,
        forward_m: float | None = None,
        surveyed_only: bool = False,
        route_points: list[list[float]] | None = None,
        final_heading: float | None = None,
        physical_final_leg: bool = False,
        track_areas: bool = True,
        replan: Callable[[], tuple[list[list[float]], float | None] | None] | None = None,
        target_check: TargetCheck | None = None,
        familiar: FamiliarFloor = "full",
    ) -> None:
        metrics.require_actions_left(state)
        self.state = state
        self.scene = scene
        self.grids = grids
        self.episode_id = episode_id
        self.sample_interval_ms = sample_interval_ms
        self.max_distance_m = max_distance_m
        self.tick_ms = sim.WALK_TICK_MS
        self.started_in = state.graph.location
        self.crossings: list[str] = []
        self.pose: dict[str, Any] | None = None
        self.stopped_by = ""
        self.distance_m = 0.0
        self._walked = 0.0
        self.elapsed_ms = 0
        self.captured = False
        self.captures = 0
        self.en_route_ids: list[str] = []
        #: Instance ids the newest route capture rendered.
        self.visible_ids: set[str] = set()
        #: Contact cells the collision that ended this walk added to the evidence.
        self.contacts_added = 0
        self._room = state.graph.location
        self._track_areas = track_areas
        self._sampled_at = 0
        self._captured_at_m = 0.0
        self._turned_since_capture = 0.0
        position = list(state.live.position or [])
        self._started_at = position
        rotation = list(state.live.rotation or [])
        self.floor_index = (
            state.live.floor_index
            if state.live.floor_index is not None
            else sim.floor_for(grids, position[1] if len(position) > 1 else 0.0)
        )
        self._speed = sim.WALK_SPEED_MS if speed_m_s is None else speed_m_s
        self._surveyed_only = surveyed_only
        self._physical_final_leg = physical_final_leg
        self._replan = replan
        self._target_check = target_check
        self._familiar = familiar
        #: Routes `replan` supplied after collisions on the way.
        self.reroutes = 0
        #: Routes `replan` supplied after route captures showed obstacles on the way.
        self.capture_replans = 0
        self._points: list[list[float]] = []
        self._leg_m = 0.0
        self._leg_ms = 0
        self._target = target
        self._final_heading = final_heading
        if forward_m is not None:
            self._route = scene.walk_forward(
                position, rotation, forward_m, grids, self._speed, self.tick_ms,
            )
        else:
            self._follow(position, rotation, target, route_points, final_heading)
        self._ended = False

    def _follow(
        self,
        position: list[float],
        rotation: list[float],
        target: list[float] | None,
        route_points: list[list[float]] | None,
        final_heading: float | None,
    ) -> None:
        """Walk the route from ``position`` as the supplied route, `_route_from`, and publish
        it."""
        if self._surveyed_only and route_points is None and target is not None:
            route_points = session.surveyed_route(
                self.state, self.grids, self.floor_index, list(target),
            )
        self._points = [list(point) for point in route_points or []]
        self._route = self._route_from(position, rotation, target, route_points, final_heading)
        if self.episode_id:
            solved = {"found": bool(route_points), "points": route_points} if route_points is not None else (
                self.scene.path(position, list(target))
                if target is not None
                else {"found": False}
            )
            session.remember_route(
                self.episode_id, solved["points"] if solved["found"] else []
            )

    def _route_from(
        self,
        position: list[float],
        rotation: list[float],
        target: list[float] | None,
        route_points: list[list[float]] | None,
        final_heading: float | None,
    ) -> Iterator[dict[str, Any]]:
        """The pose generator along a route from ``position``: `sim.Scene.act_route`'s discrete
        actions on a record counting `LiveState.actions`, else `sim.Scene.walk_route`. Route
        points ``[position, position]`` turn in place to ``final_heading``."""
        grid = self._grid(self.floor_index)
        surveyed = session.surveyed_floor_cells(self.state, self.floor_index)
        allowed = (
            session.routing_floor_cells(self.state, self.grids, self.floor_index)
            if self._surveyed_only
            else None
        )
        if self.state.live.actions is not None:
            return self.scene.act_route(
                position, rotation, list(target or []), self.grids, allowed,
                route_points=route_points,
                final_heading=final_heading,
                physical_final_leg=self._physical_final_leg,
                observed_cells=surveyed if self._surveyed_only else None,
            )
        return self.scene.walk_route(
            position,
            rotation,
            list(target or []),
            self.grids,
            self._speed,
            self.tick_ms,
            allowed,
            **({"route_points": route_points} if route_points is not None else {}),
            **({"final_heading": final_heading} if final_heading is not None else {}),
            physical_final_leg=self._physical_final_leg,
            observed_cells=surveyed if self._surveyed_only else None,
        )

    def _reroute(self, pose: dict[str, Any], after_capture: bool = False) -> bool:
        """Continue along a fresh `replan` route from ``pose``, where one is allowed.

        A walk reroutes at most `MAX_REROUTES` times after collisions and
        `MAX_CAPTURE_REPLANS` times ``after_capture``, inside `sim.WALK_DISTANCE_CAP_M` and the
        episode's action limit. A caller reroutes only on evidence the fresh route can plan
        around: a collision's contact cells, or a capture's obstacles on the remaining route.
        """
        taken, cap = ((self.capture_replans, MAX_CAPTURE_REPLANS) if after_capture
                      else (self.reroutes, MAX_REROUTES))
        if (
            self._replan is None
            or taken >= cap
            or self.distance_m >= sim.WALK_DISTANCE_CAP_M
            or metrics.actions_left(self.state) <= 0
        ):
            return False
        self.state.live.position = list(pose["position"])
        fresh = self._replan()
        if fresh is None:
            return False
        points, final_heading = fresh
        if after_capture:
            self.capture_replans += 1
        else:
            self.reroutes += 1
        self._leg_m, self._leg_ms = self.distance_m, self.elapsed_ms
        self._target, self._final_heading = points[-1], final_heading
        self._follow(
            list(pose["position"]), list(pose["rotation"]), points[-1], points, final_heading,
        )
        return True

    @property
    def done(self) -> bool:
        """Whether the route is finished, or something stopped it."""
        return self._ended

    def stop(self, reason: str) -> None:
        """End the walk where it stands, and name what ended it."""
        self.stopped_by = self.stopped_by or reason
        if self.episode_id:
            session.remember_route(self.episode_id, [])
        self._ended = True

    def step(self) -> WalkSample | None:
        """Advance one tick, and return the sample where this tick is a sample boundary."""
        self.captured = False
        if self._ended:
            return None
        pose = next(self._route, None)
        if pose is None:
            self.stop("blocked")
            return None
        if int(pose["floor_index"]) != self.floor_index:
            self.stop("floor_boundary")
            return None
        pose = {
            **pose,
            "distance_m": self._leg_m + float(pose["distance_m"]),
            "elapsed_ms": self._leg_ms + int(pose["elapsed_ms"]),
        }
        previous_distance = self.distance_m
        self.pose = pose
        self.distance_m = pose["distance_m"]
        self.elapsed_ms = pose["elapsed_ms"]
        if self.distance_m - previous_distance > PROGRESS_TOLERANCE_M:
            self._turned_since_capture = 0.0
        else:
            self._turned_since_capture += float(pose.get("turned_rad", 0.0))
        terminal = bool(pose["stopped_by"])
        contacts = 0
        if terminal and pose.get("contact"):
            contacts = session.record_contact(
                self.state, self._grid(self.floor_index), self.floor_index,
                list(pose["position"]), list(pose["contact"]),
            )
            if pose["stopped_by"] == "blocked" and contacts and self._reroute(pose):
                pose = {**pose, "stopped_by": "", "remaining_m": 0.0}
                terminal = False
        if terminal:
            self.stop(pose["stopped_by"])
            self.contacts_added = contacts
            if (
                pose["stopped_by"] == "survey_boundary"
                and _apart(self._started_at, pose["position"])
                > PROGRESS_TOLERANCE_M
            ):
                self.state.live.observation_required = True
        elif self.max_distance_m is not None and self.distance_m >= self.max_distance_m:
            self.stop("segment_limit")
            terminal = True
        here = (
            session.area_at(self.state, self.floor_index, pose["position"])
            if self._track_areas else ""
        )
        due = self.elapsed_ms - self._sampled_at >= self.sample_interval_ms
        due = due or bool(here and here != self._room)
        grid = self._grid(self.floor_index)
        turned = self._turned_since_capture >= math.radians(sim_package.TURN_CAPTURE_DEGREES)
        scheduled = not terminal and (
            self.distance_m - self._captured_at_m >= mapping.SURVEY_GAP_M or turned
        )
        teleported = (scheduled or due or turned) and self._on_familiar_floor(
            pose["position"], grid
        )
        turn_capture_due = not teleported and turned
        capture_due = scheduled and not teleported
        ahead = self._cells_ahead(pose["position"], grid) if capture_due else set()
        known = session.known_obstacles(self.state, grid, self.floor_index) if ahead else set()
        self._publish(pose, capture=capture_due)
        if not terminal and metrics.actions_left(self.state) <= 0:
            self.stop("action_limit")
            terminal = True
        early = (
            self._target_check()
            if (capture_due or teleported and due)
            and self._target_check is not None and not self.stopped_by else None
        )
        if early is not None:
            reason, heading = early
            self.stopped_by = reason
            if heading is None:
                self.stop(reason)
                terminal = True
            else:
                self._leg_m, self._leg_ms = self.distance_m, self.elapsed_ms
                here = list(pose["position"])
                self._route = self._route_from(
                    here, list(pose["rotation"]), here, [here, here], heading,
                )
        elif ahead and (
            session.known_obstacles(self.state, grid, self.floor_index) - known
        ) & ahead:
            self._reroute(pose, after_capture=True)
        if capture_due:
            self._captured_at_m = self.distance_m
            self._turned_since_capture = 0.0
            self.state.live.metres_since_look = 0.0
            self.captured = True
            self.captures += 1
        if not (due or terminal or turn_capture_due):
            return None
        self._sampled_at = self.elapsed_ms
        return self._record(pose, terminal)

    def run(self) -> None:
        """Consume the walk to its end, with no pacing.

        `explore` runs a walk inside one step, and the poses reach a page from the process
        rather than from the record.
        """
        while not self._ended:
            self.step()

    def _cells_ahead(self, position: list[float], grid: dict[str, Any]) -> set[int]:
        """Cells the supplied route crosses past its point nearest ``position``.

        Empty without a supplied route or a `replan` to take a fresh one.
        """
        if self._replan is None or len(self._points) < 2 or not grid:
            return set()
        width, height = int(grid["gw"]), int(grid["gh"])
        legs = self._legs_ahead(position)
        return {
            row * width + col
            for start, end in zip(legs, legs[1:])
            for row, col in floor_paths.segment_cells(start, end, grid)
            if 0 <= row < height and 0 <= col < width
        }

    def _legs_ahead(self, position: list[float]) -> list[list[float]]:
        """``position`` and the supplied route's points past its point nearest it: the route the
        capture checks, `_cells_ahead` and `_on_familiar_floor`, read."""
        if len(self._points) < 2:
            return [list(position)]
        nearest = min(range(len(self._points)), key=lambda index: (
            math.dist(self._points[index][::2], position[::2]), -index,
        ))
        return [list(position), *self._points[nearest + 1:]]

    def _on_familiar_floor(self, position: list[float], grid: dict[str, Any]) -> bool:
        """Whether ``familiar`` is not ``full`` and every cell the route crosses within
        `mapping.SURVEY_GAP_M` of ``position`` is on `session.surveyed_floor_cells`, searched
        for every word of `LiveState.vocabulary` (`LiveEvidence.vocabulary_cells`).

        Without a supplied route, the cell under ``position`` alone decides.
        """
        if self._familiar == "full" or not grid:
            return False
        floor = self.state.live.evidence.floor_cells.get(self.floor_index, set())
        blocked = self.state.live.evidence.nav_wall_cells.get(self.floor_index, set())
        width, left = int(grid["gw"]), mapping.SURVEY_GAP_M
        cells = {session.cell_of(grid, position[0], position[2])}
        legs = self._legs_ahead(position)
        for start, end in zip(legs, legs[1:]):
            length = math.dist(start[::2], end[::2])
            if length > left:
                end = [a + (b - a) * left / length for a, b in zip(start, end)]
            cells.update(
                row * width + col for row, col in floor_paths.segment_cells(start, end, grid)
            )
            left -= length
            if left <= 0:
                break
        words = len(self.state.live.vocabulary)
        searched = self.state.live.evidence.vocabulary_cells.get(self.floor_index, {})
        return all(
            cell in floor and cell not in blocked and searched.get(cell, 0) >= words
            for cell in cells
        )

    def _grid(self, floor_index: int) -> dict[str, Any]:
        """The materialized grid for one floor, clamped to the floors the house has."""
        return self.grids[max(0, min(floor_index, len(self.grids) - 1))] if self.grids else {}

    def _publish(self, pose: dict[str, Any], capture: bool = False) -> None:
        """Publish the pose and fold an explicitly requested capture.

        A pose carrying a Habitat ``action`` adds it to `LiveState.actions`.
        """
        if pose.get("action"):
            self.state.live.acted()
        self.state.live.turned(sim_package.yaw_between(self.state.live.rotation, pose["rotation"]))
        self.state.live.position = list(pose["position"])
        self.state.live.rotation = list(pose["rotation"])
        self.state.graph.walked(float(pose["distance_m"]) - self._walked)
        self._walked = float(pose["distance_m"])
        floor_index = int(pose["floor_index"])
        if capture:
            self._capture(pose["position"], pose["rotation"], floor_index)
        if self.episode_id:
            session.remember_pose(
                self.episode_id,
                session.LivePose(
                    position=list(pose["position"]),
                    rotation=list(pose["rotation"]),
                    heading=pose["heading"],
                    floor_index=floor_index,
                    room=self._room,
                    distance_m=pose["distance_m"],
                    remaining_m=pose["remaining_m"],
                    walking=not self._ended,
                ),
            )

    def _capture(self, position: list[float], rotation: list[float], floor_index: int) -> None:
        """Fold a level route capture into map evidence for the terminal topology rebuild.

        A capture a detector reads keeps the colour frame the detector saw, so `reveal` can
        show an object only a walk saw.
        """
        grid = self._grid(floor_index)
        self.visible_ids = set()
        detect = session.detector(self.episode_id, self.state)
        capture, frames = self.scene.capture(position, rotation, grid, floor_index, detect)
        session.absorb(
            self.episode_id, self.state, capture, grid,
            rebuild_topology=False,
        )
        visible = session.visible_instance_ids(self.state, capture)
        if self._track_areas:
            episode_moves.reveal(self.state, visible, self.state.graph.location)
        self.en_route_ids.extend(visible)
        self.visible_ids.update(visible)
        # Route captures open the map like a look, so replay reads both views.
        if self.episode_id:
            visual_memory.keep(
                episode_state.episode_dir(self.episode_id),
                self.state.live.captures,
                capture,
                self.state,
                grid,
                frames,
            )

    def _record(self, pose: dict[str, Any], terminal: bool) -> WalkSample:
        """Write one sample into the record, and report it.

        The trail takes a point every `TRAIL_STEP_M`. A sample in another area enters it and
        marks the frontier it came through as walked, so a walk across several rooms records
        every crossing. The areas come from the episode's own survey, so a crossing is a walk
        between two rooms it segmented rather than between two regions the house annotates.

        ``crossings`` holds each area entered in order, an area entered twice appearing twice.
        The replay uses these crossings to draw the route.
        """
        floor_index = int(pose["floor_index"])
        here = (
            session.area_at(self.state, floor_index, pose["position"])
            if self._track_areas else ""
        )
        trail = self.state.live.pose_history
        if not trail or _apart(trail[-1], pose["position"]) >= TRAIL_STEP_M or terminal:
            trail.append(list(pose["position"]))
        if here and here != self._room:
            if self._room:
                session.walked_frontier(
                    self.state, self._room, pose["position"], leads_to=here
                )
                episode_moves.enter_room(self.state, here)
                self.crossings.append(here)
            else:
                episode_moves.stand_in(self.state, here)
            self._room = here
        return WalkSample(
            pose=types.Pose(
                position=pose["position"],
                rotation=pose["rotation"],
                heading=pose["heading"],
                floor_index=floor_index,
            ),
            room=here,
            distance_m=pose["distance_m"],
            remaining_m=pose["remaining_m"],
            elapsed_ms=pose["elapsed_ms"],
            terminal=terminal,
        )


def reach_m(state: EpisodeState) -> float:
    """How near its object a walk may end early: `benchmarks.SUCCESS_RADIUS_M`, or, in a chain
    its benchmark scores at goal view points, `benchmarks.APPROACH_CELLS_M`, the distance
    the walk's planned stop keeps."""
    return benchmarks.APPROACH_CELLS_M if state.benchmark_episode is not None else benchmarks.SUCCESS_RADIUS_M


def reached(state: EpisodeState, instance: LiveInstance) -> TargetCheck:
    """End a walk at ``target_reached`` once ``instance`` stands within `reach_m` of the body
    with a clear line to it, turning to face it."""
    radius = reach_m(state)

    def check() -> tuple[str, float | None] | None:
        position = list(state.live.position or [])
        if len(position) != 3 or len(instance.position) != 3:
            return None
        distance = benchmarks.object_distance(
            position, instance.position, instance.aabb_min, instance.aabb_max,
        )
        if not distance <= radius or not queries.in_sight(
            state, instance, position,
        ):
            return None
        return "target_reached", nav.instance_heading(state, instance.node_id, position)

    return check


def closed(state: EpisodeState, grid: dict[str, Any], way_out: Frontier) -> TargetCheck:
    """End a walk at ``target_closed`` where it stands once no cell of ``opening`` borders
    unsurveyed space, by the walk's own evidence; areas and frontiers rebuild after it."""
    cells = set(way_out.cells)
    floor = way_out.floor_index

    def check() -> tuple[str, float | None] | None:
        nav_walls = set(state.live.evidence.nav_wall_cells.get(floor, set()))
        surveyed = (
            set(state.live.evidence.floor_cells.get(floor, set()))
            | set(state.live.evidence.free_cells.get(floor, set()))
            | set(state.live.evidence.wall_cells.get(floor, set()))
            | nav_walls
        )
        if frontier.frontier_cells(grid, cells, surveyed, nav_walls):
            return None
        return "target_closed", None

    return check


def _apart(one: list[float], other: list[float]) -> float:
    """Metres between two world points in the XZ plane."""
    if len(one) < 3 or len(other) < 3:
        return 0.0
    return ((one[0] - other[0]) ** 2 + (one[2] - other[2]) ** 2) ** 0.5

"""Drive habitat-sim: the one module in this package that imports it.

Everything crossing this module's boundary is a plain value or a pydantic model, so no
`habitat_sim` object reaches `agent.episode` or an action handler. `require` reports an
absent install as `FAILED_PRECONDITION` carrying the command that provides it, the same shape
`agent.actions.play_episode` reports an absent provider SDK with.

`Scene` holds one open `Simulator` and the lookup tables derived from its semantic scene.
Opening one measures 1.9 s on an M5 Max, so `agent.sim.session` keeps one alive
across calls.

## The camera rig

The rig keeps Habitat's default body parameters and sensor mount, with 640x480 RGB-D sensors
and the configured horizontal field of view. A pathfinder-sampled position is the agent's own
ground-contact point, so the sensors carry Habitat's offset. Habitat actions execute body
turns and forward motion with per-tick actuation amounts; `walk_route` supplies their surveyed
route.

## Confirmed behaviour of the semantic scene

**`SemanticObject.aabb` is inflated to include the world origin, and `obb` is not.** Every
object's `aabb` straddles x=0, y=0 and z=0: a ceiling slab a few centimetres thick near the
top of a storey reads from the floor up to the slab in `aabb`, where `obb.center`/`obb.sizes`
give the slab itself. Median box volume read from `aabb` is hundreds of times that read from
`obb`. `obb.to_aabb()` reads the same inflated field, so it is no way out.
Every `obb.rotation` in the scenes read is the identity, so `obb.center` and `obb.sizes` describe
an axis-aligned box directly. `Scene.regions` reads `obb`.

`SemanticObject.aabb.center()` and `.size()` are methods. Read without the call they return a
bound method rather than raising. `obb.center` and `obb.sizes` are properties.

A `Simulator` with no sensor attached returns an all-zero AABB for every object: the render
mesh, and the semantic bounds derived from it, load when something needs the renderer. A
materialize pass that never calls `get_sensor_observations` still needs one attached
`CameraSensorSpec` for the bounds to exist.
"""

from __future__ import annotations

import io
import math
import random
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, NamedTuple
from collections.abc import Callable, Iterator

import a11
from a11 import status as a11_status
import numpy as np
from filelock import FileLock

from agent import state
from agent.sim import world
from agent import benchmarks, sim as sim_package
from agent.mapping import floor_paths, object_category, projection
from agent.sim import assets, backface

#: What to run to get habitat-sim, quoted back by `require`.
INSTALL_HINT = (
    "habitat-sim is not installed. Install the habitat-sim and magnum wheels as the"
    " README's Install section shows."
)


#: Metres the depth view's greyscale spans, the sensor's own range. Past this a pixel is
#: drawn at the scale's floor.
DEPTH_RANGE_M = 5.0

#: Metres one walk covers before it gives up.
WALK_DISTANCE_CAP_M = 125.0

#: Maximum numerical shortfall tolerated when the navmesh resolves a movement tick.
NAVMESH_STEP_EPS_M = 1e-3

#: Collisions one discrete walk turns away from before a collision ends it blocked.
ROUTE_RECOVERIES = 3

#: Radians per second the view swings onto the direction of travel.
ROUTE_TURN_RATE_RAD_S = 5.0

#: Longest allowed-floor segment used to remove grid-scale route turns.
ROUTE_SHORTCUT_M = 1.0

#: Milliseconds of walk one `Scene.walk_route` pose stands for.
WALK_TICK_MS = 40

#: Re-exported from `agent.sim`, which holds every number the base install reads.
WALK_SPEED_MS = sim_package.WALK_SPEED_MS
VIEW_RADIUS_M = sim_package.VIEW_RADIUS_M
MAP_VOXEL_M = sim_package.MAP_VOXEL_M

#: Vertical clearance habitat's own top-down rasteriser allows above a floor height.
TOPDOWN_EPS_M = 0.6

#: Largest distance `Scene.place_at` moves a given start onto the navmesh.
START_SNAP_M = 0.25

#: How floor heights are read out of the navmesh: sample this many navigable points across its
#: islands, each island's share in proportion to its area, and bin their heights this wide. A
#: storey without a walkable route to another is an island of its own, so sampling the largest
#: island alone misses it.
#: A house's navmesh spans every storey at once, so its lowest y bound names the ground floor
#: alone. The sampling is seeded, so re-materializing a scene reads the
#: same heights.
FLOOR_SAMPLES = 20_000
FLOOR_SAMPLE_SEED = 0
FLOOR_BIN_M = 0.1

#: A bin joins the storey being accumulated while it holds this many samples, and a gap this
#: many empty bins wide starts a new one.
FLOOR_DENSE_SAMPLES = 200
FLOOR_GAP_BINS = 3

#: What survives clustering. A storey holds this share of every navigable sample, and two
#: surfaces closer than this are one storey. Both guard against a staircase being read as
#: storeys: a split-level floor clusters at two heights a few decimetres apart, which the
#: separation folds into one, and a stairwell's treads form sparse clusters between its
#: landings, which the share threshold drops.
FLOOR_MIN_SHARE = 0.05
FLOOR_MIN_SEPARATION_M = 1.5

#: The class order a capture's votes index into. Structural first, then the functional buckets
#: `agent.mapping.object_category` assigns.
SEMANTIC_CLASSES = ("wall", "floor", *object_category.OBJECT_CATEGORIES)
CLASS_INDEX = {name: i for i, name in enumerate(SEMANTIC_CLASSES)}


#: Where each scene's navmesh baked for the body is kept, one file per scene and body.
NAVMESH_DIR = state.DATA_ROOT / "navmesh"


def body_navmesh_path(scene_id: str, body: str = sim_package.DEFAULT_BODY) -> Path:
    """The file holding ``scene_id``'s navmesh baked for ``body``, named for its settings.

    A HM3D scene ships a navmesh baked for habitat-sim's default agent, 0.10 m by 1.5 m. An
    episode moves with a `agent.sim.BODIES` entry, so every movement, placement, route and
    walkability raster reads a navmesh `bake_navmesh` builds for that body. The name carries
    the body's radius and height, and its climb and cell height where they differ from
    habitat-sim's 0.20 m defaults.
    """
    size = sim_package.BODIES[body]
    settings = "".join(
        f".{name}{value:g}"
        for name, value in (("climb", size.max_climb_m), ("cell", size.cell_height_m))
        if value != 0.20
    )
    return NAVMESH_DIR / (
        f"{scene_id}.radius{size.radius_m:g}.height{size.height_m:g}{settings}.navmesh"
    )


def bake_navmesh(simulator: Any, scene_id: str, body: str = sim_package.DEFAULT_BODY) -> Path:
    """Bake ``scene_id``'s navmesh for ``body`` with ``simulator``, the scene loaded, and keep it.

    The body sets the radius, height, climb and cell height; the rest stay at habitat-sim's
    defaults, a 0.05 m cell and a 45 degree slope. Concurrent processes share one bake through
    a file lock.

    Raises:
        StatusException: ``DATA_LOSS`` where habitat-sim builds no navmesh for the scene.
    """
    import habitat_sim  # noqa: PLC0415 -- gated by require

    path = body_navmesh_path(scene_id, body)
    size = sim_package.BODIES[body]
    path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(path.with_suffix(".lock")):
        if path.exists():
            return path
        settings = habitat_sim.NavMeshSettings()
        settings.set_defaults()
        settings.agent_radius = size.radius_m
        settings.agent_height = size.height_m
        settings.agent_max_climb = size.max_climb_m
        settings.cell_height = size.cell_height_m
        if not simulator.recompute_navmesh(simulator.pathfinder, settings):
            raise a11.Status(
                code=a11.StatusCode.DATA_LOSS,
                message=f"habitat-sim baked no navmesh for {scene_id}",
            ).to_exception()
        partial = path.with_suffix(".navmesh.part")
        simulator.pathfinder.save_nav_mesh(str(partial))
        partial.replace(path)
    return path


def available() -> bool:
    """Whether habitat-sim can be imported here."""
    try:
        import habitat_sim  # noqa: F401, PLC0415 -- imported only to test the import
    except Exception:  # noqa: BLE001 -- a broken install answers the same as an absent one
        return False
    return True


def require() -> Any:
    """The habitat-sim module, raising unless it is importable.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` carrying `INSTALL_HINT`.
    """
    try:
        import habitat_sim  # noqa: PLC0415 -- the optional simulator
    except Exception as exc:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION, message=INSTALL_HINT
        ).to_exception() from exc
    return habitat_sim


class Detections(NamedTuple):
    """The objects a detector found in one capture.

    ``ids`` holds one object id per pixel, 0 where no object; ``categories`` names each id's raw
    HM3D category; an object's node id is ``prefix`` followed by its id. A category in
    ``added``, a word the playing model named with `detect` (`LiveState.detected`), takes the
    `object_category.ADDED_WORD` class. ``labels`` gives each id every class its merged
    detections gave it, most frequent first.
    """

    ids: Any
    categories: dict[int, str]
    prefix: str
    added: frozenset[str] = frozenset()
    labels: dict[int, list[str]] = {}


#: A detector `Scene.capture` reads objects through: colour (H x W x 3), depth (H x W metres),
#: the depth sensor's 4 x 4 world pose, and the body position.
Detect = Callable[[Any, Any, Any, list[float]], Detections]


def semantic_class(raw: str) -> str:
    """One of `SEMANTIC_CLASSES` for a detector category, or ``""`` to drop it.

    `object_category.SCANNET200_TO_CATEGORY` names the class; any other name is an other object.

    Floor support and obstruction come from measured geometry, independently of this semantic
    class. Ceiling and the unlabelled background drop before palette classification because
    overhead geometry projected top-down would cover the room's floor.
    """
    if not raw or world.surface_kind(raw) == "ceiling":
        return ""
    return object_category.SCANNET200_TO_CATEGORY.get(
        raw.strip().lower().replace("_", " "), object_category.OTHER_OBJECT
    )


def _quaternion_matrix(coeffs: list[float]) -> Any:
    """Rotation matrix for a quaternion in ``[x, y, z, w]`` order.

    Written out here: `agent.sim`'s own dependencies stop at numpy, and habitat-sim's
    quaternion helpers return its own type.
    """
    x, y, z, w = (float(c) for c in coeffs)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


class Scene:
    """One open habitat-sim scene, and the tables derived from its semantic annotation.

    Constructed through `open_scene`, which `agent.sim.session` calls. `close` releases
    the simulator. ``rig_name`` names the `agent.sim.CAMERA_RIGS` entry its sensors
    are built from. The stage renders from `backface.patched_paths`, so a hole in the scan draws
    a white back face.
    """

    def __init__(
        self, dataset: str, house: str, with_depth: bool = True, scene_id: str | None = None,
        rig_name: str = sim_package.DEFAULT_CAMERA_RIG,
        body_name: str = sim_package.DEFAULT_BODY,
    ) -> None:
        habitat_sim = require()

        self.dataset = dataset
        self.house = house
        self.rig_name = rig_name
        self.rig = sim_package.CAMERA_RIGS[rig_name]
        self.body_name = body_name
        body = sim_package.BODIES[body_name]
        scene_id = scene_id or world.scene_id(dataset, house)
        paths = backface.patched_paths(scene_id)
        config = habitat_sim.SimulatorConfiguration()
        config.scene_id = paths["glb"]
        config.scene_dataset_config_file = paths["scene_dataset_config"]
        config.enable_physics = False
        config.allow_sliding = False
        specs = [
            self._camera_spec("color", habitat_sim.SensorType.COLOR, self.rig),
        ]
        if with_depth:
            specs.append(self._camera_spec("depth", habitat_sim.SensorType.DEPTH, self.rig))
        agent_config = habitat_sim.AgentConfiguration(
            height=body.height_m, radius=body.radius_m,
        )
        agent_config.sensor_specifications = specs
        agent_config.action_space.update({
            "look_up": habitat_sim.ActionSpec(
                "look_up", habitat_sim.ActuationSpec(
                    amount=sim_package.LOOK_PITCH_DEGREES,
                    constraint=sim_package.LOOK_PITCH_DEGREES,
                ),
            ),
            "look_down": habitat_sim.ActionSpec(
                "look_down", habitat_sim.ActuationSpec(
                    amount=sim_package.LOOK_PITCH_DEGREES,
                    constraint=sim_package.LOOK_PITCH_DEGREES,
                ),
            ),
        })
        self.sim = habitat_sim.Simulator(habitat_sim.Configuration(config, [agent_config]))
        navmesh = body_navmesh_path(scene_id, body_name)
        if not navmesh.exists():
            bake_navmesh(self.sim, scene_id, body_name)
        self.sim.pathfinder.load_nav_mesh(str(navmesh))
        self._habitat = habitat_sim

    @staticmethod
    def _camera_spec(uuid: str, sensor_type: Any, rig: sim_package.CameraRig) -> Any:
        import habitat_sim  # noqa: PLC0415

        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = uuid
        spec.sensor_type = sensor_type
        spec.resolution = list(rig.resolution)
        spec.position = [0.0, rig.height_m, 0.0]
        spec.hfov = rig.hfov_deg
        spec.orientation = [-math.radians(rig.tilt_down_deg), 0.0, 0.0]
        return spec

    @cached_property
    def node_id_by_id(self) -> dict[int, str]:
        """The materialized node id of every instance, walked from the semantic scene once.

        Goal binding reads the table; play reads no annotation through it.
        """
        table: dict[int, str] = {}
        for region in self.sim.semantic_scene.regions:
            region_id = region.id.lstrip("_")
            for obj in region.objects:
                if obj is None:
                    continue
                raw = (obj.category.name() or "").strip().lower()
                if region_id == "-1":
                    continue  # habitat's unassigned catch-all, not a real room
                table[obj.semantic_id] = node_id_for(region_id, raw, obj.semantic_id)
        return table

    def regions(self) -> dict[str, list[dict[str, Any]]]:
        """Every real region's objects, keyed by habitat's own region id.

        A region id carries a leading underscore in the semantic scene and is stripped here, so
        ``_4`` reads ``4`` and `node_id_for` composes ``obj_4_<id>`` from it. Region ``-1`` is
        habitat's unassigned catch-all and is left out.

        Each object carries ``object_id`` as the semantic id in text, its raw ``category``, and
        the ``center`` and ``size`` of its bounds. Both come off ``obb``, which is the only
        source of real bounds here: this module's docstring records what ``aabb`` reads instead.
        A size is taken absolute, since a degenerate instance can report a negative extent.
        Bounds are all zeros until the render mesh loads, which the attached `CameraSensorSpec`
        forces, so this reads them without any capture.
        """
        out: dict[str, list[dict[str, Any]]] = {}
        for region in self.sim.semantic_scene.regions:
            region_id = region.id.lstrip("_")
            if region_id == "-1":
                continue
            found = []
            for obj in region.objects:
                if obj is None:
                    continue
                found.append({
                    "object_id": str(obj.semantic_id),
                    "category": (obj.category.name() or "unknown").strip().lower(),
                    "center": [float(v) for v in obj.obb.center],
                    "size": [abs(float(v)) for v in obj.obb.sizes],
                })
            out[region_id] = found
        return out

    # ── pose ──

    def _restore(self, position: list[float], rotation: list[float] | None) -> Any:
        import habitat_sim.utils.common as utils  # noqa: PLC0415

        agent = self.sim.get_agent(0)
        agent_state = agent.get_state()
        agent_state.position = np.array(position, dtype=np.float32)
        if rotation is not None:
            agent_state.rotation = utils.quat_from_coeffs(rotation)
        agent.set_state(agent_state)
        return agent

    def _pose(self, agent: Any) -> tuple[list[float], list[float]]:
        import habitat_sim.utils.common as utils  # noqa: PLC0415

        agent_state = agent.get_state()
        return (
            [float(v) for v in agent_state.position],
            [float(v) for v in utils.quat_to_coeffs(agent_state.rotation)],
        )

    # ── the four things an episode does ──

    def place_start(self, seed: int, floor_index: int | None = None) -> dict[str, Any]:
        """A navigable start pose for ``seed``, on the floor it names or the one the seed picks.

        Position and heading depend on the seed, independently of the previous agent pose.
        Positions lie on Habitat's principal navmesh island and within the selected floor
        raster's `TOPDOWN_EPS_M` height tolerance. The navmesh already accounts for the agent
        body, so placement adds no second obstacle-clearance constraint.

        The navmesh answers a point anywhere in the house, which draws each floor in proportion
        to its navigable area. Given no ``floor_index``, the seed picks the floor first and the
        sampling is confined to it, so each floor of a house answers about the same share of
        seeds. `_seeded_floors` orders the rest behind it, and a floor the sampling budget turns
        up no point on hands the seed to the next one.
        """
        self.sim.pathfinder.seed(seed)
        grids = world.live_map_grids(self.dataset, self.house, self.body_name)
        point: list[float] = []
        floors = (
            (_seeded_floors(seed, len(grids)) or [None])
            if floor_index is None else [floor_index]
        )
        for floor in floors:
            for _ in range(10_000):
                sampled = [
                    float(v) for v in self.sim.pathfinder.get_random_navigable_point(
                        max_tries=10, island_index=0
                    )
                ]
                if floor is not None and (
                    floor_for(grids, sampled[1]) != floor
                    or abs(sampled[1] - float(grids[floor]["floor_y"])) > TOPDOWN_EPS_M
                ):
                    continue
                point = sampled
                break
            if point:
                break
        if not point:
            named = "any floor" if floor_index is None else f"floor {floor_index}"
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message=f"the navmesh provides no start point on {named}",
            ).to_exception()
        heading = random.Random(seed).uniform(-math.pi, math.pi)
        position, rotation = self._pose(
            self._restore(point, sim_package.coeffs_of(heading))
        )
        return {
            "position": position,
            "rotation": rotation,
        }

    def place_at(self, position: list[float], rotation: list[float]) -> dict[str, Any]:
        """The given start pose, snapped to the navmesh as `place_start` answers a seeded one.

        Raises:
            StatusException: ``INVALID_ARGUMENT`` where the navmesh has no standable ground
                within `START_SNAP_M` of ``position``.
        """
        snapped = self.snap(position)
        if not self.navigable(snapped) or math.dist(snapped, position) > START_SNAP_M:
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT,
                message=f"no navigable start within {START_SNAP_M} m of {position}",
            ).to_exception()
        grids = world.live_map_grids(self.dataset, self.house, self.body_name)
        position, rotation = self._pose(self._restore(snapped, rotation))
        return {
            "position": position,
            "rotation": rotation,
        }

    def _act(self, agent: Any, name: str, amount: float) -> bool:
        """Run one configured Habitat action with this call's actuation amount."""
        action = agent.agent_config.action_space[name]
        action.actuation.amount = float(amount)
        return bool(agent.act(name))

    def rotate(
        self, position: list[float], rotation: list[float], degrees: float
    ) -> dict[str, Any]:
        """Turn the body with Habitat's native left or right action."""
        agent = self._restore(position, rotation or None)
        if degrees:
            action = "turn_left" if degrees > 0 else "turn_right"
            self._act(agent, action, abs(float(degrees)))
        turned_position, turned_rotation = self._pose(agent)
        return {
            "position": turned_position,
            "rotation": turned_rotation,
            "heading": sim_package.heading_of(turned_rotation) or 0.0,
        }

    def walk_route(
        self,
        position: list[float],
        rotation: list[float],
        target: list[float],
        grids: list[dict[str, Any]] | None = None,
        speed_m_s: float = WALK_SPEED_MS,
        tick_ms: int = WALK_TICK_MS,
        allowed_cells: set[int] | None = None,
        route_points: list[list[float]] | None = None,
        final_heading: float | None = None,
        physical_final_leg: bool = False,
        observed_cells: set[int] | None = None,
    ) -> "Iterator[dict[str, Any]]":
        """Follow the navmesh route to ``target``, and give one pose per tick.

        The supplied floor-grid route is solved one time. `path` snaps both ends, so a target
        beside the mesh routes to the nearest standable ground. Each tick either turns the body in
        place toward the next leg at not more than `ROUTE_TURN_RATE_RAD_S`, or moves
        ``speed_m_s * tick_ms / 1000`` metres along that leg. The body stays on the solved
        line, so the route needs no second solve. ``final_heading`` adds an in-place turn
        after the destination is reached.

        ``allowed_cells`` limits every advance to the caller's candidate floor cells. Unknown cells
        may be candidates; Habitat stops the walk when hidden geometry blocks physical motion.
        ``physical_final_leg`` lets an explicit final leg leave those cells so Habitat decides
        where an occupied target stops the body.

        Between two consecutive route points the body follows the navmesh's own shortest path
        where every leg of it stays on ``observed_cells``, the floor the survey has seen;
        elsewhere it keeps the straight leg, so geometry an unsurveyed cell hides stops the walk
        as ``blocked``. A grid route's straight leg can clip the navmesh boundary between two
        surveyed cell centres, which the navmesh's path goes around.

        Each advance uses ``PathFinder.try_step_no_sliding``. The navmesh keeps the height
        correct on ramps and stairs, and a collision stops the walk at the partial pose Habitat
        returns instead of sliding the body along the obstruction.

        Each pose carries the position, the rotation, the heading, the floor its height falls
        on, the metres walked, the metres left, the milliseconds walked, and ``stopped_by``.
        ``stopped_by`` is ``""`` during the walk, ``arrived`` at the end of the route,
        ``survey_boundary`` at the end of the candidate floor, ``blocked`` where the mesh
        connects the two ends through no route or a collision shortens a tick, and ``capped``
        after `WALK_DISTANCE_CAP_M`. The generator stops after
        the pose that carries a ``stopped_by``.
        """
        agent = self._restore(position, rotation)
        start, held = self._pose(agent)
        heading = sim_package.heading_of(held) or 0.0
        legs, mask = self._route_legs(
            start, target, grids, allowed_cells, route_points, observed_cells,
        )
        if not legs and not route_points:
            yield self._route_pose(agent, grids, heading, 0.0, 0.0, 0, "blocked")
            return
        here = list(start)
        dt = tick_ms / 1000.0
        walked, elapsed_ms = 0.0, 0
        while True:
            while legs and math.dist(
                (here[0], here[2]), (legs[0][0], legs[0][2])
            ) <= NAVMESH_STEP_EPS_M:
                here = list(legs.pop(0))
            if not legs:
                if final_heading is not None:
                    offset = _wrap(final_heading - heading)
                    if abs(offset) > 1e-6:
                        elapsed_ms += tick_ms
                        cap = ROUTE_TURN_RATE_RAD_S * dt
                        turned = max(-cap, min(cap, offset))
                        action = "turn_left" if turned > 0 else "turn_right"
                        self._act(agent, action, math.degrees(abs(turned)))
                        here, held = self._pose(agent)
                        heading = sim_package.heading_of(held) or 0.0
                        stopped = (
                            "arrived"
                            if abs(_wrap(final_heading - heading)) <= 1e-6
                            else ""
                        )
                        yield self._route_pose(
                            agent, grids, heading, walked, 0.0, elapsed_ms, stopped,
                            abs(turned),
                        )
                        if stopped:
                            return
                        continue
                yield self._route_pose(
                    agent, grids, heading, walked, 0.0, elapsed_ms, "arrived"
                )
                return
            wanted_heading = math.atan2(
                legs[0][0] - here[0], legs[0][2] - here[2]
            )
            offset = _wrap(wanted_heading - heading)
            if abs(offset) > 1e-6:
                elapsed_ms += tick_ms
                cap = ROUTE_TURN_RATE_RAD_S * dt
                turned = max(-cap, min(cap, offset))
                action = "turn_left" if turned > 0 else "turn_right"
                self._act(agent, action, math.degrees(abs(turned)))
                here, held = self._pose(agent)
                heading = sim_package.heading_of(held) or 0.0
                yield self._route_pose(
                    agent,
                    grids,
                    heading,
                    walked,
                    _route_length(here, legs),
                    elapsed_ms,
                    "",
                    abs(turned),
                )
                continue
            budget = speed_m_s * dt
            blocked = False
            gap = math.dist((here[0], here[2]), (legs[0][0], legs[0][2]))
            requested = min(budget, gap)
            share = requested / gap
            wanted = [
                here[0] + (legs[0][0] - here[0]) * share,
                here[1] + (legs[0][1] - here[1]) * share,
                here[2] + (legs[0][2] - here[2]) * share,
            ]
            final_leg_is_physical = physical_final_leg and len(legs) == 1
            if (
                mask is not None
                and not final_leg_is_physical
                and not floor_paths.segment_is_allowed(
                    here,
                    wanted,
                    (grids or [])[floor_for(grids or [], here[1])],
                    mask,
                )
            ):
                yield self._route_pose(
                    agent,
                    grids,
                    heading,
                    walked,
                    _route_length(here, legs),
                    elapsed_ms,
                    "survey_boundary",
                )
                return
            moved, covered, blocked = self._navmesh_step(here, wanted)
            here = moved
            walked += covered
            elapsed_ms += tick_ms
            self._restore(here, sim_package.coeffs_of(heading))
            left = _route_length(here, legs)
            if blocked:
                pose = self._route_pose(
                    agent, grids, heading, walked, left, elapsed_ms, "blocked"
                )
                pose["contact"] = [float(value) for value in wanted]
                yield pose
                return
            if walked >= WALK_DISTANCE_CAP_M:
                yield self._route_pose(agent, grids, heading, walked, left, elapsed_ms, "capped")
                return
            yield self._route_pose(agent, grids, heading, walked, left, elapsed_ms, "")

    def _route_legs(
        self,
        start: list[float],
        target: list[float],
        grids: list[dict[str, Any]] | None,
        allowed_cells: set[int] | None,
        route_points: list[list[float]] | None,
        observed_cells: set[int] | None,
    ) -> tuple[list[list[float]], set[int] | None]:
        """The route points past ``start`` and the cells every advance stays on, None for
        none, as `walk_route` describes both."""
        solved = (self.path(start, list(target)) if route_points is None
                  else {"found": bool(route_points), "points": route_points})
        points = [list(point) for point in solved["points"]] if solved["found"] else []
        mask = allowed_cells | (observed_cells or set()) if allowed_cells is not None else None
        if points and mask is not None and grids:
            grid = grids[floor_for(grids, start[1])]
            points = floor_paths.navmesh_legs(
                floor_paths.shortcut_route(points, grid, allowed_cells, ROUTE_SHORTCUT_M),
                grid, observed_cells or set(), self._path_points,
            )
        return points[1:], mask

    def act_route(
        self,
        position: list[float],
        rotation: list[float],
        target: list[float],
        grids: list[dict[str, Any]] | None = None,
        allowed_cells: set[int] | None = None,
        route_points: list[list[float]] | None = None,
        final_heading: float | None = None,
        physical_final_leg: bool = False,
        observed_cells: set[int] | None = None,
    ) -> "Iterator[dict[str, Any]]":
        """Follow `walk_route`'s route with Habitat's discrete actions, one pose per action.

        The body heads for the next route point along one of the two headings, a whole number
        of `sim.TURN_ANGLE_DEG` turns from its own, either side of that point: first the one
        on the outside of the route's bend there, since a navmesh route's bends touch the
        obstacle on their inside, or the nearer at the last point; the other where the first
        one's `sim.FORWARD_STEP_M` step leaves ``allowed_cells``, as in `walk_route`. It turns
        onto that heading with ``turn_left`` or ``turn_right``, then takes one
        ``move_forward``. Where neither step stays on ``allowed_cells`` the walk ends at the
        ``survey_boundary``. A route point within half a step is reached, and so is a bend once
        the line from the body to the point after it passes the bend on its outside, and the
        last point once a forward step would land no nearer. Past the last one the body turns
        toward ``final_heading`` until it lies within half a turn.

        ``move_forward`` runs on the simulator's no-sliding step filter, so a step that comes
        up short is a collision. Up to `ROUTE_RECOVERIES` collisions per walk then try other
        headings: 30° turns alternating sides, starting on the next route point's side, onto
        each heading within 90° of the direction to it, then one ``move_forward``. The first
        step that moves the body resumes the route. Where none does, or past the limit, the
        last step ends the walk as ``blocked`` with its ``contact`` point.

        Poses take `walk_route`'s shape and ``stopped_by`` values, and each carries
        ``action``, the Habitat action it executed, or ``""`` for none. A pose's
        ``elapsed_ms`` advances by a step at `WALK_SPEED_MS` or a turn at
        `ROUTE_TURN_RATE_RAD_S`.
        """
        agent = self._restore(position, rotation)
        here, held = self._pose(agent)
        heading = sim_package.heading_of(held) or 0.0
        legs, mask = self._route_legs(
            here, target, grids, allowed_cells, route_points, observed_cells,
        )
        step_m, turn_deg = sim_package.FORWARD_STEP_M, sim_package.TURN_ANGLE_DEG
        turn = math.radians(turn_deg)
        step_ms = round(step_m / WALK_SPEED_MS * 1000)
        turn_ms = round(turn / ROUTE_TURN_RATE_RAD_S * 1000)
        walked, elapsed_ms, recoveries = 0.0, 0, 0

        def pose(stopped_by: str, action: str = "", turned: float = 0.0) -> dict[str, Any]:
            return {
                **self._route_pose(
                    agent, grids, heading, walked, _route_length(here, legs), elapsed_ms,
                    stopped_by, turned,
                ),
                "action": action,
            }

        def ahead(towards: float) -> list[float]:
            return [here[0] + math.sin(towards) * step_m, here[1],
                    here[2] + math.cos(towards) * step_m]

        def clear(towards: float) -> bool:
            if mask is None or physical_final_leg and len(legs) == 1:
                return True
            grid = (grids or [])[floor_for(grids or [], here[1])]
            return floor_paths.segment_is_allowed(here, ahead(towards), grid, mask)

        def turned_by(side: float) -> dict[str, Any]:
            nonlocal here, heading, elapsed_ms
            action = "turn_left" if side > 0 else "turn_right"
            self._act(agent, action, turn_deg)
            here, held = self._pose(agent)
            heading = sim_package.heading_of(held) or 0.0
            elapsed_ms += turn_ms
            return pose("", action, turn)

        def stepped() -> bool:
            nonlocal here, walked, elapsed_ms
            collided = self._act(agent, "move_forward", step_m)
            moved, _ = self._pose(agent)
            walked += math.dist((here[0], here[2]), (moved[0], moved[2]))
            here = moved
            elapsed_ms += step_ms
            return collided

        def unstick(aim: float) -> "Iterator[dict[str, Any]]":
            # A collided step tries headings 30° apart within 90° of the aim, alternating
            # sides from its own; the first that moves the body wins. The mask
            # is not read: a full step off the navmesh edge leaves it, the shortened one not.
            side, start, at = 1 if _wrap(aim - heading) >= 0 else -1, heading, 0
            whole, tried = round(2 * math.pi / turn), {0}
            for k in (side * sign * n for n in range(1, whole // 2 + 1) for sign in (1, -1)):
                towards = start + k * turn
                if k % whole in tried or abs(_wrap(towards - aim)) > math.pi / 2 + 1e-9:
                    continue
                tried.add(k % whole)
                yield pose("", "move_forward")
                while at != k:
                    yield turned_by(k - at)
                    at += 1 if k > at else -1
                before = walked
                stepped()
                if walked > before + NAVMESH_STEP_EPS_M:
                    return True
            return False

        if not legs and not route_points:
            yield pose("blocked")
            return
        passed = list(here)
        while True:
            while legs and (
                math.dist((here[0], here[2]), (legs[0][0], legs[0][2])) <= step_m / 2.0
                or len(legs) > 1 and _past(passed, here, legs[0], legs[1])
            ):
                passed = legs.pop(0)
            if not legs:
                offset = 0.0 if final_heading is None else _wrap(final_heading - heading)
                if abs(offset) > turn / 2.0:
                    yield turned_by(offset)
                    continue
                yield pose("arrived")
                return
            offset = _wrap(math.atan2(legs[0][0] - here[0], legs[0][2] - here[2]) - heading)
            # The margin keeps an aim on a whole turn from rounding onto the turn below it.
            below = math.floor(offset / turn + 1e-9)
            bend = _bend(passed, *legs[:2]) if len(legs) > 1 else 0.0
            first_below = bend > 0 or bend == 0 and offset - below * turn <= turn / 2.0
            order = (below, below + 1) if first_below else (below + 1, below)
            chosen = next((k for k in order if clear(heading + k * turn)), None)
            if chosen is None:
                yield pose("survey_boundary")
                return
            if chosen:
                yield turned_by(chosen)
                continue
            wanted = ahead(heading)
            gap = math.dist((here[0], here[2]), (legs[0][0], legs[0][2]))
            if len(legs) == 1 and math.dist(
                (wanted[0], wanted[2]), (legs[0][0], legs[0][2])
            ) >= gap:
                passed = legs.pop(0)
                continue
            collided = stepped()
            if collided and recoveries < ROUTE_RECOVERIES:
                recoveries += 1
                aim = math.atan2(legs[0][0] - here[0], legs[0][2] - here[2])
                collided = not (yield from unstick(aim))
            if collided:
                yield {**pose("blocked", "move_forward"), "contact": wanted}
                return
            if walked >= WALK_DISTANCE_CAP_M:
                yield pose("capped", "move_forward")
                return
            yield pose("", "move_forward")

    def walk_forward(
        self,
        position: list[float],
        rotation: list[float],
        max_m: float,
        grids: list[dict[str, Any]] | None = None,
        speed_m_s: float = WALK_SPEED_MS,
        tick_ms: int = WALK_TICK_MS,
    ) -> "Iterator[dict[str, Any]]":
        """Walk the way the body faces, and give one pose per tick.

        Each tick runs Habitat's ``move_forward`` action for
        ``speed_m_s * tick_ms / 1000`` metres along the held heading. A collision or shortened
        action stops the walk after preserving Habitat's returned pose. The heading is held for
        the whole walk: the body goes where it looks, and rotation is what aims it.

        The pose shape is `walk_route`'s. ``stopped_by`` is ``arrived`` once ``max_m`` is
        covered, ``blocked`` where a collision shortens a tick, and ``capped`` after
        `WALK_DISTANCE_CAP_M`. The generator stops after the pose carrying one.
        """
        agent = self._restore(position, rotation)
        start, held = self._pose(agent)
        heading = sim_package.heading_of(held) or 0.0
        forward_x, forward_z = math.sin(heading), math.cos(heading)
        here = list(start)
        reach = max(0.0, float(max_m))
        walked, elapsed_ms = 0.0, 0
        if not reach:
            yield self._route_pose(agent, grids, heading, 0.0, 0.0, 0, "arrived")
            return
        while True:
            budget = min(speed_m_s * tick_ms / 1000.0, reach - walked)
            wanted = np.array(
                [here[0] + forward_x * budget, here[1], here[2] + forward_z * budget],
                dtype=np.float32,
            )
            moved, covered, blocked = self._navmesh_step(here, wanted)
            here = moved
            walked += covered
            elapsed_ms += tick_ms
            self._restore(here, sim_package.coeffs_of(heading))
            left = max(0.0, reach - walked)
            if blocked:
                pose = self._route_pose(
                    agent, grids, heading, walked, left, elapsed_ms, "blocked"
                )
                pose["contact"] = [float(value) for value in wanted]
                yield pose
                return
            if left <= NAVMESH_STEP_EPS_M:
                yield self._route_pose(agent, grids, heading, walked, 0.0, elapsed_ms, "arrived")
                return
            if walked >= WALK_DISTANCE_CAP_M:
                yield self._route_pose(agent, grids, heading, walked, left, elapsed_ms, "capped")
                return
            yield self._route_pose(agent, grids, heading, walked, left, elapsed_ms, "")

    def _navmesh_step(
        self, here: list[float], wanted: Any
    ) -> tuple[list[float], float, bool]:
        """Resolve one movement tick on Habitat's navmesh without sliding.

        ``try_step_no_sliding`` refuses every step from a pose on the navmesh boundary, where a
        navmesh path's corners lie. A refused step stands where Habitat's sliding step lands
        within `NAVMESH_STEP_EPS_M` of the target, since that step reached it without sliding.
        """
        target = [float(value) for value in wanted]
        requested = math.dist((here[0], here[2]), (target[0], target[2]))
        if requested <= NAVMESH_STEP_EPS_M:
            return list(here), 0.0, False
        start = np.array(here, dtype=np.float32)
        end = np.array(target, dtype=np.float32)
        moved = [float(value) for value in self.sim.pathfinder.try_step_no_sliding(start, end)]
        if any(not math.isfinite(value) for value in moved):
            return list(here), 0.0, True
        covered = math.dist((here[0], here[2]), (moved[0], moved[2]))
        if covered + NAVMESH_STEP_EPS_M < requested:
            slid = [float(value) for value in self.sim.pathfinder.try_step(start, end)]
            if all(math.isfinite(value) for value in slid) and math.dist(
                (slid[0], slid[2]), (target[0], target[2])
            ) <= NAVMESH_STEP_EPS_M:
                return slid, math.dist((here[0], here[2]), (slid[0], slid[2])), False
        return moved, covered, covered + NAVMESH_STEP_EPS_M < requested

    def _route_pose(
        self,
        agent: Any,
        grids: list[dict[str, Any]] | None,
        heading: float,
        walked: float,
        left: float,
        elapsed_ms: int,
        stopped_by: str,
        turned_rad: float = 0.0,
    ) -> dict[str, Any]:
        """One pose of a walk, including radians turned since the preceding pose."""
        position, rotation = self._pose(agent)
        return {
            "position": position,
            "rotation": rotation,
            "heading": heading,
            "floor_index": floor_for(grids or [], position[1]),
            "distance_m": round(walked, 4),
            "remaining_m": round(left, 4),
            "elapsed_ms": elapsed_ms,
            "stopped_by": stopped_by,
            "turned_rad": turned_rad,
        }

    def snap(self, point: list[float]) -> list[float]:
        """``point`` moved to the nearest position on the navmesh.

        A point off the mesh -- inside a wall, over a stairwell, past the house -- comes back on
        the nearest standable ground. A point the mesh has nothing near answers as NaNs, which
        `navigable` is the question to ask about.
        """
        snapped = self.sim.pathfinder.snap_point(np.array(point, dtype=np.float32))
        return [float(v) for v in snapped]

    def navigable(self, point: list[float]) -> bool:
        """Whether a body can stand at ``point``."""
        if any(value != value for value in point):  # NaN, which snap_point answers with
            return False
        return bool(self.sim.pathfinder.is_navigable(np.array(point, dtype=np.float32)))

    def path(self, start: list[float], goal: list[float]) -> dict[str, Any]:
        """The navmesh route between two world points, as habitat's own pathfinder solves it.

        Both ends are snapped to the navmesh first, so a click on a wall or on unreachable
        ground routes to the nearest standable point rather than failing. ``found`` is clear
        where no route exists at all -- another floor's island, or a point off the mesh -- and
        the caller keeps the walker where it is.
        """
        pathfinder = self.sim.pathfinder
        request = self._habitat.ShortestPath()
        request.requested_start = pathfinder.snap_point(np.array(start, dtype=np.float32))
        request.requested_end = pathfinder.snap_point(np.array(goal, dtype=np.float32))
        found = bool(pathfinder.find_path(request))
        return {
            "found": found,
            "points": [[float(v) for v in point] for point in request.points] if found else [],
            "length_m": float(request.geodesic_distance) if found else 0.0,
        }

    def _path_points(self, start: list[float], goal: list[float]) -> list[list[float]]:
        """`path`'s points between two world points, or ``[]`` where it finds none."""
        solved = self.path(start, goal)
        return solved["points"] if solved["found"] else []

    def goal_distance(self, start: list[float], goals: list[list[float]]) -> float | None:
        """Geodesic metres from ``start`` to the nearest of ``goals``; None where none is reachable."""
        request = self._habitat.MultiGoalShortestPath()
        request.requested_start = np.array(start, dtype=np.float32)
        request.requested_ends = [np.array(goal, dtype=np.float32) for goal in goals]
        if not self.sim.pathfinder.find_path(request):
            return None
        distance = float(request.geodesic_distance)
        return distance if math.isfinite(distance) else None

    def approach(
        self,
        start: list[float],
        goal: list[float],
        grids: list[dict[str, Any]],
        bounds: tuple[list[float], list[float]] | None = None,
    ) -> list[float] | None:
        """Reachable ground nearest a point or object bounds within capture range.

        Candidates snap at half-metre intervals around the target on the body's navmesh
        island. Only its current floor and points within the rig's ``view_radius_m`` of the target
        qualify.
        A solved route to the closest candidate supplies the destination; ``None`` means no
        approach exists in that window.
        """
        pathfinder = self.sim.pathfinder
        origin = pathfinder.snap_point(np.array(start, dtype=np.float32))
        if not np.isfinite(origin).all():
            return None
        island = pathfinder.get_island(origin)
        floor = floor_for(grids, start[1])
        low, high = bounds or (goal, goal)
        candidates: set[tuple[float, ...]] = set()
        x_range = range(
            math.floor((min(low[0], high[0]) - self.rig.view_radius_m) * 2),
            math.ceil((max(low[0], high[0]) + self.rig.view_radius_m) * 2) + 1,
        )
        z_range = range(
            math.floor((min(low[2], high[2]) - self.rig.view_radius_m) * 2),
            math.ceil((max(low[2], high[2]) + self.rig.view_radius_m) * 2) + 1,
        )
        for x_index in x_range:
            for z_index in z_range:
                point = pathfinder.snap_point(
                    np.array([x_index / 2, start[1], z_index / 2], dtype=np.float32),
                    island_index=island,
                )
                if (
                    np.isfinite(point).all()
                    and floor_for(grids, float(point[1])) == floor
                    and benchmarks.object_distance(
                        list(point), goal, low, high,
                    ) <= self.rig.view_radius_m
                ):
                    candidates.add(tuple(float(value) for value in point))
        for point in sorted(
            candidates,
            key=lambda point: (
                benchmarks.object_distance(list(point), goal, low, high),
                math.dist(start, point),
                point,
            ),
        ):
            route = self.path(start, list(point))
            if route["found"] and route["points"]:
                return list(route["points"][-1])
        return None

    def object_path(
        self,
        start: list[float],
        goal: list[float],
        grids: list[dict[str, Any]],
        bounds: tuple[list[float], list[float]] | None = None,
    ) -> dict[str, Any]:
        """Route to reachable ground nearest any point of an object.

        The approach point stays on the body's navmesh island. Bounds keep large objects from
        requiring an unreachable route to their centre.
        """
        destination = self.approach(start, goal, grids, bounds=bounds)
        if destination is None:
            return {"found": False, "points": [], "length_m": 0.0}
        return self.path(start, destination)

    # ── what a walk collects ──

    def capture(
        self,
        position: list[float],
        rotation: list[float],
        grid: dict[str, Any],
        floor_index: int,
        detect: Detect,
        preview: bool = False,
        pitch_degrees: float = 0.0,
    ) -> tuple[projection.Capture, dict[str, bytes]]:
        """One depth and colour capture at a pose, projected into ``grid``.

        The three geometric products come off one dense scan; `agent.mapping.projection`'s
        module docstring covers what each is for.

        Objects come from ``detect``'s `Detections`: `projection.undetected_kinds` classes every
        return no detection covers as floor, wall or other object by its height.

        With ``preview``, the colour and depth views are encoded from that same scan and
        returned beside it, so the images a page draws are of the pose the capture was taken
        at and cost no second render. Without ``preview``, the colour view alone is encoded.
        """
        agent = self._restore(position, rotation)
        if pitch_degrees:
            action = "look_up" if pitch_degrees > 0 else "look_down"
            self._act(agent, action, abs(float(pitch_degrees)))
        sensor, matrix = self._depth_sensor(agent)
        observed = self.sim.get_sensor_observations()
        depth = observed["depth"]
        pose = np.eye(4)
        pose[:3, :3] = matrix
        pose[:3, 3] = np.array(sensor.position, dtype=np.float64)
        found = detect(observed["color"][:, :, :3], depth, pose, list(position))
        semantic = found.ids
        category_by_id = {
            int(key): name.strip().lower() for key, name in found.categories.items()
        }
        node_id_by_id = {key: f"{found.prefix}{key}" for key in category_by_id}
        labels_by_id = {
            int(key): [name.strip().lower() for name in names]
            for key, names in found.labels.items()
        }
        class_by_id = np.full(max(category_by_id, default=0) + 2, -1, dtype=np.int8)
        for key, name in category_by_id.items():
            klass = object_category.ADDED_WORD if name in found.added else semantic_class(name)
            if klass in CLASS_INDEX:
                class_by_id[key] = CLASS_INDEX[klass]
        # Unprojected from the sensor, nearly all of an instance's pixels land inside its own
        # AABB; from the body position, about a third land outside it.
        eye = np.array(sensor.position, dtype=np.float32)
        points, rows, cols = projection.unproject(
            depth, eye, matrix, self.rig.hfov_deg, maximum_range_m=self.rig.view_radius_m
        )
        semantic_ids = semantic[rows, cols]
        sensor_grid = dict(grid)
        # The body stands on the navmesh, which sits up to its cell height above the mesh
        # floor; floor, sight and obstacle heights read from the floor the depth measures.
        sensor_grid["floor_y"] = float(position[1])
        sensor_grid["floor_y"] += projection.floor_level(sensor_grid, points)
        band = projection.body_band(sim_package.BODIES[self.body_name].height_m)
        cells = projection.cell_index(sensor_grid, points[:, 0], points[:, 2])
        # Returns no detection covers take ids past every object's, classed floor, wall
        # or other object by height.
        kinds = projection.undetected_kinds(
            sensor_grid, points, semantic_ids == 0, band, cells,
        )
        first = len(class_by_id)
        class_by_id = np.concatenate([class_by_id, np.array([
            CLASS_INDEX["floor"], CLASS_INDEX["wall"],
            CLASS_INDEX[object_category.OTHER_OBJECT],
        ], dtype=np.int8)])
        for code in (projection.FLOOR_KIND, projection.WALL_KIND, projection.OBSTACLE_KIND):
            semantic_ids = np.where(kinds == code, first + code - 1, semantic_ids)
        classes = class_by_id[np.clip(semantic_ids, 0, len(class_by_id) - 1)]
        drawn, obstructing = projection.blocked_cells(
            sensor_grid, points, classes == CLASS_INDEX["wall"], band, cells,
        )
        visible_floor = projection.floor_view_cells(
            sensor_grid, points, position, projection.heading_of(matrix), self.rig.hfov_deg,
            cells,
        )
        sight, shadow = projection.sight_cells(
            sensor_grid, depth, eye, matrix, self.rig.hfov_deg, self.rig.view_radius_m, band,
        )
        votes = projection.voxel_votes(points, semantic_ids, class_by_id, node_id_by_id)
        # A look names the same bounded semantic evidence that paints the top-down map. This
        # excludes a rendered instance when its pixels have no mapped class.
        mapped_node_ids = {vote.node_id for vote in votes if vote.node_id is not None}
        seen = projection.Capture(
            position=[float(v) for v in position],
            heading=projection.heading_of(matrix),
            pitch_degrees=float(pitch_degrees),
            floor_index=floor_index,
            wall_cells=drawn,
            nav_wall_cells=obstructing,
            # Measured floor returns reveal this map layer.
            floor_cells=visible_floor,
            sight_cells=sight,
            shadow_cells=shadow,
            votes=votes,
            instances=projection.instances_seen(
                semantic_ids,
                points,
                node_id_by_id,
                category_by_id,
                mapped_node_ids=mapped_node_ids,
                pixel_rows=rows,
                pixel_cols=cols,
                labels_by_id=labels_by_id,
            ),
            eye=[float(v) for v in eye],
            rotation=[[float(v) for v in row] for row in matrix],
        )
        return seen, self._frames(observed, names=("colour", "depth") if preview else ("colour",))

    def _depth_sensor(self, agent: Any) -> tuple[Any, Any]:
        """The depth sensor's state on ``agent`` and its 3 x 3 world-from-camera rotation."""
        import habitat_sim.utils.common as utils  # noqa: PLC0415

        sensor = agent.get_state().sensor_states["depth"]
        return sensor, _quaternion_matrix([
            float(value) for value in utils.quat_to_coeffs(sensor.rotation)
        ])

    def sensor_frames(
        self, position: list[float], rotation: list[float]
    ) -> dict[str, bytes]:
        """Render the colour and depth images at a pose without projecting or folding evidence."""
        self._restore(position, rotation)
        return self._frames(self.sim.get_sensor_observations())

    def _frames(
        self, observed: dict[str, Any], quality: int = 70,
        names: tuple[str, ...] = ("colour", "depth"),
    ) -> dict[str, bytes]:
        """The ``names`` views of one observation, colour and depth, as JPEG bytes at most
        `MODEL_FRAME_PX` on their longer side.

        Depth shrinks by nearest pixel, so no missing return blends into its neighbour. Both
        sensors share one resolution and field of view, so the images show the same real
        extent. Depth is greyscale over `DEPTH_RANGE_M`, near bright; a pixel the sensor
        got no return from is black, which the scale's own floor of 16 keeps distinct from a
        surface at the far end of the range.
        """
        from PIL import Image  # noqa: PLC0415 -- pillow is the live extra

        def depth() -> Any:
            metres = observed["depth"]
            near = 16 + (255 - 16) * (1.0 - np.clip(metres / DEPTH_RANGE_M, 0.0, 1.0))
            returned = np.isfinite(metres) & (metres >= projection.MIN_DEPTH_M)
            return np.where(returned, near, 0).astype(np.uint8)

        views = {
            "colour": (
                lambda: observed["color"][:, :, :3].astype(np.uint8), "RGB",
                Image.Resampling.LANCZOS,
            ),
            "depth": (depth, "L", Image.Resampling.NEAREST),
        }
        side = sim_package.MODEL_FRAME_PX
        out = {}
        for name in names:
            draw, mode, resample = views[name]
            picture = Image.fromarray(draw(), mode=mode)
            picture.thumbnail((side, side), resample)
            buffer = io.BytesIO()
            picture.save(buffer, format="JPEG", quality=quality)
            out[name] = buffer.getvalue()
        return out

    def close(self) -> None:
        """Release the simulator."""
        self.sim.close()


def node_id_for(region_id: str, raw_category: str, semantic_id: int) -> str:
    """The node id materialization gives one semantic instance.

    A placeable object gets ``obj_<region>_<id>``. A structure collapses to one node per room
    per kind, except a wall, which materializes one node per object.
    """
    if raw_category in world.SURFACE_CATEGORIES:
        if raw_category == "wall":
            return f"structure_{region_id}_{raw_category}_{semantic_id}"
        return f"structure_{region_id}_{raw_category}"
    return f"obj_{region_id}_{semantic_id}"


def open_scene(
    dataset: str, house: str, with_depth: bool = True, scene_id: str | None = None,
    rig_name: str = sim_package.DEFAULT_CAMERA_RIG,
    body_name: str = sim_package.DEFAULT_BODY,
) -> Scene:
    """Open ``house``'s habitat-sim scene with the sensors of rig ``rig_name`` and the navmesh
    of body ``body_name``.

    ``scene_id`` names the HM3D scene directly, for a house whose index is not written yet.
    Absent, the index answers through `agent.sim.world.scene_id`.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` where habitat-sim is absent,
            ``NOT_FOUND`` where the scene's assets are, and ``INTERNAL`` where the simulator
            itself refuses to open.
    """
    try:
        return Scene(
            dataset, house, with_depth=with_depth, scene_id=scene_id, rig_name=rig_name,
            body_name=body_name,
        )
    except a11_status.StatusException:
        raise
    except Exception as exc:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL,
            message=f"cannot open {dataset}/{house} in habitat-sim: {exc}",
        ).to_exception() from exc


class Navmesh:
    """One scene's navmesh baked for the body, with no simulator behind it.

    A `PathFinder` loads `body_navmesh_path` alone, so the floor heights and the per-floor
    walkability grids materialization writes cost no GL context and no mesh load. A scene not
    baked yet is baked first, by a simulator with no renderer that closes after the bake, so
    only a process holding no `Scene` constructs one for a scene without a bake. `Scene` above
    is what a capture needs. ``scene_id`` names the HM3D scene directly, for a house whose
    index is not written yet.
    """

    def __init__(
        self, dataset: str, house: str, scene_id: str | None = None,
        body: str = sim_package.DEFAULT_BODY,
    ) -> None:
        habitat_sim = require()

        scene_id = scene_id or world.scene_id(dataset, house)
        path = body_navmesh_path(scene_id, body)
        if not path.exists():
            paths = assets.scene_paths(scene_id)
            config = habitat_sim.SimulatorConfiguration()
            config.scene_id = paths["glb"]
            config.scene_dataset_config_file = paths["scene_dataset_config"]
            config.enable_physics = False
            config.create_renderer = False
            simulator = habitat_sim.Simulator(
                habitat_sim.Configuration(config, [habitat_sim.AgentConfiguration()])
            )
            try:
                bake_navmesh(simulator, scene_id, body)
            finally:
                simulator.close()
        self.pathfinder = habitat_sim.nav.PathFinder()
        self.pathfinder.load_nav_mesh(str(path))
        if not self.pathfinder.is_loaded:
            raise a11.Status(
                code=a11.StatusCode.DATA_LOSS,
                message=f"habitat-sim will not load the navmesh at {path}",
            ).to_exception()

    def bounds(self) -> tuple[float, float]:
        """The low corner of the navmesh's XZ bounds, as ``(min_x, min_z)`` in world metres."""
        low, high = self.pathfinder.get_bounds()
        return min(low[0], high[0]), min(low[2], high[2])

    def floor_heights(self) -> list[float]:
        """The world height of each storey's walkable surface, lowest first.

        Read from where the navmesh actually admits a body, in three passes. `FLOOR_SAMPLES`
        navigable points, drawn from every island in proportion to its area, are binned by height and the dense bins are clustered into candidate
        surfaces; a cluster holding less than `FLOOR_MIN_SHARE` of the samples is dropped; and
        two surviving surfaces closer than `FLOOR_MIN_SEPARATION_M` fold into one, at the
        sample-weighted mean of the two.
        """
        self.pathfinder.seed(FLOOR_SAMPLE_SEED)
        areas = [self.pathfinder.island_area(island) for island in range(self.pathfinder.num_islands)]
        sampled = [
            self.pathfinder.get_random_navigable_point(max_tries=10, island_index=island)
            for island, area in enumerate(areas)
            for _ in range(round(FLOOR_SAMPLES * area / (sum(areas) or 1.0)))
        ]
        heights = np.array([float(point[1]) for point in sampled if math.isfinite(point[1])])
        if not len(heights):
            return []
        # One bin past the highest sample keeps every sample strictly below the last edge,
        # so a house whose samples share one height still forms a bin.
        counts, edges = np.histogram(
            heights,
            bins=np.arange(heights.min(), heights.max() + 2 * FLOOR_BIN_M, FLOOR_BIN_M),
        )
        clustered: list[list[float]] = []
        cluster: list[float] = []
        previous: int | None = None
        for index, count in enumerate(counts):
            if count <= FLOOR_DENSE_SAMPLES:
                continue
            if previous is not None and index - previous > FLOOR_GAP_BINS:
                clustered.append(cluster)
                cluster = []
            inside = (heights >= edges[index]) & (heights < edges[index + 1])
            cluster.extend(heights[inside].tolist())
            previous = index
        if cluster:
            clustered.append(cluster)

        floor = FLOOR_MIN_SHARE * len(heights)
        surfaces = [(float(np.mean(one)), len(one)) for one in clustered if len(one) >= floor]
        merged: list[tuple[float, int]] = []
        for height, weight in surfaces:
            if merged and height - merged[-1][0] < FLOOR_MIN_SEPARATION_M:
                before, carried = merged[-1]
                merged[-1] = (
                    (before * carried + height * weight) / (carried + weight),
                    carried + weight,
                )
            else:
                merged.append((height, weight))
        return [height for height, _ in merged]

    def walkable(self, floor_y: float, voxel_m: float = MAP_VOXEL_M) -> list[list[bool]]:
        """One floor's walkability as row-major booleans, true where a body may stand.

        Pure navmesh geometry from habitat's own top-down rasteriser, at ``voxel_m`` per cell.
        Row 0 is at the navmesh's own minimum z and column 0 at its minimum x, which is what
        makes `bounds` the exact world origin of cell (0, 0) rather than a fitted one.
        """
        view = self.pathfinder.get_topdown_view(voxel_m, floor_y, eps=TOPDOWN_EPS_M)
        return [[bool(cell) for cell in row] for row in view]

    def walkable_on(self, grid: dict[str, Any]) -> list[list[bool]]:
        """`walkable` sampled at ``grid``'s own cell centres, row-major in ``grid``'s shape.

        ``grid`` keeps its origin, size and ``floor_y``, so cell ids stored against it stay
        valid; each cell reads the navmesh raster cell holding its centre, and a centre past
        the raster is not walkable.
        """
        voxel = float(grid["voxel_m"])
        view = np.asarray(
            self.pathfinder.get_topdown_view(voxel, float(grid["floor_y"]), eps=TOPDOWN_EPS_M),
            dtype=bool,
        )
        min_x, min_z = self.bounds()
        cols = np.floor(
            (float(grid["min_x"]) + (np.arange(int(grid["gw"])) + 0.5) * voxel - min_x) / voxel
        ).astype(int)
        rows = np.floor(
            (float(grid["min_z"]) + (np.arange(int(grid["gh"])) + 0.5) * voxel - min_z) / voxel
        ).astype(int)
        inside_rows = (rows >= 0) & (rows < view.shape[0])
        inside_cols = (cols >= 0) & (cols < view.shape[1])
        sampled = np.zeros((len(rows), len(cols)), dtype=bool)
        sampled[np.ix_(inside_rows, inside_cols)] = view[np.ix_(rows[inside_rows], cols[inside_cols])]
        return sampled.tolist()


def _seeded_floors(seed: int, floors: int) -> list[int]:
    """``floors`` floor indices rotated by ``seed``, so it names ``seed % floors`` first.

    A rotation rather than a shuffle: every floor is named first by an equal share of seeds, and
    the arithmetic is small enough for a form to mirror -- `agent-graph-play` opens its preview on
    the floor the seed will place the body on, before the episode exists to ask.

    The tail is the order to fall through when a floor turns up no point.
    """
    return [(seed + step) % floors for step in range(floors)]


def floor_for(grids: list[dict[str, Any]], y: float) -> int:
    """The index of the grid whose floor height is nearest ``y``."""
    if not grids:
        return 0
    return min(range(len(grids)), key=lambda i: abs(grids[i]["floor_y"] - y))


def floor_trail(
    grids: list[dict[str, Any]], floor_index: int, trail: list[list[float]],
) -> list[list[float] | None]:
    """``trail`` with each pose off floor ``floor_index``, `floor_for`, read as ``None``."""
    return [
        pose if len(pose) >= 3 and floor_for(grids, pose[1]) == floor_index else None
        for pose in trail
    ]


def _wrap(radians: float) -> float:
    """``radians`` folded into the range -pi to pi."""
    return (radians + math.pi * 3) % (math.pi * 2) - math.pi


def solve_path(pathfinder: Any, start: list[float], goal: list[float]) -> list[list[float]]:
    """The navmesh path ``pathfinder`` solves between two world points, both ends snapped to the
    navmesh first, or ``[]`` where it has none."""
    import habitat_sim  # noqa: PLC0415 -- gated by require

    request = habitat_sim.ShortestPath()
    request.requested_start = pathfinder.snap_point(np.array(start, dtype=np.float32))
    request.requested_end = pathfinder.snap_point(np.array(goal, dtype=np.float32))
    if not pathfinder.find_path(request):
        return []
    return [[float(value) for value in point] for point in request.points]


@lru_cache(maxsize=4)
def planning_pathfinder(dataset: str, house: str, body: str) -> Any | None:
    """A `PathFinder` on ``house``'s navmesh for ``body``, for route planning, or None.

    It loads `body_navmesh_path` alone, with no simulator; None where habitat-sim is absent or
    the house has no index or no bake for the body, and planning keeps its grid route.
    """
    if not available() or not world.is_materialized(dataset, house):
        return None
    path = body_navmesh_path(world.scene_id(dataset, house), body)
    if not path.exists():
        return None
    import habitat_sim  # noqa: PLC0415 -- gated by available

    pathfinder = habitat_sim.nav.PathFinder()
    pathfinder.load_nav_mesh(str(path))
    return pathfinder if pathfinder.is_loaded else None


def _bend(before: list[float], at: list[float], after: list[float]) -> float:
    """Radians a route through ``before``, ``at`` and ``after`` turns at ``at``, left
    positive."""
    (x0, _, z0), (x1, _, z1), (x2, _, z2) = before, at, after
    return _wrap(math.atan2(x2 - x1, z2 - z1) - math.atan2(x1 - x0, z1 - z0))


def _past(
    before: list[float], here: list[float], at: list[float], after: list[float],
) -> bool:
    """Whether ``here`` sees past the bend a route through ``before``, ``at`` and ``after``
    makes at ``at``: ``at`` lies on the bend's inside of the line from ``here`` to ``after``,
    or on it."""
    to_at = math.atan2(at[0] - here[0], at[2] - here[2])
    to_after = math.atan2(after[0] - here[0], after[2] - here[2])
    return _wrap(to_at - to_after) * _bend(before, at, after) >= 0.0


def _route_length(here: list[float], legs: list[list[float]]) -> float:
    """Metres of route left from ``here`` through every leg still ahead."""
    total, previous = 0.0, here
    for leg in legs:
        total += math.dist((previous[0], previous[2]), (leg[0], leg[2]))
        previous = leg
    return total


def goal_pictures(
    dataset: str, house: str, cameras: list[dict[str, Any]], quality: int = 95,
) -> list[bytes]:
    """JPEG pictures of ``house`` from GOAT-Bench ``image_goals`` cameras, in their order.

    Each picture renders from its camera's own ``position`` and ``rotation``, ``hfov`` and
    ``image_dimensions``, as habitat-lab's ``InstanceImageGoalSensor`` renders an image goal:
    a colour sensor posed in the world frame, carrying no body height or tilt. The stage is the
    backface-patched one a `Scene` renders. The pictures take a simulator of their own, so they
    render where no `Scene` is open, as ``scripts/render_goat_goals.py`` does.
    """
    habitat_sim = require()
    import habitat_sim.utils.common as utils  # noqa: PLC0415
    from PIL import Image  # noqa: PLC0415 -- pillow is the live extra

    paths = backface.patched_paths(world.scene_id(dataset, house))
    config = habitat_sim.SimulatorConfiguration()
    config.scene_id = paths["glb"]
    config.scene_dataset_config_file = paths["scene_dataset_config"]
    config.enable_physics = False
    optics = sorted({(float(one["hfov"]), tuple(one["image_dimensions"])) for one in cameras})
    specs = []
    for number, (hfov, size) in enumerate(optics):
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid = f"goal_{number}"
        spec.sensor_type = habitat_sim.SensorType.COLOR
        spec.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
        spec.resolution = list(size)
        spec.hfov = hfov
        specs.append(spec)
    agent_config = habitat_sim.AgentConfiguration()
    agent_config.sensor_specifications = specs
    simulator = habitat_sim.Simulator(habitat_sim.Configuration(config, [agent_config]))
    try:
        agent = simulator.get_agent(0)
        pictures = []
        for camera in cameras:
            optic = (float(camera["hfov"]), tuple(camera["image_dimensions"]))
            uuid = f"goal_{optics.index(optic)}"
            posed = agent.get_state()
            posed.sensor_states[uuid] = habitat_sim.agent.SixDOFPose(
                position=np.array(camera["position"], dtype=np.float32),
                rotation=utils.quat_from_coeffs(camera["rotation"]),
            )
            agent.set_state(posed, infer_sensor_states=False)
            colour = simulator.get_sensor_observations()[uuid][:, :, :3]
            out = io.BytesIO()
            Image.fromarray(colour.astype(np.uint8), mode="RGB").save(
                out, format="JPEG", quality=quality,
            )
            pictures.append(out.getvalue())
        return pictures
    finally:
        simulator.close()

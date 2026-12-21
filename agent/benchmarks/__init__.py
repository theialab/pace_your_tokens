"""The benchmarks an episode plays: GOAT-Bench and HM3D object search, and their scores.

- `agent.benchmarks.goat` -- GOAT-Bench episodes as chains of subtasks.
- `agent.benchmarks.hm3d` -- HM3D episodes.
- `agent.benchmarks.chains` -- each subtask's wording and each closed subtask's score for
  either benchmark.
- `agent.benchmarks.metrics` -- robot-action accounting and completed trajectories against
  shortest full-navmesh routes.

`SUCCESS_RADIUS_M` and `object_distance` sit in this module rather than in
`agent.benchmarks.metrics`, so the base install reads them without numpy.
"""

from __future__ import annotations

import math

from agent import sim as sim_package


#: Maximum horizontal distance from an observed target instance's bounds at which a stop
#: scores navigation success, the Habitat 2023 challenge success radius. ``finish`` walks
#: within it of an answered object before stopping.
SUCCESS_RADIUS_M = 1.0

#: Horizontal metres from an object's box an approach aims to stop at, inside
#: `SUCCESS_RADIUS_M`: the middle of the band within that radius where goal view points lie,
#: since success needs a stop within `chains.SUCCESS_DISTANCE_M` of one.
APPROACH_STANDOFF_M = 0.5

#: Grid cells between an object's box and where an approach stops: the fewest
#: `agent.sim.MAP_VOXEL_M` cells exceeding the body's radius (0.17 m Stretch, 0.18 m Habitat),
#: so the body stops as near the object as it stands without its footprint reaching the box.
APPROACH_CELLS = 5

#: The standoff a walk to an object stops at, in metres: `APPROACH_CELLS` cells of the
#: walkability grid, `agent.sim.MAP_VOXEL_M` each.
APPROACH_CELLS_M = APPROACH_CELLS * sim_package.MAP_VOXEL_M


#: Metres a reached surveyed cell must gain on the body's distance to an answered object beyond
#: `SUCCESS_RADIUS_M`. Below it, ``finish`` stops where the body stands.
CLOSEST_GAIN_M = 0.05


def object_distance(
    position: list[float],
    centre: list[float],
    bounds_min: list[float] | None = None,
    bounds_max: list[float] | None = None,
) -> float:
    """Horizontal distance from a body position to an object's nearest point."""
    if len(position) != 3:
        return math.inf
    if (
        bounds_min is not None
        and bounds_max is not None
        and len(bounds_min) == 3
        and len(bounds_max) == 3
        and all(math.isfinite(value) for value in [*bounds_min, *bounds_max])
    ):
        offsets = []
        for axis in (0, 2):
            lower, upper = sorted((bounds_min[axis], bounds_max[axis]))
            offsets.append(max(lower - position[axis], 0.0, position[axis] - upper))
        return math.hypot(*offsets)
    if len(centre) != 3:
        return math.inf
    return math.hypot(position[0] - centre[0], position[2] - centre[2])


def line_to_target(in_sight: bool | None) -> str:
    """The clause naming whether a wall-free line reaches an object, or "" where unknown."""
    if in_sight is None:
        return ""
    return ", clear line" if in_sight else ", no clear line"


def beside_target(
    toward: str, distance_m: float | None, in_sight: bool | None = None,
    rendered: bool | None = None,
) -> str:
    """The sentence a walk, path or refusal toward an object adds, or "" without a distance.

    It reads ``Body 0.8 m from chair@75/1.2, clear line.``: the body's distance to the
    object's box and, where ``in_sight`` is known, whether a wall-free line joins them. It
    judges no stop: a stop inside `SUCCESS_RADIUS_M` that no known wall separates from the
    object, whose walk's last capture did not show it, adds "not in last capture".
    """
    if distance_m is None:
        return ""
    head = f" Body {distance_m:.1f} m from {toward}{line_to_target(in_sight)}"
    if distance_m <= SUCCESS_RADIUS_M and in_sight is not False and rendered is False:
        return head + ", not in last capture."
    return head + "."

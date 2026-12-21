"""Play an `HM3D-Live` house: a real habitat-sim scene instead of a known ground-truth graph.

Modules split by what each one needs:

- `agent.sim.assets` -- where the raw HM3D scene files sit. Pure paths.
- `agent.sim.backface` -- an HM3D stage with solid back faces, so a hole in the scan
  renders as a surface.
- `agent.sim.sim` -- the habitat-sim bridge. The one module that imports it.
- `agent.sim.materialize` -- one HM3D scene rendered to the house documents
  `agent.sim.world` reads.
- `agent.sim.walker` -- the body walked over the navmesh, with the record kept current.
- `agent.sim.session` -- the open scene, held for the serving process, and the fold
  of one capture into the episode that took it.
- `agent.sim.runtime` -- process-local simulator resources and transient live publications.

`WALK_SPEED_MS`, `AGENT_HEIGHT_M`, `AGENT_RADIUS_M`, `VIEW_RADIUS_M` and `CAMERA_RIGS` sit in
this module rather than in `agent.sim.sim`. The body and sensors follow habitat-lab's
challenge configuration; an episode may name another camera from `CAMERA_RIGS`,
recorded as `LiveState.camera_rig`, and plays with the body its benchmark names from `BODIES`,
recorded as `LiveState.body`.
`agent.actions.play_episode` quotes them in the system prompt.

HM3D's semantic export carries no per-region room type, connectivity is discovered by walking,
and what an area has revealed comes from real captures.
"""

from __future__ import annotations

import math
from typing import NamedTuple


#: The dataset name a live house is materialized under.
DATASET = "HM3D-Live"

#: Metres per second the body walks. `frontend/src/lib/live/grid.ts` opens its own speed field
#: on the same number, so a backend walk and a keyboard walk cover ground at one rate.
WALK_SPEED_MS = 1.65

#: Cell edge the per-floor walkability grids are baked at. A house floor is a few hundred
#: cells on a side at this resolution, and `agent.mapping.projection.VOXEL_M` bins a
#: capture's voxels to the same edge, so a projected voxel is one grid cell.
MAP_VOXEL_M = 0.04

#: Height of habitat-lab's challenge body.
AGENT_HEIGHT_M = 0.88

#: Radius of habitat-lab's challenge body, which also validates surveyed-floor routes.
AGENT_RADIUS_M = 0.18


class Body(NamedTuple):
    """A body's size and the navmesh settings it is baked with."""

    radius_m: float
    height_m: float
    max_climb_m: float
    cell_height_m: float


#: Each body by name. ``habitat`` is habitat-lab's challenge body on habitat-sim's default
#: climb and cell height. ``stretch`` is GOAT-Bench's: ``goat_stretch_hm3d.yaml`` sizes it, and
#: ``ver_goat_monolithic.yaml``, which its evaluation reads, sets the climb and cell height.
BODIES = {
    "habitat": Body(AGENT_RADIUS_M, AGENT_HEIGHT_M, 0.20, 0.20),
    "stretch": Body(0.17, 1.41, 0.10, 0.05),
}

#: The body an episode that names none plays with.
DEFAULT_BODY = "habitat"


class CameraRig(NamedTuple):
    """The RGB and depth sensors' shared mount and optics."""

    height_m: float
    hfov_deg: float
    resolution: tuple[int, int]
    tilt_down_deg: float
    pan_limit_deg: float = 90.0
    view_radius_m: float = 5.0

    @property
    def vfov_deg(self) -> float:
        """Degrees the camera sees top to bottom, from ``hfov_deg`` and its aspect."""
        rows, columns = self.resolution
        half = math.tan(math.radians(self.hfov_deg) / 2.0) * rows / columns
        return math.degrees(2.0 * math.atan(half))

    @property
    def sees_feet(self) -> bool:
        """Whether the view's lower edge points straight down or past it, so the floor under
        the body is in frame."""
        return self.tilt_down_deg + self.vfov_deg / 2.0 >= 90.0

    @property
    def blind_radius_m(self) -> float:
        """Horizontal metres from the body to the nearest floor the level-held view shows,
        0 where it shows the floor under the body."""
        if self.sees_feet:
            return 0.0
        return self.height_m / math.tan(math.radians(self.tilt_down_deg + self.vfov_deg / 2.0))


#: Camera rigs by `types.CameraRigName`. ``habitat`` is habitat-lab's challenge rig,
#: level at the body's height; ``wide`` is 3D-Mem's and MSGNav's camera, 1.5 m up, square, 120
#: degrees wide and tilted 30 degrees down; ``stretch`` is the Stretch head camera of HM3D and
#: GOAT-Bench, 1.31 m up, level, and 360 px wide by 640 px tall. A rig's ``view_radius_m`` is the
#: horizontal range its captures perceive: HM3D's benchmark camera sees 3 m, the others 5 m.
CAMERA_RIGS = {
    "habitat": CameraRig(0.88, 79, (480, 640), 0.0),
    "wide": CameraRig(1.5, 120, (1280, 1280), 30.0),
    "stretch": CameraRig(1.31, 42, (640, 360), 0.0, view_radius_m=3.0),
}

#: The rig a new episode that names none is played with: 3D-Mem's and MSGNav's camera. A record
#: that names no rig was played with ``habitat``, `LiveState.camera_rig`'s own default.
DEFAULT_CAMERA_RIG = "wide"

#: Pixels on the longer side of a sensor frame an episode archives and a playing model receives.
MODEL_FRAME_PX = 512

#: Degrees between captures while the body turns in place.
TURN_CAPTURE_DEGREES = 30.0

#: Degrees either side of its stopping heading a walk sweeps when it names no look.
FAN_DEGREES = 60.0

#: Degrees a Habitat sensor pitches for an upward or downward look, the challenge's
#: ``look_up`` and ``look_down`` ``tilt_angle``.
LOOK_PITCH_DEGREES = 30.0

#: Metres of one ``move_forward`` and degrees of one ``turn_left`` or ``turn_right``, the
#: discrete actions habitat-lab's challenge, HM3D and GOAT-Bench configurations share.
FORWARD_STEP_M = 0.25
TURN_ANGLE_DEG = 30.0

#: Metres the 2D view cone reaches, habitat-lab's challenge ``max_depth``, and the
#: `CameraRig.view_radius_m` default.
#: `VIEW_RADIUS_M` in `frontend/src/lib/live/grid.ts` carries the same number, so the browser
#: fog and the recorded survey light the same cells.
VIEW_RADIUS_M = 5.0


def heading_of(rotation: list[float] | None) -> float | None:
    """The direction a quaternion faces, as an angle in the world's XZ plane.

    ``rotation`` is ``[x, y, z, w]``, habitat's own coefficient order. The camera looks down its
    own -Z, so the forward vector is the rotation's third column negated, and its XZ angle is
    what a map draws a view cone from.

    Plain arithmetic, so `agent.episode.steps` writes this onto every live step's
    transcript row without the live extra installed.
    """
    if not rotation or len(rotation) != 4:
        return None
    x, y, z, w = (float(c) for c in rotation)
    # Third column of the rotation matrix, negated.
    forward_x = -2.0 * (x * z + y * w)
    forward_z = -(1.0 - 2.0 * (x * x + y * y))
    return math.atan2(forward_x, forward_z)


def yaw_between(before: list[float] | None, after: list[float] | None) -> float:
    """Degrees of yaw between two habitat rotations, the short way round; 0 where either is unset."""
    first, second = heading_of(before), heading_of(after)
    if first is None or second is None:
        return 0.0
    turned = (second - first + math.pi) % (2.0 * math.pi) - math.pi
    return abs(math.degrees(turned))


def coeffs_of(heading: float) -> list[float]:
    """A heading as the habitat quaternion coefficients ``[x, y, z, w]``.

    The inverse of `heading_of`. An identity rotation faces -Z and reads as heading pi, so a
    rotation of ``heading - pi`` about +Y produces the heading asked for.

    Plain arithmetic, like `heading_of`.
    """
    half = (heading - math.pi) / 2.0
    return [0.0, math.sin(half), 0.0, math.cos(half)]

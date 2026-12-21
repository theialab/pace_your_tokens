"""Own process-local simulator resources and transient live publications."""

from __future__ import annotations

import threading
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager

from pydantic import BaseModel, Field

from agent import sim as sim_package
from agent.mapping import projection
from agent.sim import sim


class Votes:
    """Per-cell pixel counts that reduce capture evidence to one class."""

    def __init__(self) -> None:
        self.per_cell: dict[tuple[int, int], Counter] = {}

    def add(self, floor: int, cell: int, klass: int, pixels: int) -> int:
        counter = self.per_cell.setdefault((floor, cell), Counter())
        counter[klass] += pixels
        return counter.most_common(1)[0][0]


class LatestCapture(BaseModel):
    """Transient frames and capture metadata from the newest capture."""

    capture: projection.Capture
    grid: dict[str, float]
    sequence: int
    taken_at: float = Field(default_factory=time.time)
    room: str = ""
    colour: bytes = b""
    depth: bytes = b""


class LivePose(BaseModel):
    """The latest process-local pose published by a walk."""

    position: list[float]
    rotation: list[float]
    heading: float
    floor_index: int = 0
    room: str = ""
    distance_m: float = 0.0
    remaining_m: float = 0.0
    walking: bool = False
    sequence: int = 0


class LiveRuntimeRegistry:
    """Create, reuse, publish through, and release episode-scoped live resources."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._scene: tuple[tuple[str, str], sim.Scene] | None = None
        self._scene_users: dict[int, int] = {}
        self._retired_scenes: dict[int, sim.Scene] = {}
        self._opened_at = 0.0
        self._votes: dict[str, Votes] = {}
        self._captures: dict[str, LatestCapture] = {}
        self._poses: dict[str, LivePose] = {}
        self._routes: dict[str, list[list[float]]] = {}

    def scene_for(
        self, dataset: str, house: str, rig: str | None = None,
        body: str = sim_package.DEFAULT_BODY,
    ) -> sim.Scene:
        """The open scene for ``house`` with ``body``'s navmesh and rig ``rig``, or with any rig
        where ``rig`` is None."""
        with self._lock:
            if self._scene is not None:
                key, scene = self._scene
                if (
                    key == (dataset, house) and rig in (None, scene.rig_name)
                    and body == scene.body_name
                ):
                    return scene
                self._retire_scene(scene)
            scene = sim.open_scene(
                dataset, house, rig_name=rig or sim_package.DEFAULT_CAMERA_RIG, body_name=body,
            )
            self._scene = ((dataset, house), scene)
            self._opened_at = time.time()
            return scene

    @contextmanager
    def using_scene(
        self, dataset: str, house: str, rig: str | None = None,
        body: str = sim_package.DEFAULT_BODY,
    ) -> Iterator[sim.Scene]:
        """Keep the selected scene open until the caller finishes using it."""
        scene = self.scene_for(dataset, house, rig, body)
        with self.retaining_scene(scene):
            yield scene

    @contextmanager
    def retaining_scene(self, scene: sim.Scene) -> Iterator[None]:
        """Defer closing ``scene`` while one caller still uses it."""
        with self._lock:
            identity = id(scene)
            self._scene_users[identity] = self._scene_users.get(identity, 0) + 1
        try:
            yield
        finally:
            with self._lock:
                users = self._scene_users[identity] - 1
                if users:
                    self._scene_users[identity] = users
                else:
                    self._scene_users.pop(identity)
                    retired = self._retired_scenes.pop(identity, None)
                    if retired is not None:
                        retired.close()

    def _retire_scene(self, scene: sim.Scene) -> None:
        """Close an unused scene now, or after its active callers release it."""
        identity = id(scene)
        if self._scene_users.get(identity, 0):
            self._retired_scenes[identity] = scene
        else:
            scene.close()

    def sensor_frames(
        self,
        dataset: str,
        house: str,
        position: list[float],
        rotation: list[float],
    ) -> dict[str, bytes] | None:
        """Render at a pose only where this process already holds the matching scene."""
        with self._lock:
            if self._scene is None or self._scene[0] != (dataset, house):
                return None
            return self._scene[1].sensor_frames(position, rotation)

    def elapsed_s(self, dataset: str, house: str) -> float | None:
        with self._lock:
            if self._scene is None or self._scene[0] != (dataset, house):
                return None
            return max(0.0, time.time() - self._opened_at)

    def release_scene(self) -> bool:
        with self._lock:
            if self._scene is None:
                return False
            self._retire_scene(self._scene[1])
            self._scene = None
            return True

    def votes_for(self, episode_id: str) -> Votes:
        with self._lock:
            return self._votes.setdefault(episode_id, Votes())

    def remember_capture(self, episode_id: str, latest: LatestCapture) -> None:
        with self._lock:
            self._captures[episode_id] = latest

    def latest_capture(self, episode_id: str) -> LatestCapture | None:
        with self._lock:
            return self._captures.get(episode_id)

    def remember_pose(self, episode_id: str, pose: LivePose) -> LivePose:
        with self._lock:
            held = self._poses.get(episode_id)
            stamped = pose.model_copy(update={"sequence": (held.sequence if held else 0) + 1})
            self._poses[episode_id] = stamped
            return stamped

    def latest_pose(self, episode_id: str) -> LivePose | None:
        with self._lock:
            return self._poses.get(episode_id)

    def held_episodes(self) -> list[str]:
        """Episodes this process holds a pose or a capture for."""
        with self._lock:
            return sorted(set(self._poses) | set(self._captures))

    def remember_route(self, episode_id: str, route: list[list[float]]) -> None:
        """Publish the navmesh route an episode is walking now."""
        with self._lock:
            if route:
                self._routes[episode_id] = [list(point) for point in route]
            else:
                self._routes.pop(episode_id, None)

    def latest_route(self, episode_id: str) -> list[list[float]]:
        """Return a copy of the route being walked, or an empty route."""
        with self._lock:
            return [list(point) for point in self._routes.get(episode_id, [])]

    def release(self, episode_id: str) -> bool:
        with self._lock:
            self._captures.pop(episode_id, None)
            self._poses.pop(episode_id, None)
            self._routes.pop(episode_id, None)
            return self._votes.pop(episode_id, None) is not None


runtimes = LiveRuntimeRegistry()

"""Read a live episode's objects through the YOLO-World + SAM perception service.

An episode with ``detector`` perception (`LiveState.perception`) captures through `detector`:
each capture's colour, depth and sensor pose go to ``perception_service.py`` in the `MSGNav`
submodule, which answers with the objects MSGNav's YOLO-World, SAM and 3D merging find there,
prompted with ScanNet-200's class list (`container.CLASS_SET`). Each service runs in the MSGNav
image and answers one capture at a time, so a host runs up to `SERVICES` of them on consecutive
ports. A process reads service `SERVICE`, at `URL`; `ensure_service` starts it where nothing
answers, and `restart` replaces every running service with a given number of fresh ones.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

import a11
import numpy as np
from a11 import status as a11_status

import baselines
from baselines import container
from baselines.msgnav import runner
from agent import sim as sim_package
from agent import state as episode_state
from agent.sim import assets, backface, sim

#: Where service 0 answers; service ``k`` answers on the port ``k`` past it.
BASE_URL = os.environ.get("PERCEPTION_URL", "http://127.0.0.1:8770")
#: Services a host runs at most. A batch runs one per worker, up to this many, and its worker
#: ``i`` reads service ``i`` modulo that number.
SERVICES = int(os.environ.get("PERCEPTION_SERVICES", "1"))
#: The service this process reads; `agent.runs.batch` sets it for each worker.
SERVICE = int(os.environ.get("PERCEPTION_SERVICE", "0"))
_BASE, _BASE_PORT = BASE_URL.rsplit(":", 1)
#: Every service's container name starts with it.
CONTAINER_PREFIX = "pacednav-msgnav-perception"


def service_url(service: int) -> str:
    """Where service ``service`` answers."""
    return f"{_BASE}:{int(_BASE_PORT.split('/', 1)[0]) + service}"


def container_name(service: int) -> str:
    """Service ``service``'s container name."""
    return CONTAINER_PREFIX + (f"-{service}" if service else "")


URL = service_url(SERVICE)
CONTAINER = container_name(SERVICE)
#: Seconds the service gets to load its models after its container starts.
START_TIMEOUT_S = 600.0
#: Seconds one capture's request may take.
REQUEST_TIMEOUT_S = 120.0
#: Settings over ``cfg/eval_hm3d.yaml``: the detector weights `container.CACHE` keeps, and objects
#: kept out to `sim_package.VIEW_RADIUS_M`, the widest range any rig's depth reaches, past MSGNav's 3.5 m;
#: a capture's own `view_radius_m` cuts its depth shorter on a narrower rig.
OVERRIDES = {
    "perception": "detector",
    "yolo_model_name": "/cache/yolov8x-world.pt",
    "sam_model_name": "/cache/sam_l.pt",
    "scene_graph": {"obj_include_dist": sim_package.VIEW_RADIUS_M},
}


def healthy(url: str = URL) -> bool:
    """Whether the service at ``url`` answers its health check."""
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=2.0) as reply:
            return reply.status == 200
    except (urllib.error.URLError, OSError):
        return False


def ensure_service() -> None:
    """Start this process's perception container where `URL` does not answer, and wait for its
    models.

    A container another process started under `CONTAINER` is waited for, not started again.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` when the service does not answer within
            `START_TIMEOUT_S`.
    """
    if healthy():
        return
    _start(SERVICE)
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if healthy():
            return
        time.sleep(2.0)
    raise a11.Status(
        code=a11.StatusCode.FAILED_PRECONDITION,
        message=f"YOLO-World + SAM perception did not answer on {URL}; see `docker logs {CONTAINER}`",
    ).to_exception()


def restart(count: int) -> list[str]:
    """Remove every running perception container and start services ``0`` to ``count - 1``
    without waiting for their models; return the names removed.

    A worker's `ensure_service` waits for its own service to answer.
    """
    names = subprocess.run(
        ["docker", "ps", "-a", "--filter", f"name=^{CONTAINER_PREFIX}", "--format", "{{.Names}}"],
        capture_output=True, text=True, check=False,
    ).stdout.split()
    if names:
        subprocess.run(
            ["docker", "rm", "-f", *names],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
        )
    for service in range(count):
        _start(service)
    return names


def _start(service: int) -> None:
    """``docker run -d`` service ``service``'s container on the ``service``-th device
    `container.gpu_split` lists for perception, wrapping around."""
    named = container.gpu_split()[1].strip('"')
    devices = (named.removeprefix("device=").split(",") if named.startswith("device=")
               else sorted(container.gpu_ids(named)))
    baselines.apply_patch(runner.SOURCE)
    container.CACHE.mkdir(parents=True, exist_ok=True)
    (container.CACHE / "perception_override.yaml").write_text(json.dumps(OVERRIDES, indent=2))
    port = service_url(service).rsplit(":", 1)[-1].split("/", 1)[0]
    subprocess.run(
        [
            "docker", "run", "-d", "--rm", "--name", container_name(service),
            "--gpus", f'"device={devices[service % len(devices)]}"',
            "--network", "host", "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/cache",
            "-v", f"{runner.SOURCE}:/opt/msgnav:ro",
            "-v", f"{assets.ASSET_ROOT.resolve()}:/hm3d:ro",
            "-v", f"{container.CACHE}:/cache",
            container.IMAGE,
            "python", "perception_service.py", "-cf", "cfg/eval_hm3d.yaml",
            "-o", "/cache/perception_override.yaml", "--port", port,
        ],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
    )


def _post(path: str, body: bytes, content_type: str) -> bytes:
    request = urllib.request.Request(
        f"{URL}{path}", data=body, headers={"Content-Type": content_type}, method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_S) as reply:
            return reply.read()
    except urllib.error.HTTPError as exc:
        raise a11.Status(
            code=a11.StatusCode.UNAVAILABLE,
            message=f"YOLO-World + SAM perception failed: {exc.read().decode(errors='replace')}",
        ).to_exception() from exc
    except (urllib.error.URLError, OSError) as exc:
        raise a11.Status(
            code=a11.StatusCode.UNAVAILABLE, message=f"YOLO-World + SAM perception unreachable: {exc}",
        ).to_exception() from exc


def detector(episode_id: str, state: episode_state.EpisodeState) -> sim.Detect:
    """The `sim.Detect` one episode's captures read their objects through.

    Node ids carry the service's session for the episode, so a scene graph the service
    rebuilt after a restart names no object an earlier one named.
    """
    ensure_service()
    glb = backface.patched_paths(state.house)["glb"]
    scene_dir = str(Path(container.container_path(glb)).parent)
    hfov = sim_package.CAMERA_RIGS[state.live.camera_rig].hfov_deg
    class_set = container.CLASS_SET

    def detect(rgb: np.ndarray, depth: np.ndarray, pose: np.ndarray,
               position: list[float]) -> sim.Detections:
        body = io.BytesIO()
        np.savez(
            body,
            episode=np.array(episode_id), scene_dir=np.array(scene_dir),
            rgb=np.ascontiguousarray(rgb, dtype=np.uint8), depth=depth.astype(np.float32),
            cam_pose=pose.astype(np.float64), position=np.array(position, dtype=np.float64),
            hfov=np.array(hfov), view_radius_m=np.array(sim_package.CAMERA_RIGS[state.live.camera_rig].view_radius_m),
            class_set=np.array(class_set),
            extra_classes=np.array(list(state.live.vocabulary), dtype=str),
        )
        found = np.load(
            io.BytesIO(_post("/update", body.getvalue(), "application/octet-stream")),
            allow_pickle=False,
        )
        labels = found["labels"].tolist() if "labels" in found.files else []
        return sim.Detections(
            ids=found["ids"],
            categories=dict(zip(found["object_ids"].tolist(), found["names"].tolist())),
            prefix=f"msgnav_{found['session'].item()}_",
            added=frozenset(state.live.detected),
            labels={
                object_id: joined.split("|")
                for object_id, joined in zip(found["object_ids"].tolist(), labels)
            },
        )

    return detect


def release(episode_id: str) -> bool:
    """Drop the service's scene graph for one episode. False where it held none or is down."""
    if not healthy():
        return False
    try:
        reply = _post(
            "/release", json.dumps({"episode": episode_id}).encode(), "application/json"
        )
    except a11_status.StatusException:
        return False
    return bool(json.loads(reply).get("released"))

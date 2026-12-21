"""Play a containerised baseline on one HM3D-Live benchmark episode.

A `baselines.Method` names a baseline's source tree; MSGNav (`baselines.msgnav.runner`) and 3D-Mem (`baselines.mem3d.runner`)
are the two. Both run in the MSGNav image, which carries their shared runtime. Every model
call the method makes reaches an OpenAI-compatible bridge on the host, which answers it
through the batch's provider headers, so `codex` and `claude_code` serve each method as they
serve every other.

The method streams each pose it stands at, with the headings it observes from, as a line of
``trajectory_<key>.jsonl``, and in a GOAT-Bench run a line closing each subtask with its stop
reason. `stream` replays every line into the episode with the episode's own sensors as it
lands, so the dashboard follows the run live. The method's own stop calls `engine.finish`,
which scores the final pose with the scorer every method shares. A subtask closes on any
stop, as a stall or budget closes a model's subtask, and `chains.score_episode` scores each from
its start.
"""

from __future__ import annotations

import asyncio
import contextlib
import functools
import json
import math
import os
import subprocess
import time
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import a11
import uvicorn
from filelock import FileLock, Timeout
from a11.sdk import interact_with_llm as llm_router
from a11.sdk import llm
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

import baselines
from agent import benchmarks, engine, sim as sim_package, types
from agent.records import repository
from agent.sim import world
from agent import state as episode_state
from agent.records import store as episode_store
from agent.actions import provider
from agent.actions.play_episode_schema import PlaySummary
from agent.episode import verbs
from agent.benchmarks import chains, goat, hm3d, metrics
from agent.sim import assets, backface, session, sim
from agent.records.store import EpisodeStore

#: The GOAT-Bench evaluation a method runs, before ``-o``, over the test set `test_set` writes.
SCRIPT = ("python", "run_goatbench_evaluation.py", "-cf", "cfg/eval_goatbench.yaml")
IMAGE = os.environ.get("BASELINE_IMAGE", "pacednav/msgnav")
#: The ``docker run --gpus`` values the method runs and the perception service take; unset, the
#: service takes the host's last GPU and the runs every other one. `gpu_split` checks them.
RUN_GPUS = os.environ.get("RUN_GPUS", "")
PERCEPTION_GPUS = os.environ.get("PERCEPTION_GPUS", "")
#: Model downloads (CLIP, YOLO-World and SAM weights) every method's container keeps across runs.
CACHE = episode_state.DATA_ROOT / "msgnav_cache"
MAX_TOKENS = 4096
#: Seconds between reads of the streamed trajectory.
POLL_S = 2.0
#: The lock one container under ``detector`` perception holds on each run GPU. Its detector, SAM
#: and CLIP take about 9 GB of GPU memory, so two on one 24 GB card exceed it.
DETECTOR_LOCK = CACHE / "detector-{gpu}.lock"
#: The ``class_set`` the detector takes: ScanNet-200's class list, as in the papers.
CLASS_SET = "scannet200"
#: Longest side of each frame a method sends the model; the other keeps the sensor's aspect.
PROMPT_SIDE = 512


def overrides(
    scene_dir: str, config: str, rig: sim_package.CameraRig, success_m: float,
) -> dict[str, Any]:
    """Settings over a method's own evaluation config for one run inside the container.

    The method runs its own YOLO-World and SAM, with weights kept in `CACHE`, prompted with
    `CLASS_SET`. The sensors are the episode's ``rig``: its height, field of
    view, resolution and downward tilt. A rig whose view misses the floor under the body also
    sweeps each step's headings pitched `sim_package.LOOK_PITCH_DEGREES` down, the challenge's
    ``look_down``, before the level ones. Depth pixels past
    the rig's `view_radius_m` horizontally reach neither the scene graph nor its stored views.
    Frames reach the model at most `PROMPT_SIDE` pixels on their longer side. The method's own
    ``success`` verdict uses ``success_m``: `chains.SUCCESS_DISTANCE_M`. The method approaches a found target to
    observe it from `benchmarks.APPROACH_STANDOFF_M`, the standoff agent-graph's approach takes, in
    place of its own 1.5 m. An episode keeps its memory across subtasks.
    """
    rows, columns = rig.resolution
    scale = PROMPT_SIDE / max(rows, columns)
    return {
        "exp_name": "out",
        "output_parent_dir": "/work",
        "test_data_dir": "/work/episodes",
        "scene_data_path": "/hm3d",
        "scene_dir": scene_dir,
        "scene_dataset_config_path": config,
        "perception": "detector",
        "class_set": CLASS_SET,
        "yolo_model_name": "/cache/yolov8x-world.pt",
        "sam_model_name": "/cache/sam_l.pt",
        "camera_height": rig.height_m,
        "camera_tilt_deg": -rig.tilt_down_deg,
        "img_width": columns,
        "img_height": rows,
        "hfov": rig.hfov_deg,
        "down_view_tilt_deg": 0.0 if rig.sees_feet else sim_package.LOOK_PITCH_DEGREES,
        "view_radius_m": rig.view_radius_m,
        "prompt_w": round(columns * scale),
        "prompt_h": round(rows * scale),
        "save_visualization": False,
        "success_distance": success_m,
        "planner": {"final_observe_distance": benchmarks.APPROACH_STANDOFF_M},
        "clear_up_memory_every_subtask": False,
    }


def test_set(state: episode_state.EpisodeState) -> dict[str, Any]:
    """A benchmark episode as the GOAT-Bench scene file a method reads: one episode at its
    start whose tasks are its played subtasks' categories, and each category's goals.

    A GOAT-Bench episode is its own episode with its played subtasks' tasks, beside its
    scene's goals.

    An HM3D episode reads its category's child categories off its first goal, so every goal
    carries the children its episode lists. Subtask ``i`` of the method's run is the
    episode's ``i``-th played subtask.
    """
    played_ref = state.benchmark_episode
    assert played_ref is not None
    split, scene = played_ref.split, state.house.split("-", 1)[-1]
    if played_ref.benchmark == "goat":
        raw = goat.episode(split, state.house, played_ref.index)
        return {
            "episodes": [{**raw, "tasks": [
                raw["tasks"][subtask.episode]
                for subtask in state.subtasks if not subtask.unplayed
            ]}],
            "goals": goat.scene_file(split, state.house)["goals"],
        }
    played = [subtask for subtask in state.subtasks if not subtask.unplayed]
    raws = [hm3d.episode(split, state.house, subtask.episode) for subtask in played]
    opening = hm3d.episode(split, state.house, state.subtasks[0].episode)
    goals: dict[str, list[dict[str, Any]]] = {}
    for raw in raws:
        children = list(raw.get("children_object_categories") or [])
        for category in (raw["object_category"], *children):
            found = hm3d.scene_file(split, state.house)["goals_by_category"].get(
                f"{scene}.basis.glb_{category}", []
            )
            goals.setdefault(f"{scene}.basis.glb_{category}", [
                {**goal, "children_object_categories": []} for goal in found
            ])
        for goal in goals[f"{scene}.basis.glb_{raw['object_category']}"]:
            goal["children_object_categories"] = sorted(
                {*goal["children_object_categories"], *children}
            )
    return {
        "episodes": [{
            "episode_id": f"{split}-{played_ref.index}",
            "scene_id": opening["scene_id"],
            "start_position": opening["start_position"],
            "start_rotation": opening["start_rotation"],
            "tasks": [[raw["object_category"], "object", None] for raw in raws],
        }],
        "goals": {key: found for key, found in goals.items() if found},
    }


def _image_block(url: str) -> dict[str, Any]:
    """An OpenAI ``data:`` image URL as A11's neutral image part, ``data`` and ``mime_type``,
    which every backend reads: `llm.normalize_interaction` for Codex and Claude, an
    ``image_url`` part for the OpenAI chat route, which drops an Anthropic ``source`` block.

    MSGNav labels its PNG frames ``image/jpeg``, so the media type comes from the bytes.
    """
    data = url.split(",", 1)[-1]
    media_type = "image/png" if data.startswith("iVBOR") else "image/jpeg"
    return {"type": "image", "data": data, "mime_type": media_type}


def question(messages: list[dict[str, Any]]) -> llm.Interaction:
    """One OpenAI chat request as a user turn carrying its system prompt."""
    system: list[str] = []
    content: list[dict[str, Any]] = []
    for message in messages:
        parts = message.get("content") or []
        if isinstance(parts, str):
            parts = [{"type": "text", "text": parts}]
        if message.get("role") == "system":
            system.extend(part.get("text", "") for part in parts)
            continue
        for part in parts:
            if part.get("type") == "image_url":
                content.append(_image_block(part["image_url"]["url"]))
            else:
                content.append({"type": "text", "text": part.get("text", "")})
    return llm.Interaction(
        role=llm.Role.USER,
        content=[a11.to_chunk({"role": "user", "content": content})],
        system_instructions=[a11.to_chunk("\n\n".join(system))] if system else [],
    )


async def complete(
    headers: dict[str, str], asked: llm.Interaction, sampling: dict[str, float]
) -> tuple[str, list[llm.Interaction]]:
    """Answer one tool-free question through the provider ``headers`` name.

    Each question opens a session of its own; a Codex one is ephemeral, so no thread is saved.
    An OpenRouter question carries the method's own ``sampling`` and the provider pin of
    `provider.OPENROUTER_PLAY`.
    """
    name = (
        headers.get(llm.LlmHeaders.PROVIDER.value)
        or provider.environment(llm.LlmHeaders.PROVIDER.value)
    ).strip().casefold().replace("-", "_")
    call = a11.Action(
        llm_router.INTERACT_WITH_LLM_SCHEMA, handler=llm_router.interact_with_llm
    )
    for header, value in headers.items():
        if value:
            call.set_header(header, value)
    call.set_header(llm.LlmHeaders.ALLOWED_LLM_ACTIONS.value, "")
    call.run()
    said: list[str] = []
    replies: list[llm.Interaction] = []

    async def read_text() -> None:
        async for piece in call["text_output"]:
            said.append(piece)

    async def read_interactions() -> None:
        async for interaction in call["new_interactions"]:
            replies.append(interaction)

    async def drain(port: str) -> None:
        async for _ in call[port]:
            pass

    await call["interactions"].put(asked)
    await call["interactions"].finalize()
    await call["config"].finalize({
        **provider.reasoning_config(name, MAX_TOKENS),
        **({"ephemeral": True} if name == "codex" else {}),
        **(
            {**sampling, "provider": provider.OPENROUTER_PLAY["provider"]}
            if name == "openrouter" else {}
        ),
    })
    await call["tools"].close()
    await asyncio.gather(
        read_text(), read_interactions(), drain("thoughts"), drain("event_stream")
    )
    await call.wait()
    return "".join(said).strip(), replies


class Bridge:
    """An OpenAI ``/v1/chat/completions`` endpoint on 127.0.0.1 for one episode's run.

    Each request is one provider session. Every question and reply is kept in ``history``, the
    episode's conversation record. After each call ``record`` takes the call count, the model
    and the total usage, and is written to ``marker``, which the episode row reads tokens from.
    Each answered prompt is one of the episode's `EpisodeState.model_tool_call_rounds`.

    ``boundaries`` holds, for each subtask the method has closed, the length of ``history`` when
    it closed. A method writes a subtask's stop line to ``out`` before it asks anything of the
    next, so each call first counts the stop lines written by then.
    """

    def __init__(
        self, episode_id: str, headers: dict[str, str], marker: Path, record: dict[str, Any],
        out: Path | None = None,
    ) -> None:
        self.episode_id = episode_id
        self.headers = headers
        self.marker = marker
        self.record = record
        self.out = out
        self.history: list[llm.Interaction] = []
        self.boundaries: list[int] = []
        self.calls = 0
        app = Starlette(routes=[
            Route("/v1/chat/completions", self._chat, methods=["POST"]),
        ])
        self.server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning")
        )
        # The worker's event loop keeps SIGINT and SIGTERM, which cancel its play.
        self.server.capture_signals = contextlib.nullcontext
        self._task: asyncio.Task[None] | None = None

    async def __aenter__(self) -> Bridge:
        self._task = asyncio.create_task(self.server.serve())
        while not self.server.started:
            if self._task.done():
                await self._task
            await asyncio.sleep(0.05)
        return self

    async def __aexit__(self, kind: type[BaseException] | None, *_exc: object) -> None:
        """Stop serving; a play ending on an exception also cancels the model calls in flight."""
        self.server.should_exit = True
        if kind is not None:
            self.server.force_exit = True
            for task in self.server.server_state.tasks:
                task.cancel()
        if self._task is not None:
            await self._task

    @property
    def url(self) -> str:
        port = self.server.servers[0].sockets[0].getsockname()[1]
        return f"http://127.0.0.1:{port}/v1"

    def boundary(self, closed: int) -> int:
        """The length of ``history`` when the method closed its subtask ``closed``, counting
        from 0; the length now where no later call has arrived since."""
        self._mark_closed()
        return self.boundaries[closed] if closed < len(self.boundaries) else len(self.history)

    def _mark_closed(self) -> None:
        found = sorted(self.out.glob("trajectory_*.jsonl")) if self.out is not None else []
        closed = found[0].read_text().count('"stop_reason"') if found else 0
        while len(self.boundaries) < closed:
            self.boundaries.append(len(self.history))

    async def _chat(self, request: Request) -> JSONResponse:
        body = await request.json()
        self._mark_closed()
        asked = question(body.get("messages") or [])
        if not self.history:
            asked.id = episode_store.conversation_id(
                self.episode_id, episode_store.new_run_id()
            )
        try:
            sampling = {k: body[k] for k in ("temperature", "top_p") if k in body}
            text, replies = await complete(self.headers, asked, sampling)
        except Exception as exc:  # noqa: BLE001 -- the method retries a failed call itself
            return JSONResponse({"error": {"message": str(exc)}}, status_code=502)
        self.history.extend([asked, *replies])
        self.calls += 1
        self.record["calls"] = self.calls
        engine.record_model_tool_call_rounds(self.episode_id, self.calls)
        self.record["model"] = episode_store.model_of(self.history) or self.record["model"]
        self.record["usage"] = (
            episode_store.total_usage_of(self.history).model_dump(mode="json")
        )
        episode_state.write_atomic(self.marker, json.dumps(self.record, indent=2))
        try:
            await EpisodeStore().record_conversation(self.episode_id, self.history)
        except Exception:  # noqa: BLE001 -- episode state remains authoritative
            pass
        return JSONResponse({
            "id": f"chatcmpl-{uuid.uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": episode_store.model_of(replies) or body.get("model", ""),
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }],
        })


def container_path(path: str) -> str:
    """Where a file under `backface.ROOT` appears inside the container."""
    return f"/hm3d/{Path(path).relative_to(backface.ROOT)}"


@functools.cache
def host_gpus() -> tuple[str, ...]:
    """The host's GPU indices, as ``nvidia-smi`` lists them."""
    listed = subprocess.run(
        ["nvidia-smi", "--query-gpu=index", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return tuple(line.strip() for line in listed.stdout.splitlines() if line.strip())


def gpu_ids(value: str) -> set[str]:
    """The host GPU indices a ``docker run --gpus`` value names: ``all``, a count, or devices."""
    value = value.strip().strip('"')
    if value == "all":
        return set(host_gpus())
    if value.isdigit():
        return set(host_gpus()[:int(value)])
    return {one.strip() for one in value.removeprefix("device=").split(",") if one.strip()}


def gpu_split() -> tuple[str, str]:
    """The ``--gpus`` values of the method runs and of the perception service, never sharing one.

    Unset, the service takes the host's last GPU and the runs every other one.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` where the two would share a GPU, as
            `RUN_GPUS` and `PERCEPTION_GPUS` set them or as a host with one GPU leaves them.
    """
    gpus = host_gpus()
    perception = PERCEPTION_GPUS or (f'"device={gpus[-1]}"' if gpus else "")
    runs = RUN_GPUS or f'"device={",".join(one for one in gpus if one not in gpu_ids(perception))}"'
    shared = gpu_ids(runs) & gpu_ids(perception)
    if not gpu_ids(runs) or not gpu_ids(perception) or shared:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=(
                f"Baseline runs ({runs or 'none'}) and the perception service"
                f" ({perception or 'none'}) need separate GPUs; host GPUs: {list(gpus)}."
                " Set RUN_GPUS and PERCEPTION_GPUS apart."
            ),
        ).to_exception()
    return runs, perception


def docker_command(
    method: baselines.Method, state: episode_state.EpisodeState, work: Path, name: str,
    bridge_url: str, model: str, gpus: str,
) -> list[str]:
    """``docker run`` for one run of ``method`` writing into ``work`` on ``gpus``, the
    ``--gpus`` value `detector_turn` gave it.

    The container reads the scene through `backface.patched_paths`, as every other method's
    `sim.Scene` does: the patched mirror at ``/hm3d``, and `assets.ASSET_ROOT` and each folder
    the mirror's links finally resolve to at its own path. It moves on the navmesh baked for the
    episode's body, `sim.body_navmesh_path`, from `sim.NAVMESH_DIR` at ``/navmesh``. A
    GOAT-Bench episode reads its split's goal pictures, `chains.GOAL_PICTURES`, at
    ``/goal_pictures``, the pictures an image task shows every method.
    """
    baselines.apply_patch(method.source)
    paths = backface.patched_paths(state.house)
    linked = sorted({str(Path(paths[key]).resolve().parent) for key in backface.LINKED})
    settings = overrides(
        str(Path(container_path(paths["glb"])).parent),
        container_path(paths["scene_dataset_config"]),
        sim_package.CAMERA_RIGS[state.live.camera_rig],
        chains.SUCCESS_DISTANCE_M,
    )
    navmesh = sim.body_navmesh_path(world.scene_id(state.dataset, state.house), state.body)
    settings["navmesh_path"] = f"/navmesh/{navmesh.name}"
    (work / "override.yaml").write_text(json.dumps(settings, indent=2))
    CACHE.mkdir(parents=True, exist_ok=True)
    env = method.name.upper()
    pictures = (
        chains.GOAL_PICTURES / state.benchmark_episode.split
        if state.benchmark_episode is not None and state.benchmark_episode.benchmark == "goat"
        else None
    )
    return [
        "docker", "run", "--rm", "--name", name, "--gpus", gpus, "--network", "host",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/cache", "-e", f"{env}_BASE_URL={bridge_url}",
        "-e", f"{env}_API_KEY=bridge", "-e", f"{env}_MODEL={model or 'bridge'}",
        "-v", f"{method.source}:/opt/{method.name}:ro", "-w", f"/opt/{method.name}",
        "-v", f"{backface.ROOT}:/hm3d:ro",
        "-v", f"{assets.ASSET_ROOT}:{assets.ASSET_ROOT}:ro",
        *(argument for folder in linked for argument in ("-v", f"{folder}:{folder}:ro")),
        "-v", f"{sim.NAVMESH_DIR}:/navmesh:ro",
        "-v", f"{work}:/work",
        "-v", f"{CACHE}:/cache",
        *(("-v", f"{pictures}:/goal_pictures:ro", "-e", "GOAL_PICTURES=/goal_pictures")
          if pictures is not None else ()),
        IMAGE,
        *SCRIPT,
        "-o", "/work/override.yaml",
    ]


@contextlib.asynccontextmanager
async def detector_turn() -> AsyncIterator[str]:
    """Yield the ``--gpus`` value a run plays on, holding that GPU's `DETECTOR_LOCK` while the
    run plays.

    A run takes the first run GPU whose lock is free; a waiting run polls every `POLL_S`
    seconds, so its worker's event loop keeps running.
    """
    runs = gpu_split()[0]
    CACHE.mkdir(parents=True, exist_ok=True)
    locks = {gpu: FileLock(str(DETECTOR_LOCK).format(gpu=gpu)) for gpu in sorted(gpu_ids(runs))}
    while True:
        for gpu, lock in locks.items():
            try:
                lock.acquire(timeout=0)
            except Timeout:
                continue
            try:
                yield f'"device={gpu}"'
            finally:
                lock.release()
            return
        await asyncio.sleep(POLL_S)


async def run_container(command: list[str], name: str, log: Path) -> int:
    """Run the method to completion, its output appended to ``log``; kill it on cancellation."""
    with log.open("ab") as out:
        process = await asyncio.create_subprocess_exec(
            *command, stdout=out, stderr=asyncio.subprocess.STDOUT
        )
        try:
            return await process.wait()
        except asyncio.CancelledError:
            killer = await asyncio.create_subprocess_exec(
                "docker", "kill", name,
                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
            )
            await killer.wait()
            raise


def route(
    scene: sim.Scene, start: list[float], end: list[float]
) -> tuple[float, list[list[float]]]:
    """Geodesic metres between two poses a method stood at, and the route's points past
    ``start``.

    A method walks a prefix of the navmesh's shortest route towards its target, so that route
    is the ground it covered. Where no route joins the poses, the chord and ``end`` alone
    stand in.
    """
    found = scene.path(start, end)
    if not found["found"]:
        return math.dist(start[:3], end[:3]), [list(end)]
    corners = [list(point) for point in found["points"][1:-1]]
    return float(found["length_m"]), [*corners, list(end)]


def walk_turns(
    rotation: list[float] | None, points: list[list[float]]
) -> tuple[float, list[float] | None]:
    """Degrees of yaw a body facing ``rotation`` turns to walk ``points`` leg by leg, and the
    rotation it faces on the last leg; legs under 1 cm turn nothing."""
    heading = sim_package.heading_of(rotation)
    turned = 0.0
    for before, after in zip(points, points[1:]):
        across, along = after[0] - before[0], after[2] - before[2]
        if math.hypot(across, along) < 0.01:
            continue
        leg = math.atan2(across, along)
        if heading is not None:
            turned += abs(math.degrees((leg - heading + math.pi) % (2.0 * math.pi) - math.pi))
        heading = leg
    return turned, rotation if heading is None else sim_package.coeffs_of(heading)


def _decision(step: dict[str, Any]) -> str:
    """The method's choice at a pose as its prompt names it: ``frontier 3``, ``object 12``."""
    chosen = step.get("decision")
    if not chosen:
        return "keep the earlier target"
    return f"{chosen['target_type']} {chosen['choice']}"


def follow(method: baselines.Method, episode_id: str, number: int, step: dict[str, Any]) -> bool:
    """Replay the method's step ``number`` into the episode; False once the action limit stops
    it.

    The step is one ``<name>_step`` record (`GraphState.calling`) of the method's own
    actions, its result a line for each: the geodesic metres moved from the last pose, whose
    route points extend the trail, the one action that costs a step; the headings it
    captured, each a capture whose last archives RGB and depth frames; and the
    target its model chose. Turns count their yaw onto each leg of the route walked
    (`walk_turns`) and between consecutive headings, and tilts the pitch between consecutive
    views, from level and back to it. The replay stops where the
    task's motion reaches `metrics.action_limit`, as `metrics.require_actions_left` stops
    every other method.
    """
    def change(state: episode_state.EpisodeState) -> bool:
        if metrics.actions_in_task(state) >= metrics.action_limit(state):
            return False
        with state.graph.calling(f"{method.name}_step"):
            scene = session.scene_for(state.dataset, state.house, state.live.camera_rig, state.body)
            position = scene.snap([float(value) for value in step["position"]])
            if not all(math.isfinite(value) for value in position):
                position = [float(value) for value in step["position"]]
            start = list(state.live.position or position)
            moved, points = route(scene, start, position)
            grids = world.live_map_grids(state.dataset, state.house, state.body)
            state.live.position = position
            state.live.floor_index = sim.floor_for(grids, position[1])
            because = f"{method.label} step {number}"
            if moved > 0.0:
                turned, state.live.rotation = walk_turns(state.live.rotation, [start, *points])
                state.live.turned(turned)
                state.graph.walked(moved)
                state.live.pose_history.extend(points)
                state.graph.spend(
                    "move", f"moved {moved:.2f} m", because=because,
                    pose=state.live.position, heading=verbs.facing(state),
                    capture=state.live.captures, trail=len(state.live.pose_history),
                )
            views = step.get("views") or []
            pitches = step.get("view_pitches_deg") or [0.0] * len(views)
            # `look` charges each pitched capture down and back; a sweep tilts once each way.
            pitched = state.live.pitched_deg
            travel = sum(
                abs(after - before) for before, after in zip([0.0, *pitches], [*pitches, 0.0])
            )
            for index, (rotation, pitch) in enumerate(zip(views, pitches)):
                last = index == len(views) - 1
                state.live.turned(sim_package.yaw_between(state.live.rotation, rotation))
                state.live.rotation = [float(value) for value in rotation]
                verbs.look(
                    state, episode_id, record=False, pitch_degrees=pitch, rebuild_topology=last,
                    preview=last, reason=because,
                )
            state.live.pitched_deg = round(pitched + travel, 3)
            if views:
                state.graph.spend(
                    "observe", f"observed {len(views)} headings", steps=0,
                    because=because, pose=state.live.position, heading=verbs.facing(state),
                    capture=state.live.captures, trail=len(state.live.pose_history),
                )
            else:
                rotation = [float(value) for value in step["rotation"]]
                state.live.turned(sim_package.yaw_between(state.live.rotation, rotation))
                state.live.rotation = rotation
            if "decision" in step:
                state.graph.spend(
                    "choose", _decision(step), steps=0, because=because,
                    pose=state.live.position, heading=verbs.facing(state),
                    capture=state.live.captures, trail=len(state.live.pose_history),
                )
        return True

    return bool(repository.episodes.update(episode_id, change).result)


async def stream(
    method: baselines.Method, episode_id: str, out: Path, container: asyncio.Task[int], *,
    bridge: Bridge | None = None,
) -> None:
    """Replay each pose the method streams as it lands.

    Replays run on the event loop's thread, which holds habitat-sim's GL context, and yield
    between poses so the bridge keeps answering the method. The container's exit is read
    before each pass, so the pass after it drains every line.

    A line carrying ``stop_reason`` closes the active subtask through `engine.finish`, as
    `baselines.Method.closed_by` names its reason. Poses a subtask streams past its action limit are not
    replayed; the next subtask's first pose walks from where the replay stopped to where the
    method stands.

    Each closed subtask's slice of the conversation ends at ``bridge``'s boundary for it, so its
    tokens and calls are its own (`engine.record_subtask_conversation`).
    """
    replayed = 0
    spent = False
    closed = 0
    if bridge is not None:
        engine.record_subtask_conversation(episode_id, 0)
    while True:
        exited = container.done()
        found = sorted(out.glob("trajectory_*.jsonl"))
        lines = found[0].read_text().split("\n")[:-1] if found else []
        for line in lines[replayed:]:
            step = json.loads(line)
            if "stop_reason" in step:
                active = (
                    repository.episodes.read_state(episode_id).active_subtask
                    if bridge is not None else None
                )
                engine.finish(
                    episode_id, f"{method.label}: {step['stop_reason']}", [],
                    require_approach=False, closed_by=method.closed_by(step["stop_reason"]),
                )
                if bridge is not None:
                    engine.record_subtask_conversation(
                        episode_id, bridge.boundary(closed), active
                    )
                closed += 1
                spent = False
            elif not spent and not follow(method, episode_id, replayed, step):
                spent = True
            replayed += 1
            await asyncio.sleep(0)
        if exited:
            return
        await asyncio.sleep(POLL_S)


async def play(
    method: baselines.Method, episode_id: str, headers: dict[str, str], *, method_type: str,
) -> PlaySummary:
    """Run ``method`` on the episode, replay its trajectory, and finish on its own stop.

    `baselines.Method.stop_reason` is the method's stop, as `finish` is a model's. Any other
    end -- its step limit, a failed model or planner call, `metrics.MAX_ACTIONS` -- leaves
    the episode unfinished, as a model run that stops without `finish` is.
    """
    with repository.episodes.running(episode_id):
        return await _play(method, episode_id, headers, method_type=method_type)


def play_own_budget(episode_id: str) -> None:
    """Let a baseline's episode play to its method's own step budget: its robot actions are
    counted and reported, and no task stops or fails at `metrics.MAX_ACTIONS`
    (`EpisodeState.actions_unlimited`)."""
    def change(state: episode_state.EpisodeState) -> None:
        state.actions_unlimited = True

    repository.episodes.update(episode_id, change)


async def _play(
    method: baselines.Method, episode_id: str, headers: dict[str, str], *, method_type: str,
) -> PlaySummary:
    state = repository.episodes.read_state(episode_id)
    if state.benchmark_episode is None:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=f"{method_type} plays HM3D-Live episodes opened from a benchmark episode",
        ).to_exception()
    if not method.caps_actions:
        play_own_budget(episode_id)
    directory = episode_state.episode_dir(episode_id) / "dashboard"
    work = directory / method.name
    (work / "episodes").mkdir(parents=True, exist_ok=True)
    scene_hash = state.house.split("-", 1)[-1]
    (work / "episodes" / f"{scene_hash}.json").write_text(json.dumps(test_set(state)))
    marker = directory / f"{method_type}.json"
    model = headers.get(llm.LlmHeaders.MODEL.value, "")
    record: dict[str, Any] = {"type": method_type, "model": model}
    episode_state.write_atomic(marker, json.dumps(record, indent=2))
    name = f"{method.name}-{uuid.uuid4().hex[:12]}"
    async with detector_turn() as gpus, Bridge(
        episode_id, headers, marker, record, work / "out",
    ) as bridge:
        command = docker_command(method, state, work, name, bridge.url, model, gpus)
        container = asyncio.create_task(
            run_container(command, name, work / f"{method.name}.log")
        )
        try:
            await stream(method, episode_id, work / "out", container, bridge=bridge)
        finally:
            if not container.done():
                container.cancel()
                await asyncio.gather(container, return_exceptions=True)
    code = None if container.cancelled() else container.result()
    found = sorted((work / "out").glob("trajectory_*.json"))
    if code != 0 or not found:
        raise a11.Status(
            code=a11.StatusCode.INTERNAL,
            message=(
                f"{method.label} exited {code} without a trajectory;"
                f" see {work / f'{method.name}.log'}"
            ),
        ).to_exception()
    summary = json.loads(found[0].read_text()) if found else {}
    record[method.name] = {
        key: summary[key]
        for key in (
            "stop_reason", "success", "goal_distance_m", "explore_dist_m", "gt_dist_m",
            "subtasks",
        )
        if key in summary
    }
    record[method.name]["steps"] = len(summary.get("steps", []))
    episode_state.write_atomic(marker, json.dumps(record, indent=2))
    reason = f"{method.label}: episode ended"
    if not repository.episodes.read_state(episode_id).finished:
        reason = f"{method.label} closed {len(summary.get('subtasks', []))} subtasks of the episode"
        repository.episodes.write_status(episode_id, running=False, error=reason)
    final = repository.episodes.read_state(episode_id)
    total = episode_store.total_usage_of(bridge.history)
    return PlaySummary(
        episode_id=episode_id,
        steps=final.graph.steps,
        rooms_visited=len(final.graph.visited_rooms),
        instruction=final.mission.instruction if final.mission else None,
        answered_step=final.mission.answered_step if final.mission else None,
        answer=reason,
        **total.model_dump(),
    )

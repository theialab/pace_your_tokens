"""MSGNav runs share the host's GPU through one detector turn."""

import asyncio
import gzip
import io
import json
import os
import signal
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from a11 import status as a11_status

from baselines import container
from baselines.msgnav import perception as msgnav_perception
from baselines.msgnav import runner
from agent import sim, types
from agent.runs import batch
from agent.benchmarks import hm3d
from agent.state import BenchmarkEpisode, EpisodeState, GraphState, LiveState, Mission, Subtask

#: The service client, which `conftest.no_detector_service` replaces on the module in each test.
DETECTOR = msgnav_perception.detector


async def test_one_detector_run_plays_on_each_run_gpu_at_a_time(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(container, "CACHE", tmp_path)
    monkeypatch.setattr(container, "DETECTOR_LOCK", tmp_path / "detector-{gpu}.lock")
    monkeypatch.setattr(container, "POLL_S", 0.01)
    monkeypatch.setattr(container, "gpu_split", lambda: ('"device=0,2"', '"device=1"'))
    order: list[str] = []
    played: dict[str, str] = {}

    async def play(name: str, hold_s: float) -> None:
        async with container.detector_turn() as gpus:
            played[name] = gpus
            order.append(f"{name} start")
            await asyncio.sleep(hold_s)
            order.append(f"{name} end")

    first = asyncio.create_task(play("first", 0.1))
    second = asyncio.create_task(play("second", 0.1))
    await asyncio.sleep(0.02)
    await asyncio.gather(play("third", 0.0), first, second)

    assert {played["first"], played["second"]} == {'"device=0"', '"device=2"'}
    assert order.index("second start") < order.index("first end")
    assert order.index("first end") < order.index("third start")


def _chain_state(tmp_path, monkeypatch):
    house = "00001-fakehouse"
    scene = house.split("-", 1)[1]
    content = tmp_path / "hm3d" / "val_unseen" / "content"
    content.mkdir(parents=True)

    def episode(category, children=()):
        return {
            "scene_id": f"hm3d/val/{house}/{scene}.basis.glb",
            "start_position": [1.0, 0.0, 2.0], "start_rotation": [0, 0, 0, 1],
            "object_category": category, "children_object_categories": list(children),
        }

    def goal(object_id):
        return {
            "object_category": object_id.rsplit("_", 1)[0], "object_id": object_id,
            "position": [0.0, 0.0, 0.0], "view_points": [],
        }

    raw = {
        "episodes": [episode("lamp table", ["side table"]), episode("bed"), episode("sink")],
        "goals_by_category": {
            f"{scene}.basis.glb_lamp table": [goal("lamp table_274")],
            f"{scene}.basis.glb_side table": [goal("side table_12")],
            f"{scene}.basis.glb_sink": [goal("sink_3")],
        },
    }
    with gzip.open(content / f"{scene}.json.gz", "wt") as handle:
        json.dump(raw, handle)
    monkeypatch.setattr(hm3d, "ROOT", tmp_path / "hm3d")
    hm3d.scene_file.cache_clear()
    subtasks = [
        Subtask(episode=0, mission=Mission(instruction="find a lamp table")),
        Subtask(episode=1, mission=Mission(instruction="find a bed"), skipped="unreachable"),
        Subtask(episode=2, mission=Mission(instruction="find a sink")),
    ]
    return EpisodeState(
        dataset="HM3D-Live",
        house=house,
        seed=1,
        benchmark_episode=BenchmarkEpisode(split="val_unseen", index=0),
        subtasks=subtasks,
        mission=subtasks[0].mission.model_copy(deep=True),
        live=LiveState(),
        graph=GraphState(location=""),
    )


def test_a_chain_reaches_msgnav_as_its_played_subtasks_in_order(monkeypatch, tmp_path) -> None:
    state = _chain_state(tmp_path, monkeypatch)
    scene = state.house.split("-", 1)[1]

    found = container.test_set(state)

    [episode] = found["episodes"]
    assert episode["tasks"] == [["lamp table", "object", None], ["sink", "object", None]]
    assert episode["start_position"] == [1.0, 0.0, 2.0]
    assert sorted(found["goals"]) == [
        f"{scene}.basis.glb_lamp table", f"{scene}.basis.glb_side table",
        f"{scene}.basis.glb_sink",
    ]
    assert found["goals"][f"{scene}.basis.glb_lamp table"][0]["children_object_categories"] == [
        "side table",
    ]
    assert found["goals"][f"{scene}.basis.glb_sink"][0]["children_object_categories"] == []


async def test_a_streamed_subtask_end_closes_the_active_subtask(monkeypatch, tmp_path) -> None:
    lines = [
        {"position": [0, 0, 0], "subtask": 0},
        {"position": [1, 0, 0], "subtask": 0},
        {"position": [2, 0, 0], "subtask": 0},
        {"subtask": 0, "stop_reason": "target confirmed"},
        {"position": [2, 0, 0], "subtask": 1},
        {"subtask": 1, "stop_reason": "step budget"},
    ]
    (tmp_path / "trajectory_scene_ep.jsonl").write_text(
        "".join(json.dumps(line) + "\n" for line in lines)
    )
    followed: list[int] = []
    finished: list[str] = []

    def follow(_method, _episode_id, number, _step):
        followed.append(number)
        return number != 1

    monkeypatch.setattr(container, "follow", follow)
    monkeypatch.setattr(
        container.engine, "finish", lambda _id, because, *_a, **_k: finished.append(because),
    )
    run = asyncio.get_running_loop().create_future()
    run.set_result(0)

    assert await container.stream(runner.METHOD, "episode", tmp_path, run) is None
    assert followed == [0, 1, 4]
    assert finished == ["MSGNav: target confirmed", "MSGNav: step budget"]


async def test_sigterm_cancels_a_play_waiting_on_a_model_call(monkeypatch, tmp_path) -> None:
    asked = asyncio.Event()

    async def complete(_headers, _asked, _sampling):
        asked.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(container, "complete", complete)

    async def play() -> None:
        async with container.Bridge("episode", {}, tmp_path / "marker.json", {}) as bridge:
            port = int(bridge.url.rsplit(":", 1)[1].split("/")[0])
            _reader, writer = await asyncio.open_connection("127.0.0.1", port)
            writer.write(
                b"POST /v1/chat/completions HTTP/1.1\r\nHost: bridge\r\n"
                b"Content-Type: application/json\r\nContent-Length: 16\r\n\r\n"
                b'{"messages": []}'
            )
            await writer.drain()
            await asyncio.Event().wait()

    task = asyncio.create_task(play())
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGTERM, task.cancel)
    try:
        await asyncio.wait_for(asked.wait(), 10)
        os.kill(os.getpid(), signal.SIGTERM)
        done, _pending = await asyncio.wait({task}, timeout=5)
    finally:
        loop.remove_signal_handler(signal.SIGTERM)
    assert done == {task}
    assert task.cancelled()


def test_a_level_rig_sweeps_down_and_a_tilted_one_does_not() -> None:
    def tilt(rig: str) -> float:
        return container.overrides(
            "scene", "config", sim.CAMERA_RIGS[rig], 0.25
        )["down_view_tilt_deg"]

    assert tilt("habitat") == tilt("stretch") == sim.LOOK_PITCH_DEGREES
    assert tilt("wide") == 0.0


def test_a_downward_sweep_counts_one_tilt_down_and_one_back(monkeypatch) -> None:
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=LiveState(position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0, 1.0]),
        graph=GraphState(location=""),
    )
    looked: list[float] = []

    def look(state, _episode_id, *, pitch_degrees=0.0, **_kwargs):
        looked.append(pitch_degrees)
        state.live.pitched(pitch_degrees)
        return state, None

    scene = SimpleNamespace(snap=lambda point: point, path=lambda *_: {"found": False})
    monkeypatch.setattr(container.session, "scene_for", lambda *_args: scene)
    monkeypatch.setattr(container.world, "live_map_grids", lambda *_args: [])
    monkeypatch.setattr(container.sim, "floor_for", lambda *_args: 0)
    monkeypatch.setattr(container.verbs, "look", look)
    monkeypatch.setattr(
        container.repository.episodes, "update",
        lambda _episode_id, change: SimpleNamespace(result=change(state)),
    )
    level = [0.0, 0.0, 0.0, 1.0]
    step = {
        "position": [0.0, 0.0, 0.0], "rotation": level, "views": [level] * 4,
        "view_pitches_deg": [-30.0, -30.0, 0.0, 0.0],
    }

    assert container.follow(runner.METHOD, "episode", 0, step)
    assert looked == [-30.0, -30.0, 0.0, 0.0]
    assert state.live.pitched_deg == 60.0


@pytest.mark.parametrize(
    ("runs", "perception", "split"),
    [
        ("", "", ('"device=0,1,2"', '"device=3"')),
        ('"device=2"', '"device=3"', ('"device=2"', '"device=3"')),
        ("", '"device=0"', ('"device=1,2,3"', '"device=0"')),
    ],
)
def test_the_runs_and_the_perception_service_hold_separate_gpus(
    monkeypatch, runs, perception, split,
) -> None:
    monkeypatch.setattr(container, "host_gpus", lambda: ("0", "1", "2", "3"))
    monkeypatch.setattr(container, "RUN_GPUS", runs)
    monkeypatch.setattr(container, "PERCEPTION_GPUS", perception)

    assert container.gpu_split() == split


@pytest.mark.parametrize(("runs", "gpus"), [("all", ("0", "1")), ("", ("0",))])
def test_a_shared_gpu_is_refused(monkeypatch, runs, gpus) -> None:
    monkeypatch.setattr(container, "host_gpus", lambda: gpus)
    monkeypatch.setattr(container, "RUN_GPUS", runs)
    monkeypatch.setattr(container, "PERCEPTION_GPUS", "")

    with pytest.raises(a11_status.StatusException, match="separate GPUs"):
        container.gpu_split()


def test_each_perception_service_has_its_own_port_and_container() -> None:
    script = "from baselines.msgnav import perception as p; print(p.URL, p.CONTAINER)"
    read = {
        service: subprocess.run(
            [sys.executable, "-c", script], capture_output=True, text=True, check=True,
            env={**os.environ, "PERCEPTION_SERVICE": service,
                 "PERCEPTION_URL": "http://127.0.0.1:8770"},
        ).stdout.split()
        for service in ("0", "2")
    }

    assert read["0"] == ["http://127.0.0.1:8770", "pacednav-msgnav-perception"]
    assert read["2"] == ["http://127.0.0.1:8772", "pacednav-msgnav-perception-2"]


def test_a_batch_worker_reads_its_perception_service(monkeypatch) -> None:
    started = []

    class Process:
        def __init__(self, _args, **kwargs):
            started.append(kwargs["env"]["PERCEPTION_SERVICE"])
            self.stdin = io.BytesIO()

    monkeypatch.setattr(batch.subprocess, "Popen", Process)
    launch = types.BatchLaunch(tag="t", sweep=types.BatchSweep(types=["agent-graph"]))
    for worker in range(5):
        batch._start(launch, {}, worker, 3)
    batch._start(launch, {}, 4, 0)

    assert started == ["0", "1", "2", "0", "1", "0"]


@pytest.mark.parametrize(("reason", "closer"), [
    ("target confirmed", "model"), ("step budget", "budget"), ("action limit", "budget"),
    ("agent_step failed", "stall"),
])
def test_an_msgnav_stop_names_who_closed_the_task(reason, closer) -> None:
    assert runner.METHOD.closed_by(reason) == closer


@pytest.mark.parametrize("labelled", [True, False])
def test_a_detection_carries_each_objects_labels_where_the_service_answers_them(
    monkeypatch, labelled,
) -> None:

    reply = {
        "ids": np.zeros((2, 2), dtype=np.int32),
        "object_ids": np.array([4, 7], dtype=np.int32),
        "names": np.array(["chest freezer", "chair"]),
        "session": np.array("s1"),
    }
    if labelled:
        reply["labels"] = np.array(["chest freezer|dresser", "chair"])
    body = io.BytesIO()
    np.savez(body, **reply)
    monkeypatch.setattr(msgnav_perception, "ensure_service", lambda: None)
    monkeypatch.setattr(msgnav_perception, "_post", lambda *_args: body.getvalue())
    monkeypatch.setattr(
        msgnav_perception.backface, "patched_paths",
        lambda _house: {"glb": str(container.backface.ROOT / "val" / "h" / "h.glb")},
    )
    state = EpisodeState(
        dataset="HM3D-Live",
        house="h",
        seed=1,
        live=LiveState(perception="detector", vocabulary=["chest freezer"]),
        graph=GraphState(location=""),
    )

    found = DETECTOR("episode", state)(
        np.zeros((2, 2, 3)), np.zeros((2, 2)), np.eye(4), [0.0, 0.0, 0.0],
    )

    assert found.categories == {4: "chest freezer", 7: "chair"}
    assert found.labels == ({4: ["chest freezer", "dresser"], 7: ["chair"]} if labelled else {})

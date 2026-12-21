"""Process-owned batch jobs and their durable progress."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import a11
import pytest

from agent import actions, types
from agent.runs import batch
from agent.records import store
from agent.actions import play_episode, play_episode_schema
from agent.runs import planning
from agent.actions.dashboard import list_episodes


class _TaskWorker:
    """A batch job played on this event loop in place of a worker process."""

    def __init__(self, task: asyncio.Task[None]) -> None:
        self.task = task

    def poll(self) -> int | None:
        return 0 if self.task.done() else None

    def terminate(self) -> None:
        self.task.cancel()


def _stub_sweep(monkeypatch, houses: list[str]) -> None:
    """Plan one goat episode of each of ``houses`` in place of the benchmark split."""

    def sweep(_split):
        for position, house in enumerate(houses):
            yield planning.PlannedEpisode(
                dataset="HM3D-Live", house=house, instruction="Could you find a chair?",
                dataset_seed=position, floor_index=0,
                benchmark_episode=types.BenchmarkEpisode(split="val_unseen", index=position),
            )

    monkeypatch.setattr(batch.planning, "sweep", sweep)


def _ended(job_id: str):
    """Wait for every worker task of one job."""
    return asyncio.gather(*(worker.task for worker in batch._workers[job_id]))


@pytest.fixture(autouse=True)
def in_process_workers(monkeypatch) -> None:
    monkeypatch.setattr(batch, "WORKER_POLL_S", 0.01)
    monkeypatch.setattr(batch, "_gpu_free_mib", lambda: None)
    monkeypatch.setattr(batch.msgnav_perception, "restart", lambda count: [])
    monkeypatch.setattr(
        batch, "_start",
        lambda request, headers, worker, services: _TaskWorker(
            asyncio.create_task(batch._serve(request, headers, None))
        ),
    )


async def test_a_batch_job_outlives_its_launch_call(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    opened: list[int] = []
    playing: list[str] = []
    outcomes: list[tuple[str, str, int | None]] = []
    started = asyncio.Event()
    release = asyncio.Event()

    def open_episode(spec: types.NewEpisode) -> SimpleNamespace:
        opened.append(spec.seed)
        return SimpleNamespace(episode_id=f"episode-{spec.seed}")

    async def play(
        spec: types.BatchJobSpec, _episode_id: str, _headers: dict[str, str], _registry,
    ) -> SimpleNamespace:
        playing.append(spec.type)
        if spec.index == 0:
            started.set()
            await release.wait()
        return SimpleNamespace(steps=spec.index + 1)

    monkeypatch.setattr(batch.engine, "open_episode", open_episode)
    monkeypatch.setattr(
        batch.engine,
        "record_evaluation_outcome",
        lambda episode_id, outcome, max_tool_calls=None: outcomes.append(
            (episode_id, outcome, max_tool_calls)
        ),
    )
    monkeypatch.setattr(
        batch.engine, "load_state", lambda _episode_id: SimpleNamespace(finished=True)
    )
    monkeypatch.setattr(batch, "_play", play)
    _stub_sweep(monkeypatch, ["house-a", "house-b"])
    request = types.BatchLaunch(
        tag="batch-test", sweep=types.BatchSweep(types=["agent-graph"], perception="detector"),
    )

    launched = batch.launch(request, {})
    task = _ended(launched.job_id)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert opened == [0]
        assert playing == ["agent-graph"]
        assert [run.state for run in batch.read(launched.job_id).runs] == ["running"]
    finally:
        release.set()
        await task
    saved = batch.read(launched.job_id)

    assert opened == [0, 1]
    assert playing == ["agent-graph", "agent-graph"]
    assert saved.state == "done"
    assert [run.state for run in saved.runs] == ["done", "done"]
    assert [run.episode_id for run in saved.runs] == ["episode-0", "episode-1"]
    assert outcomes == [
        ("episode-0", "invalid", 100),
        ("episode-0", "completed", None),
        ("episode-1", "invalid", 100),
        ("episode-1", "completed", None),
    ]


async def test_an_unfinished_batch_run_records_a_model_failure(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    monkeypatch.setattr(
        batch.engine, "open_episode", lambda _spec: SimpleNamespace(episode_id="episode-1")
    )
    monkeypatch.setattr(
        batch.engine, "load_state", lambda _episode_id: SimpleNamespace(finished=False)
    )
    monkeypatch.setattr(
        batch, "_play", AsyncMock(return_value=SimpleNamespace(steps=5))
    )
    outcomes: list[tuple[str, str, int | None]] = []
    monkeypatch.setattr(
        batch.engine,
        "record_evaluation_outcome",
        lambda episode_id, outcome, max_tool_calls=None: outcomes.append(
            (episode_id, outcome, max_tool_calls)
        ),
    )
    _stub_sweep(monkeypatch, ["house-a"])
    request = types.BatchLaunch(
        tag="batch-test",
        sweep=types.BatchSweep(types=["agent-graph"], perception="detector", max_tool_calls=5),
    )

    launched = batch.launch(request, {})
    await _ended(launched.job_id)

    assert batch.read(launched.job_id).runs[0].state == "failed"
    assert outcomes == [
        ("episode-1", "invalid", 5),
        ("episode-1", "model_failed", None),
    ]


def test_a_running_record_without_its_backend_task_becomes_stopped(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    job = types.BatchJob(
        job_id="lost-job",
        tag="batch-test",
        runs=[types.BatchJobRun(index=0, state="running")],
    )
    batch._write(job)

    saved = batch.read(job.job_id)

    assert saved.state == "stopped"
    assert saved.runs[0].state == "stopped"


@pytest.mark.parametrize("kind", ["agent-graph", "agent-geometric", "agent-unpaced"])
async def test_a_preset_dispatches_to_its_entry_on_the_shared_loop(
    monkeypatch, kind,
) -> None:
    called: list[tuple[str, object]] = []
    perception = "detector" if kind == "agent-graph" else "no detector"

    async def play(action: a11.Action, method: str) -> None:
        request = await action["request"].consume(play_episode_schema.PlayRequest)
        await action["house"].consume(types.NewEpisode, allow_none=True)
        called.append((method, request))
        await action["text"].finalize()
        await action["thoughts"].finalize()
        await action["summary"].finalize(play_episode_schema.PlaySummary(
            episode_id=request.episode_id, steps=2, rooms_visited=0, answer="",
        ))

    monkeypatch.setattr(play_episode, "play", play)
    spec = types.BatchJobSpec(
        index=0,
        type=kind,
        house=types.NewEpisode(
            dataset="HM3D-Live", house="house", perception=perception,
        ),
        max_tool_calls=5,
    )

    result = await batch._play(spec, "episode-1", {}, actions.build_entry_registry())

    assert result.steps == 2
    method, request = called[0]
    assert method == kind
    assert (request.episode_id, request.max_tool_calls) == ("episode-1", 5)


def test_a_perception_binds_its_preset() -> None:
    house = types.NewEpisode(dataset="HM3D-Live", house="house", perception="detector")
    for kind in ("agent-geometric", "agent-unpaced"):
        with pytest.raises(ValueError, match="plays on no detector perception"):
            types.BatchJobSpec(index=0, type=kind, house=house)


async def test_a_sweep_plans_each_episode_before_running_every_method(
    monkeypatch, tmp_path,
) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    events: list[str] = []

    def sweep(split):
        assert split == "goat_val_unseen"
        for position, house in enumerate(["house-a", "house-b"]):
            events.append(f"plan {house}")
            yield planning.PlannedEpisode(
                dataset="HM3D-Live", house=house,
                instruction="Could you find a chair?", dataset_seed=position + 10, floor_index=0,
                benchmark_episode=types.BenchmarkEpisode(split="val_unseen", index=position),
            )

    opened: list[types.NewEpisode] = []

    def open_episode(spec: types.NewEpisode):
        opened.append(spec)
        return SimpleNamespace(episode_id=f"episode-{len(opened)}")

    async def play(spec: types.BatchJobSpec, _episode_id: str, _headers: dict[str, str], _registry):
        events.append(f"play {spec.house.house} {spec.type}")
        return SimpleNamespace(steps=1)

    monkeypatch.setattr(batch.planning, "sweep", sweep)
    monkeypatch.setattr(batch.engine, "open_episode", open_episode)
    monkeypatch.setattr(batch.engine, "record_evaluation_outcome", lambda *_, **__: None)
    monkeypatch.setattr(
        batch.engine, "load_state", lambda _episode_id: SimpleNamespace(finished=True)
    )
    monkeypatch.setattr(batch, "_play", play)
    request = types.BatchLaunch(
        tag="sweep-test",
        sweep=types.BatchSweep(
            split="goat_val_unseen", types=["agent-graph", "agent-unpaced"], seeds=1,
            perception="detector",
        ),
    )

    launched = batch.launch(request, {})
    assert launched.runs == []
    await _ended(launched.job_id)

    assert events == [
        "plan house-a", "play house-a agent-graph", "play house-a agent-unpaced",
        "plan house-b", "play house-b agent-graph", "play house-b agent-unpaced",
    ]
    saved = batch.read(launched.job_id)
    assert saved.state == "done"
    assert [(run.index, run.state, run.episode_id) for run in saved.runs] == [
        (0, "done", "episode-1"), (1, "done", "episode-2"),
        (2, "done", "episode-3"), (3, "done", "episode-4"),
    ]
    assert saved.runs[3].spec.type == "agent-unpaced"
    assert saved.runs[3].spec.house.seed == 11
    assert all(spec.tag == "sweep-test" and spec.batch_seed == 0 for spec in opened)


async def test_a_sweep_planning_failure_stops_the_job(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)

    def sweep(_split):
        raise ValueError("no GOAT-Bench episodes")
        yield

    monkeypatch.setattr(batch.planning, "sweep", sweep)
    request = types.BatchLaunch(tag="sweep-test", sweep=types.BatchSweep(types=["agent-graph"]))

    launched = batch.launch(request, {})
    await _ended(launched.job_id)

    saved = batch.read(launched.job_id)
    assert saved.state == "stopped"
    assert saved.error == "no GOAT-Bench episodes"


def _listed_row(episode_id: str, tag: str | None, **fields) -> store.EpisodeRow:
    """A listed row playing its own house unless ``fields`` say otherwise."""
    return store.EpisodeRow.model_construct(**{
        "episode_id": episode_id, "tag": tag, "type": "agent-graph", "dataset": "HM3D-Live",
        "house": episode_id, "seed": 0, "updated_at": 0.0, **fields,
    })


def test_a_tag_with_a_job_holds_exactly_the_episodes_its_runs_name() -> None:
    rows = [_listed_row(name, tag)
            for name, tag in (("adopted", "old"), ("played", "new"), ("orphan", "new"),
                              ("loose", "untracked"))]

    held = batch.tag_rows(rows, "new", {"adopted", "played"})
    loose = batch.tag_rows(rows, "untracked", None)

    assert [(row.tag, row.episode_id) for row in held + loose] == [
        ("new", "adopted"), ("new", "played"), ("untracked", "loose"),
    ]
    assert rows[0].tag == "old"


def test_a_tag_keeps_the_last_play_of_each_episode_and_seed() -> None:
    def play(name: str, tag: str, seed: int, updated: float) -> store.EpisodeRow:
        return _listed_row(name, tag, house="00004-aaa", seed=seed, updated_at=updated,
                       benchmark_episode=types.BenchmarkEpisode(benchmark="goat", split="val_unseen", index=2))

    listed = [play("old", "job", 1, 1.0), play("new", "job", 1, 2.0), play("other", "job", 2, 0.5)]
    loose = [play("first", "imported", 1, 3.0), play("again", "imported", 1, 4.0)]

    rows = listed + loose
    held = batch.tag_rows(rows, "job", {"old", "new", "other"}) + batch.tag_rows(
        rows, "imported", None,
    )

    assert [(row.tag, row.episode_id) for row in held] == [
        ("job", "new"), ("job", "other"), ("imported", "again"),
    ]


async def test_listing_a_tag_keeps_the_episodes_its_job_lists(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    spec = types.BatchJobSpec(type="agent-graph", index=0, house=types.NewEpisode(dataset="HM3D-Live", house="h", perception="detector"))
    batch._write(types.BatchJob(job_id="big", tag="big", state="running", runs=[
        types.BatchJobRun(index=0, state="done", episode_id="a", spec=spec),
    ]))
    rows = [_listed_row(name, tag)
            for name, tag in (("a", "small"), ("b", "big"), ("c", "other"))]
    monkeypatch.setattr(store.EpisodeStore, "list_episodes", AsyncMock(return_value=rows))
    monkeypatch.setattr(list_episodes.deadline, "remaining", lambda _: 10)

    async def listed(tag: str) -> list[tuple[str, str]]:
        action = AsyncMock()
        action.__getitem__.return_value = AsyncMock()
        action.__getitem__.return_value.consume.return_value = list_episodes.EpisodeFilter(tag=tag)
        await list_episodes.list_episodes(action)
        return [(call.args[0].tag, call.args[0].episode_id)
                for call in action.__getitem__.return_value.put.call_args_list]

    assert await listed("big") == [("big", "a")]
    assert await listed("other") == [("other", "c")]


@pytest.mark.parametrize("tag", ["../x", "a/b", ".hidden"])
async def test_listing_a_tag_that_is_not_a_job_name_is_refused(monkeypatch, tag) -> None:
    monkeypatch.setattr(list_episodes.deadline, "remaining", lambda _: 10)
    action = AsyncMock()
    action.__getitem__.return_value = AsyncMock()
    action.__getitem__.return_value.consume.return_value = list_episodes.EpisodeFilter(tag=tag)

    with pytest.raises(a11.status.StatusException) as refused:
        await list_episodes.list_episodes(action)

    assert refused.value.status.code == a11.StatusCode.INVALID_ARGUMENT


_one_method = types.BatchSweep(types=["agent-graph"], perception="detector")


async def test_batch_jobs_with_two_tags_run_at_once(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    playing: set[str] = set()
    both = asyncio.Event()
    release = asyncio.Event()

    async def play(spec: types.BatchJobSpec, _episode_id: str, _headers, _registry) -> SimpleNamespace:
        playing.add(spec.house.tag)
        if len(playing) == 2:
            both.set()
        await release.wait()
        return SimpleNamespace(steps=1)

    _stub_sweep(monkeypatch, ["house-a"])
    monkeypatch.setattr(
        batch.engine, "open_episode", lambda spec: SimpleNamespace(episode_id=spec.tag)
    )
    monkeypatch.setattr(batch.engine, "record_evaluation_outcome", lambda *_, **__: None)
    monkeypatch.setattr(batch.engine, "load_state", lambda _id: SimpleNamespace(finished=True))
    monkeypatch.setattr(batch, "_play", play)

    def launch(tag: str) -> types.BatchJob:
        return batch.launch(types.BatchLaunch(tag=tag, sweep=_one_method), {})

    first, second = launch("tag-a"), launch("tag-b")
    try:
        await asyncio.wait_for(both.wait(), timeout=5)
        assert playing == {"tag-a", "tag-b"}
    finally:
        release.set()
        await asyncio.gather(_ended(first.job_id), _ended(second.job_id))
    assert [batch.read(job.job_id).state for job in (first, second)] == ["done", "done"]


async def test_a_launch_beyond_the_worker_limit_is_refused(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    running = asyncio.Event()
    monkeypatch.setattr(batch, "_start", lambda request, headers, worker, services: _TaskWorker(
        asyncio.create_task(running.wait())
    ))
    for index in range(batch.MAX_WORKERS):
        batch.launch(types.BatchLaunch(tag=f"tag-{index}", sweep=_one_method), {})

    with pytest.raises(a11.status.StatusException, match="batch workers are already running"):
        batch.launch(types.BatchLaunch(tag="one-more", sweep=_one_method), {})
    running.set()


def test_a_launch_without_gpu_memory_for_a_worker_is_refused(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    monkeypatch.setattr(batch, "_gpu_free_mib", lambda: batch.WORKER_GPU_MIB - 1)

    with pytest.raises(a11.status.StatusException, match="MiB of GPU memory is free"):
        batch.launch(types.BatchLaunch(tag="no-room", sweep=_one_method), {})


async def test_one_batch_plays_its_runs_on_several_workers_at_once(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    playing: set[int] = set()
    both = asyncio.Event()
    release = asyncio.Event()

    async def play(spec: types.BatchJobSpec, _episode_id: str, _headers, _registry) -> SimpleNamespace:
        playing.add(spec.index)
        if len(playing) == 2:
            both.set()
        await release.wait()
        return SimpleNamespace(steps=1)

    _stub_sweep(monkeypatch, ["house-a", "house-b", "house-c"])
    monkeypatch.setattr(
        batch.engine, "open_episode",
        lambda spec: SimpleNamespace(episode_id=f"episode-{spec.seed}"),
    )
    monkeypatch.setattr(batch.engine, "record_evaluation_outcome", lambda *_, **__: None)
    monkeypatch.setattr(batch.engine, "load_state", lambda _id: SimpleNamespace(finished=True))
    monkeypatch.setattr(batch, "_play", play)
    request = types.BatchLaunch(tag="pair", workers=2, sweep=_one_method)

    launched = batch.launch(request, {})
    assert launched.workers == 2 and len(batch._workers["pair"]) == 2
    try:
        await asyncio.wait_for(both.wait(), timeout=5)
        assert playing == {0, 1}
        assert [run.state for run in batch.read("pair").runs] == ["running", "running"]
    finally:
        release.set()
        await _ended("pair")
    saved = batch.read("pair")
    assert saved.state == "done"
    assert saved.ended_workers == 2
    assert [(run.state, run.episode_id) for run in saved.runs] == [
        ("done", "episode-0"), ("done", "episode-1"), ("done", "episode-2"),
    ]


async def test_a_sweep_gives_each_run_to_the_first_free_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)

    def sweep(_split):
        for position, house in enumerate(["house-a", "house-b", "house-c"]):
            yield planning.PlannedEpisode(
                dataset="HM3D-Live", house=house,
                instruction="Could you find a chair?", dataset_seed=position, floor_index=0,
                benchmark_episode=types.BenchmarkEpisode(split="val_unseen", index=position),
            )

    played: list[tuple[int, str]] = []

    async def play(spec: types.BatchJobSpec, _episode_id: str, _headers, _registry) -> SimpleNamespace:
        played.append((spec.index, spec.house.house))
        await asyncio.sleep(0)
        return SimpleNamespace(steps=1)

    monkeypatch.setattr(batch.planning, "sweep", sweep)
    monkeypatch.setattr(
        batch.engine, "open_episode",
        lambda spec: SimpleNamespace(episode_id=f"{spec.house}-{spec.seed}"),
    )
    monkeypatch.setattr(batch.engine, "record_evaluation_outcome", lambda *_, **__: None)
    monkeypatch.setattr(batch.engine, "load_state", lambda _id: SimpleNamespace(finished=True))
    monkeypatch.setattr(batch, "_play", play)
    request = types.BatchLaunch(
        tag="dealt", workers=2, sweep=types.BatchSweep(
            types=["agent-graph", "agent-unpaced"], seeds=1, perception="detector",
        ),
    )

    batch.launch(request, {})
    await _ended("dealt")

    saved = batch.read("dealt")
    assert saved.state == "done"
    assert sorted((run.index, run.spec.house.house, run.state) for run in saved.runs) == [
        (0, "house-a", "done"), (1, "house-a", "done"),
        (2, "house-b", "done"), (3, "house-b", "done"),
        (4, "house-c", "done"), (5, "house-c", "done"),
    ]
    assert sorted(played) == [(run.index, run.spec.house.house) for run in sorted(
        saved.runs, key=lambda run: run.index)]


async def test_a_free_worker_plays_runs_a_busy_worker_would_have_held(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)

    def sweep(_split):
        for position, house in enumerate(["house-a", "house-b", "house-c"]):
            yield planning.PlannedEpisode(
                dataset="HM3D-Live", house=house,
                instruction="Could you find a chair?", dataset_seed=position, floor_index=0,
                benchmark_episode=types.BenchmarkEpisode(split="val_unseen", index=position),
            )

    others_done = asyncio.Event()
    played: list[int] = []

    async def play(spec: types.BatchJobSpec, _episode_id: str, _headers, _registry) -> SimpleNamespace:
        if spec.index == 0:
            await others_done.wait()
        played.append(spec.index)
        if len(played) == 5:
            others_done.set()
        await asyncio.sleep(0)
        return SimpleNamespace(steps=1)

    monkeypatch.setattr(batch.planning, "sweep", sweep)
    monkeypatch.setattr(
        batch.engine, "open_episode",
        lambda spec: SimpleNamespace(episode_id=f"{spec.house}-{spec.seed}-{spec.batch_seed}"),
    )
    monkeypatch.setattr(batch.engine, "record_evaluation_outcome", lambda *_, **__: None)
    monkeypatch.setattr(batch.engine, "load_state", lambda _id: SimpleNamespace(finished=True))
    monkeypatch.setattr(batch, "_play", play)

    batch.launch(types.BatchLaunch(
        tag="free", workers=2, sweep=types.BatchSweep(
            types=["agent-graph", "agent-unpaced"], seeds=1, perception="detector",
        ),
    ), {})
    await asyncio.wait_for(_ended("free"), timeout=10)

    assert played[-1] == 0 and sorted(played) == [0, 1, 2, 3, 4, 5]
    assert sorted(run.index for run in batch.read("free").runs) == [0, 1, 2, 3, 4, 5]


async def test_a_resumed_sweep_replays_stopped_and_unplanned_runs(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    houses = ["house-a", "house-b", "house-c", "house-d"]

    def sweep(_split):
        for position, house in enumerate(houses):
            yield planning.PlannedEpisode(
                dataset="HM3D-Live", house=house,
                instruction="Could you find a chair?", dataset_seed=position, floor_index=0,
                benchmark_episode=types.BenchmarkEpisode(split="val_unseen", index=position),
            )

    played: list[str] = []

    async def play(spec: types.BatchJobSpec, _episode_id: str, _headers, _registry) -> SimpleNamespace:
        played.append(spec.house.house)
        return SimpleNamespace(steps=1)

    monkeypatch.setattr(batch.planning, "sweep", sweep)
    monkeypatch.setattr(
        batch.engine, "open_episode",
        lambda spec: SimpleNamespace(episode_id=f"{spec.house}-{spec.seed}"),
    )
    monkeypatch.setattr(batch.engine, "record_evaluation_outcome", lambda *_, **__: None)
    monkeypatch.setattr(batch.engine, "load_state", lambda _id: SimpleNamespace(finished=True))
    monkeypatch.setattr(batch, "_play", play)
    swept = types.BatchSweep(types=["agent-graph"], seeds=1, perception="detector")
    specs = list(batch._sweep("resumed", swept, set()))
    batch._write(types.BatchJob(
        job_id="resumed", tag="resumed", state="stopped",
        runs=[
            types.BatchJobRun(index=0, state="done", spec=specs[0]),
            types.BatchJobRun(index=1, state="failed", error="no goal", spec=specs[1]),
            types.BatchJobRun(index=2, state="stopped", spec=specs[2]),
        ],
    ))
    request = types.BatchLaunch(
        tag="resumed", sweep=swept.model_copy(update={"resume": True}),
    )

    launched = batch.launch(request, {})
    assert [run.index for run in launched.runs] == [0, 1]
    await _ended("resumed")

    assert played == ["house-c", "house-d"]
    saved = batch.read("resumed")
    assert saved.state == "done"
    assert [(run.index, run.spec.house.house, run.state) for run in saved.runs] == [
        (0, "house-a", "done"), (1, "house-b", "failed"),
        (2, "house-c", "done"), (3, "house-d", "done"),
    ]


async def test_a_sweep_run_takes_a_free_index_past_a_queued_rerun(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    spec = types.BatchJobSpec(type="agent-graph", index=0, house=types.NewEpisode(dataset="HM3D-Live", house="a", perception="detector"))
    rerun = spec.model_copy(update={"max_tool_calls": 50, "index": 1})
    batch._write(types.BatchJob(
        job_id="taken", tag="taken",
        runs=[types.BatchJobRun(index=1, state="done", spec=rerun)],
    ))
    planned = spec.model_copy(update={"index": 1})

    claimed = batch._claim("taken", iter([planned]))

    assert claimed is not None and claimed.index == 2
    assert [run.index for run in batch.read("taken").runs] == [1, 2]


async def test_a_sweep_run_another_worker_claimed_is_passed_over(monkeypatch, tmp_path):
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    first = types.BatchJobSpec(type="agent-graph", index=0, house=types.NewEpisode(dataset="HM3D-Live", house="a", perception="detector"))
    second = first.model_copy(update={"max_tool_calls": 50, "index": 1})
    batch._write(types.BatchJob(
        job_id="shared", tag="shared",
        runs=[types.BatchJobRun(index=0, state="running", spec=first)],
    ))

    claimed = batch._claim("shared", iter([first, second]))

    assert claimed == second
    assert [run.index for run in batch.read("shared").runs] == [0, 1]


async def test_workers_claim_a_resumed_sweep_run_once_past_an_index_collision(
    monkeypatch, tmp_path,
):
    """A run whose index an earlier sweep's other episode holds moves to a free index once;
    every other worker planning it passes it over."""
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    earlier = types.BatchJobSpec(type="agent-graph", index=0, house=types.NewEpisode(
        dataset="HM3D-Live", house="a", perception="detector",
    ))
    batch._write(types.BatchJob(
        job_id="grown", tag="grown",
        runs=[types.BatchJobRun(index=0, state="done", spec=earlier)],
    ))
    planned = earlier.model_copy(update={"house": earlier.house.model_copy(update={"house": "b"})})

    claims = [batch._claim("grown", iter([earlier, planned])) for _worker in range(3)]

    assert [claim.house.house if claim else None for claim in claims] == ["b", None, None]
    assert [(run.index, run.spec.house.house) for run in batch.read("grown").runs] == [
        (0, "a"), (1, "b"),
    ]


def test_a_sweep_runs_each_method_at_its_round_limit(monkeypatch):
    def sweep(_split):
        for position, house in enumerate(["house-a", "house-b"]):
            yield planning.PlannedEpisode(
                dataset="HM3D-Live", house=house,
                instruction="Could you find a chair?", dataset_seed=position, floor_index=0,
                benchmark_episode=types.BenchmarkEpisode(split="val_unseen", index=position),
            )

    monkeypatch.setattr(batch.planning, "sweep", sweep)
    swept = types.BatchSweep(
        types=["agent-unpaced", "agent-graph"], max_tool_calls=20, seeds=1,
        perception="detector",
    )
    specs = list(batch._sweep("limits", swept, set()))

    assert [
        (spec.index, spec.house.house, spec.max_tool_calls, spec.type) for spec in specs
    ] == [
        (0, "house-a", 20, "agent-unpaced"), (1, "house-a", 20, "agent-graph"),
        (2, "house-b", 20, "agent-unpaced"), (3, "house-b", 20, "agent-graph"),
    ]
    assert len({batch._task(spec) for spec in specs}) == 4
    assert {spec.house.perception for spec in specs if spec.type == "agent-unpaced"} == {"no detector"}


def test_a_run_spec_states_no_limit_unless_given_one():
    house = types.NewEpisode(dataset="HM3D-Live", house="house", seed=0, perception="detector")
    assert types.BatchJobSpec(type="agent-graph", index=0, house=house).max_tool_calls is None
    assert types.BatchJobSpec.model_validate(
        {"index": 0, "type": "agent-graph", "house": house.model_dump(), "max_tool_calls": None}
    ).max_tool_calls is None
    recorded = {"index": 0, "type": "agent-graph", "house": house.model_dump(), "max_tool_calls": 200}
    assert types.BatchJobSpec.model_validate(recorded).max_tool_calls == 200


def test_a_new_job_restarts_one_perception_service_per_worker(monkeypatch, tmp_path) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    monkeypatch.setattr(batch.msgnav_perception, "SERVICES", 2)
    restarts: list[int] = []
    monkeypatch.setattr(
        batch.msgnav_perception, "restart", lambda count: restarts.append(count) or [],
    )
    started: list[int] = []
    monkeypatch.setattr(
        batch, "_start", lambda request, headers, worker, services: started.append(services) or (
            SimpleNamespace(poll=lambda: None, terminate=lambda: None)
        ),
    )

    def sweep(kinds: list[str], perception: str = "detector") -> types.BatchSweep:
        return types.BatchSweep(types=kinds, perception=perception)

    batch.launch(types.BatchLaunch(
        tag="detected", workers=3, sweep=sweep(["agent-unpaced", "agent-graph"]),
    ), {})
    batch.launch(types.BatchLaunch(
        tag="no-detector", workers=1, sweep=sweep(["agent-unpaced"]),
    ), {})

    assert restarts == [2] and started == [2, 2, 2, 0]
    batch._workers.clear()
    batch.launch(types.BatchLaunch(
        tag="sensor", workers=2, sweep=sweep(["agent-unpaced"], "no detector"),
    ), {})
    assert restarts == [2, 0]

def test_a_sweep_plays_each_preset_once_per_seed(monkeypatch) -> None:
    def sweep(_split):
        yield planning.PlannedEpisode(
            dataset="HM3D-Live", house="house-a",
            instruction="Can you find the chair?", dataset_seed=7, floor_index=0,
            benchmark_episode=types.BenchmarkEpisode(benchmark="goat", split="val_unseen", index=0),
        )

    monkeypatch.setattr(batch.planning, "sweep", sweep)
    swept = types.BatchSweep(
        split="goat_val_unseen", types=["agent-graph", "agent-unpaced"], seeds=2,
        perception="detector",
    )
    specs = list(batch._sweep("rows", swept, set()))

    assert [(spec.index, spec.house.batch_seed, spec.type) for spec in specs] == [
        (0, 0, "agent-graph"), (1, 0, "agent-unpaced"),
        (2, 1, "agent-graph"), (3, 1, "agent-unpaced"),
    ]
    assert {spec.max_tool_calls for spec in specs} == {100}
    assert len({batch._task(spec) for spec in specs}) == 4
    assert batch._reads_perception(types.BatchLaunch(tag="rows", sweep=swept))
    with pytest.raises(ValueError):
        types.BatchSweep(types=[])
    assert types.BatchSweep(types=["agent-graph"]).seeds == 1


def test_a_job_file_is_written_only_where_the_job_changed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(batch, "JOB_DIR", tmp_path)
    batch._write(types.BatchJob(job_id="held", tag="held", runs=[]))
    written: list[str] = []
    monkeypatch.setattr(batch, "_write", lambda job: written.append(job.state))

    with batch._changing("held"):
        pass
    with batch._changing("held") as job:
        job.state = "done"

    assert written == ["done"]

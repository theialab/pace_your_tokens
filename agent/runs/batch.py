"""Run model chats in batch jobs on worker processes, from the command line.

A job runs on one or more worker processes, `agent.runs.batch_worker`, each holding its own
simulator; habitat-sim opens one per process. Up to `MAX_WORKERS` workers run at once across
jobs, one job per tag, while GPU memory leaves `WORKER_GPU_MIB` free per new worker. A job's
workers share its file under an inter-process lock: each claims the sweep's next run no worker
has claimed, plays it, and records how it ended. The serving process starts workers and reads
their liveness.

A job whose runs read detector perception through `baselines.msgnav.perception` runs one
perception service per worker, up to `msgnav_perception.SERVICES`. A job starting while no
other runs replaces every perception container with fresh ones, or with none where no run
reads one.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import signal
import subprocess
import sys
import typing
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Protocol

import a11
from filelock import FileLock

from baselines.msgnav import perception as msgnav_perception
from agent import engine, state, types
from agent.runs import planning
from agent.records import repository, store
from agent.actions import play_episode_schema
from agent.sim import session

JOB_DIR = state.DATA_ROOT / "batch_jobs"

#: Worker processes running at once across every batch job.
MAX_WORKERS = 5

#: Free GPU memory a new worker requires: one HM3D scene with its renderer holds about 2.7 GiB.
WORKER_GPU_MIB = 4096

#: Seconds between a worker's reads of its parent's liveness.
WORKER_POLL_S = 1.0

#: The entry action each map-agent preset plays through, all on `play_episode`'s loop.
ENTRIES: dict[str, str] = {
    "agent-graph": "play_episode", "agent-geometric": "play_agent_geometric",
    "agent-unpaced": "play_agent_unpaced",
}

_log = logging.getLogger(__name__)


class Worker(Protocol):
    """A running worker: a process, or an in-process task standing in for one."""

    def poll(self) -> int | None: ...

    def terminate(self) -> None: ...


_workers: dict[str, list[Worker]] = {}


def _path(job_id: str) -> Path:
    return JOB_DIR / f"{job_id}.json"


def _write(job: types.BatchJob) -> None:
    state.write_atomic(_path(job.job_id), job.model_dump_json(indent=2))


def _load(job_id: str) -> types.BatchJob:
    path = _path(job_id)
    if not path.exists():
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND, message=f"no batch job {job_id!r}"
        ).to_exception()
    return types.BatchJob.model_validate_json(path.read_text())


@contextlib.contextmanager
def _changing(job_id: str) -> Iterator[types.BatchJob]:
    """Hold the job's inter-process lock over one read, change and write of its file.

    The file is written only where the job changed.
    """
    JOB_DIR.mkdir(parents=True, exist_ok=True)
    with FileLock(JOB_DIR / f"{job_id}.lock"):
        job = _load(job_id)
        before = job.model_dump_json()
        yield job
        if job.model_dump_json() != before:
            _write(job)


def _alive(job_id: str) -> int:
    """How many of the job's workers still run."""
    return sum(worker.poll() is None for worker in _workers.get(job_id, []))


def _active() -> list[str]:
    """Jobs with a worker that still runs, dropping the ones that ended."""
    for job_id in [job_id for job_id in _workers if not _alive(job_id)]:
        _workers.pop(job_id)
    return list(_workers)


def read(job_id: str) -> types.BatchJob:
    """Read one job's latest durable progress.

    A running job whose workers have ended is recorded as stopped.
    """
    job = _load(job_id)
    if job.state != "running" or _alive(job_id):
        return job
    with _changing(job_id) as job:
        if job.state == "running":
            job.state = "stopped"
            for run in job.runs:
                if run.state == "running":
                    run.state = "stopped"
    return job


def episodes_of(tag: str) -> set[str] | None:
    """The episodes the job ``tag``'s runs name, whatever tag each episode records, or None
    where no job holds the tag."""
    if not _path(tag).exists():
        return None
    return {run.episode_id for run in _load(tag).runs if run.episode_id}


def tag_rows(
    rows: Iterable[store.EpisodeRow], tag: str, named: set[str] | None,
) -> list[store.EpisodeRow]:
    """The rows of ``rows`` that ``tag`` holds, read under that tag, keeping the `last_played`.

    ``named`` is `episodes_of` the tag. A tag with a job holds exactly the episodes it names,
    whatever tag each records; one without holds those recording it.
    """
    return last_played([
        row if row.tag == tag else row.model_copy(update={"tag": tag})
        for row in rows
        if (row.tag == tag if named is None else row.episode_id in named)
    ])


def last_played(rows: list[store.EpisodeRow]) -> list[store.EpisodeRow]:
    """The newest of ``rows``, by `EpisodeRow.updated_at`, playing each benchmark episode,
    `store.episode_key`, from one spawn and batch seed under one configuration, in the order
    of ``rows``."""
    newest: dict[tuple, store.EpisodeRow] = {}
    for row in rows:
        key = (
            row.type, row.name, row.perception, row.camera_rig,
            row.max_tool_calls, store.episode_key(row), row.seed, row.batch_seed,
        )
        held = newest.get(key)
        if held is None or row.updated_at > held.updated_at:
            newest[key] = row
    kept = {id(row) for row in newest.values()}
    return [row for row in rows if id(row) in kept]


def launch(request: types.BatchLaunch, headers: dict[str, str]) -> types.BatchJob:
    """Start a job of ``request.workers`` workers.

    Raises:
        StatusException: ``NOT_FOUND`` for a resumed sweep on a tag without a job;
            ``FAILED_PRECONDITION`` for a running tag, past
            `MAX_WORKERS` running workers, or with less than `WORKER_GPU_MIB` of GPU memory
            free per new worker.
    """
    active = _active()
    if request.tag in active:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=f"batch job {request.tag} is already running",
        ).to_exception()
    running = sum(_alive(job_id) for job_id in active)
    if running + request.workers > MAX_WORKERS:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=(
                f"{running} batch workers are already running ({', '.join(active)}); at most"
                f" {MAX_WORKERS} run at once"
            ),
        ).to_exception()
    free = _gpu_free_mib()
    if free is not None and free < WORKER_GPU_MIB * request.workers:
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=(
                f"{free} MiB of GPU memory is free; {request.workers} batch workers need"
                f" {WORKER_GPU_MIB * request.workers} MiB"
            ),
        ).to_exception()
    kept = [
        run for run in _load(request.tag).runs if run.state in {"done", "failed"}
    ] if request.sweep.resume else []
    count = request.workers
    services = min(count, msgnav_perception.SERVICES) if _reads_perception(request) else 0
    if not active:
        removed = msgnav_perception.restart(services)
        _log.info(
            "batch %s: replaced perception containers %s with %d", request.tag,
            ", ".join(removed) or "(none)", services,
        )
    job = types.BatchJob(
        job_id=request.tag,
        tag=request.tag,
        workers=count,
        runs=kept,
    )
    _write(job)
    _workers[job.job_id] = [
        _start(request, headers, worker, services) for worker in range(count)
    ]
    return job.model_copy(deep=True)


def _gpu_free_mib() -> int | None:
    """Free memory on the first GPU, or ``None`` where ``nvidia-smi`` does not answer."""
    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.split()
    except (OSError, subprocess.SubprocessError):
        return None
    return int(listed[0]) if listed else None


def _played_perception(kind: str, perception: types.PerceptionName) -> types.PerceptionName:
    """The perception a run of ``kind`` plays under a sweep's ``perception``: the one its
    setting fixes, or the sweep's."""
    return types.AgentSettings.of(kind).perception or perception


def _reads_perception(request: types.BatchLaunch) -> bool:
    """Whether a run of ``request`` reads the perception service: one on ``detector`` perception."""
    sweep = request.sweep
    return any(_played_perception(kind, sweep.perception) == "detector" for kind in sweep.types)


def _start(
    request: types.BatchLaunch, headers: dict[str, str], worker: int, services: int,
) -> Worker:
    """Start ``python -m agent.runs.batch_worker`` as worker ``worker`` of ``request``.

    The request, the model headers and this process's id reach the worker on its stdin, which
    keeps the API key off its command line. It inherits this process's
    environment and output, and reads perception service ``worker % services``
    (`baselines.msgnav.perception`), service 0 where ``services`` is 0.
    """
    process = subprocess.Popen(
        [sys.executable, "-m", "agent.runs.batch_worker"],
        stdin=subprocess.PIPE, cwd=state.REPO_ROOT,
        env={**os.environ, "PERCEPTION_SERVICE": str(worker % max(services, 1))},
    )
    assert process.stdin is not None
    process.stdin.write(json.dumps({
        "launch": request.model_dump(mode="json"), "headers": headers, "parent": os.getpid(),
    }).encode())
    process.stdin.close()
    return process


async def work(
    request: types.BatchLaunch, headers: dict[str, str], parent: int, registry: a11.ActionRegistry,
) -> None:
    """Play a launched job in this worker until its runs end, SIGTERM, or ``parent`` exits.

    ``registry`` holds the entry actions `ENTRIES` names.
    """
    main = asyncio.current_task()
    assert main is not None
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, main.cancel)

    async def watch_parent() -> None:
        while os.getppid() == parent:
            await asyncio.sleep(WORKER_POLL_S)
        _log.error("batch job %s lost its serving process", request.tag)
        main.cancel()

    watcher = asyncio.create_task(watch_parent())
    try:
        await _serve(request, headers, registry)
    finally:
        watcher.cancel()


def _task(spec: types.BatchJobSpec) -> tuple[object, ...]:
    """Name a run by its method, tool-call limit, episode and batch seed, which
    a rerun keeps and its index does not."""
    house = spec.house
    return (
        spec.type, spec.max_tool_calls, house.dataset, house.house, house.seed,
        house.instruction, house.batch_seed,
    )


def _sweep(
    tag: str, sweep: types.BatchSweep, ended: set[tuple[object, ...]]
) -> Iterator[types.BatchJobSpec]:
    """Plan every run of the split in order, once per episode, seed and method. Every worker
    plans the same runs; `_claim` gives each to one worker.

    A run's index is its position in the whole sweep, episode-major, then seed-major, so two
    planned runs never share one. A run whose `_task` is in ``ended`` is skipped.
    """
    runs = [(seed, kind) for seed in range(sweep.seeds) for kind in sweep.types]
    for position, planned in enumerate(planning.sweep(sweep.split)):
        for offset, (seed, kind) in enumerate(runs):
            spec = types.BatchJobSpec(
                index=position * len(runs) + offset,
                type=kind,
                max_tool_calls=sweep.max_tool_calls,
                context_window=sweep.context_window,
                house=types.NewEpisode(
                    dataset=planned.dataset,
                    house=planned.house,
                    seed=planned.dataset_seed,
                    instruction=planned.instruction,
                    floor_index=planned.floor_index,
                    benchmark_episode=planned.benchmark_episode,
                    tag=tag,
                    batch_seed=seed,
                    camera_rig=sweep.camera_rig,
                    perception=_played_perception(kind, sweep.perception),
                ),
            )
            if _task(spec) not in ended:
                yield spec


def _claim(job_id: str, planned: Iterator[types.BatchJobSpec]) -> types.BatchJobSpec | None:
    """Mark the next planned run no worker has claimed running.

    Returns ``None`` once the job has stopped or no run is left. Planning happens outside the
    lock, so the other workers keep claiming meanwhile. A planned run whose `_task` a run of the
    job already holds, under any index, is passed over: another worker claimed it, possibly at a
    free index, or an earlier sweep of the tag played it. One whose index a run of another task
    holds takes the next free index.
    """
    for spec in planned:
        with _changing(job_id) as job:
            if job.state != "running":
                return None
            if any(run.spec is not None and _task(run.spec) == _task(spec) for run in job.runs):
                continue
            if any(run.index == spec.index for run in job.runs):
                spec = spec.model_copy(update={"index": max(run.index for run in job.runs) + 1})
            job.runs.append(types.BatchJobRun(index=spec.index, state="running", spec=spec))
            return spec
    return None


def _record(job_id: str, index: int, **fields: typing.Any) -> None:
    with _changing(job_id) as job:
        run = next(run for run in job.runs if run.index == index)
        for name, value in fields.items():
            setattr(run, name, value)


async def _serve(
    request: types.BatchLaunch, headers: dict[str, str], registry: a11.ActionRegistry,
) -> None:
    """Claim and play the job's runs until none is left, then end the job with its last worker."""
    job_id = request.tag
    ended = {
        _task(run.spec) for run in _load(job_id).runs
        if run.spec and run.state in {"done", "failed"}
    }
    planned = _sweep(request.tag, request.sweep, ended)
    try:
        while (spec := _claim(job_id, planned)) is not None:
            await _run(job_id, spec, headers, registry)
        with _changing(job_id) as job:
            job.ended_workers += 1
            if job.state == "running" and job.ended_workers >= job.workers:
                job.state = "done"
    except asyncio.CancelledError:
        with _changing(job_id) as job:
            job.state = "stopped"
    except Exception as exc:  # noqa: BLE001 -- a sweep's planning failure ends the job
        with _changing(job_id) as job:
            job.state = "stopped"
            job.error = str(exc)
        _log.error("batch job %s stopped planning: %s", job_id, exc)


async def _run(
    job_id: str, spec: types.BatchJobSpec, headers: dict[str, str], registry: a11.ActionRegistry,
) -> None:
    """Open and play one claimed run, and record how it ended."""
    episode_id: str | None = None
    try:
        opened = engine.open_episode(
            spec.house.model_copy(update={"tag": job_id, "episode_id": None})
        )
        episode_id = opened.episode_id
        _record(job_id, spec.index, episode_id=episode_id)
        engine.record_evaluation_outcome(
            episode_id, "invalid", max_tool_calls=spec.max_tool_calls
        )
        try:
            summary = await _play(spec, episode_id, headers, registry)
        finally:
            if spec.house.perception == "detector":
                msgnav_perception.release(episode_id)
        finished = engine.load_state(episode_id).finished
        engine.record_evaluation_outcome(episode_id, "completed" if finished else "model_failed")
        _record(
            job_id, spec.index, state="done" if finished else "failed",
            error=None if finished else "model stopped before finish",
        )
        _log.info(
            "batch job %s row %d ended %s after %d steps",
            job_id, spec.index, "done" if finished else "failed", summary.steps,
        )
    except asyncio.CancelledError:
        if episode_id:
            repository.episodes.write_status(
                episode_id, running=False, error="batch job stopped"
            )
        _record(job_id, spec.index, state="stopped")
        raise
    except Exception as exc:  # noqa: BLE001 -- one failed run does not stop the batch
        if episode_id:
            repository.episodes.write_status(episode_id, running=False, error=str(exc))
        _record(job_id, spec.index, state="failed", error=str(exc))
        _log.error("batch job %s row %d failed: %s", job_id, spec.index, exc)


async def _play(
    spec: types.BatchJobSpec,
    episode_id: str,
    headers: dict[str, str],
    registry: a11.ActionRegistry,
) -> play_episode_schema.PlaySummary:
    """Drive one local entry action, `ENTRIES` names it, and drain its independent outputs."""
    action = registry.make_action(ENTRIES[spec.type])
    for name, value in headers.items():
        if value:
            action.set_header(name, value)
    action.run()
    await action["request"].finalize(
        play_episode_schema.PlayRequest(
            episode_id=episode_id,
            max_tool_calls=spec.max_tool_calls,
            context_window=spec.context_window,
        )
    )
    await action["house"].close()

    async def drain(name: str) -> None:
        async for _value in action[name].iter_values():
            pass

    try:
        summary, _text, _thoughts = await asyncio.gather(
            action["summary"].consume(play_episode_schema.PlaySummary),
            drain("text"),
            drain("thoughts"),
        )
        await action.wait()
        return summary
    finally:
        action.cancel()
        session.release_votes(episode_id)

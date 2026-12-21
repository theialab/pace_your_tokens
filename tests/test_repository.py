"""Serialised access to episode records."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import pytest

from agent.records import repository as episode_repository
from agent import state as state_models
from agent import types
from agent.records import store
from agent.episode import steps
from agent.benchmarks import metrics
from agent.sim import session as live_session
from agent.records.repository import EpisodeRepository
from agent.state import EpisodeState, GraphState, NavigationMetrics
from agent.records.store import EpisodeStore


def _state() -> EpisodeState:
    return EpisodeState(dataset="test", house="house", seed=1, graph=GraphState(location="room"))


def test_updates_do_not_lose_concurrent_changes(tmp_path: Path) -> None:
    repository = EpisodeRepository(tmp_path)
    repository.write_state("episode", _state())

    def append(index: int) -> None:
        repository.update(
            "episode",
            lambda state: state.graph.spend("look", str(index)),
        )

    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(append, range(40)))

    state = repository.read_state("episode")
    assert sorted(map(int, state.graph.history)) == list(range(40))
    assert state.revision == 40


def test_navigation_metrics_survive_the_record_round_trip() -> None:
    state = _state()
    state.navigation_metrics = NavigationMetrics(
        sr=1.0,
        spl=0.75,
        ndtw=0.8,
        tl=12.0,
        shortest_path_m=9.0,
        goal_distance_m=2.0,
    )

    restored = EpisodeState.from_json_text(state.to_json_text())

    assert restored.navigation_metrics == state.navigation_metrics


@pytest.mark.parametrize("difficulty", [
    "same_room", "next_room", "distant_room", "different_room",
])
def test_a_batch_seed_survives_the_record_round_trip(difficulty: str) -> None:
    state = _state()
    state.tag = "batch-run"
    state.batch_seed = 42
    state.difficulty = difficulty

    restored = EpisodeState.from_json_text(state.to_json_text())

    assert restored.tag == "batch-run"
    assert restored.batch_seed == 42
    assert restored.difficulty == difficulty


def test_evaluation_metadata_survives_the_record_round_trip() -> None:
    state = _state()
    state.evaluation_outcome = "model_failed"
    state.max_tool_calls = 300
    state.model_tool_calls = 101
    state.model_tool_call_rounds = 48

    restored = EpisodeState.from_json_text(state.to_json_text())

    assert restored.evaluation_outcome == "model_failed"
    assert restored.max_tool_calls == 300
    assert restored.model_tool_calls == 101
    assert restored.model_tool_call_rounds == 48


def test_finish_is_recorded_in_saved_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    repository = EpisodeRepository(tmp_path)
    initial = _state()
    initial.mission = state_models.Mission(instruction="find a cabinet")
    repository.write_state("episode", initial)
    monkeypatch.setattr(episode_repository, "episodes", repository)
    monkeypatch.setattr(steps.nav, "is_episode_complete", lambda _state: True)
    monkeypatch.setattr(live_session, "scene_for", lambda *_args: None)
    monkeypatch.setattr(metrics, "score", lambda *_args: state_models.NavigationMetrics())

    steps.finish("episode", "complete")

    saved = repository.read_state("episode")
    assert saved.finished
    assert saved.revision == 1
    view = repository.read("episode").view
    assert view is not None
    assert "ANSWERED with nothing, step 0" in view.render()
    assert "-- unanswered" not in view.render()


def test_episode_locks_do_not_block_another_episode(tmp_path: Path) -> None:
    repository = EpisodeRepository(tmp_path)
    repository.write_state("one", _state())
    repository.write_state("two", _state())

    with repository.locked("one"):
        repository.update(
            "two",
            lambda state: state.graph.spend("look", "updated"),
        )

    assert repository.read_state("two").graph.history == ["updated"]


async def test_subscriber_receives_the_next_committed_revision(tmp_path: Path) -> None:
    repository = EpisodeRepository(tmp_path)
    repository.write_state("episode", _state())
    updates = repository.subscribe("episode", after_revision=0)
    waiting = asyncio.create_task(anext(updates))

    await asyncio.to_thread(
        repository.update,
        "episode",
        lambda state: state.graph.spend("look", "committed"),
    )

    snapshot = await asyncio.wait_for(waiting, timeout=1)
    assert snapshot.revision == 1
    assert snapshot.state.graph.history == ["committed"]
    await updates.aclose()


async def test_in_progress_writer_publishes_without_blocking_readers(tmp_path: Path) -> None:
    repository = EpisodeRepository(tmp_path)
    state = _state()
    repository.write_state("episode", state)
    updates = repository.subscribe("episode", after_revision=0)
    waiting = asyncio.create_task(anext(updates))

    with repository.mutating("episode"):
        readable = await asyncio.wait_for(
            asyncio.to_thread(repository.read_state, "episode"), timeout=1
        )
        assert readable.revision == 0
        state.graph.spend("look", "walking")
        repository.publish_state("episode", state)

    snapshot = await asyncio.wait_for(waiting, timeout=1)
    assert snapshot.revision == 1
    assert snapshot.state.graph.history == ["walking"]
    await updates.aclose()


def test_episode_files_are_accessed_only_by_state_and_repository() -> None:
    root = Path(__file__).resolve().parents[1] / "agent"
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        if path.name in {"state.py", "repository.py"}:
            continue
        text = path.read_text()
        if "EpisodeState.load(" in text or ".save(engine.episode_dir(" in text:
            offenders.append(str(path.relative_to(root)))
    assert offenders == []


@pytest.mark.parametrize("error", [None, RuntimeError("provider failed"), asyncio.CancelledError()])
def test_running_status_tracks_execution_lifetime(tmp_path: Path, error: BaseException | None):
    repository = EpisodeRepository(tmp_path)
    repository.write_state("episode", _state())
    try:
        with repository.running("episode"):
            assert repository.read_status("episode").running
            if error is not None:
                raise error
    except BaseException as exc:
        assert exc is error
    status = repository.read_status("episode")
    assert not status.running
    assert bool(status.error) == (error is not None)


def test_status_clears_after_runner_process_exits(tmp_path: Path):
    repository = EpisodeRepository(tmp_path)
    repository.write_state("episode", _state())
    lock_path = repository.episode_dir("episode") / ".run.lock"
    child = subprocess.Popen(
        [sys.executable, "-c",
         "import sys; from filelock import FileLock; "
         "lock = FileLock(sys.argv[1]); lock.acquire(); "
         "print('ready', flush=True); sys.stdin.read()", str(lock_path)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    try:
        assert child.stdout.readline().strip() == "ready"
        repository.write_status("episode", running=True)
        assert repository.read_status("episode").running
        child.terminate()
        child.wait(timeout=5)
        status = repository.read_status("episode")
        assert not status.running
        assert status.error == "play stopped"
        assert not repository.read_status("episode").running
    finally:
        if child.poll() is None:
            child.kill()
        child.communicate(timeout=5)


def test_saved_running_flag_without_a_runner_is_cleared(tmp_path: Path):
    repository = EpisodeRepository(tmp_path)
    repository.write_state("episode", _state())
    repository.write_status("episode", running=True)
    assert not repository.read_status("episode").running


def test_an_episode_rejects_a_second_runner(tmp_path: Path):
    repository = EpisodeRepository(tmp_path)
    repository.write_state("episode", _state())
    with repository.running("episode"):
        with pytest.raises(Exception, match="already has an active run"):
            with repository.running("episode"):
                pytest.fail("a second runner acquires the episode")
        assert repository.read_status("episode").running


async def test_dashboard_listing_checks_the_execution_lock(tmp_path: Path, monkeypatch):
    root = tmp_path / "episodes"
    root.mkdir()
    monkeypatch.setattr(state_models, "EPISODES_DIR", root)
    repository = EpisodeRepository(root)
    monkeypatch.setattr(episode_repository, "episodes", repository)
    repository.write_state("episode", _state())
    store = EpisodeStore(tmp_path / "nodes")
    repository.write_status("episode", running=True)
    [row] = await store.list_episodes()
    assert row.run_state == "abrupted"
    with repository.running("episode"):
        [row] = await store.list_episodes()
        assert row.run_state == "running"
    [row] = await store.list_episodes()
    assert row.run_state == "abrupted"


@pytest.mark.parametrize("indent", [None, 2])
def test_episode_header_reads_the_record_head(scratch_episodes: Path, indent: int | None) -> None:
    record = {
        "schema_version": 11, "dataset": "HM3D-Live", "house": "00003-x", "seed": 7,
        "graph": {"tag": "nested"}, "live": {"cells": "x" * 2 * state_models.HEADER_BYTES},
    }
    for episode_id, tag in (("tagged", "batch-a"), ("untagged", None)):
        saved = record if tag is None else {"tag": tag, **record}
        path = scratch_episodes / episode_id / "dashboard" / "state.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(saved, indent=indent))
    assert state_models.read_episode_header("tagged") == state_models.EpisodeHeader(
        dataset="HM3D-Live", house="00003-x", seed=7, tag="batch-a",
    )
    assert state_models.read_episode_header("untagged").tag is None
    assert state_models.read_episode_header("missing") is None


def test_saved_rows_survive_a_new_process(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    row = store.EpisodeRow(
        episode_id="e", dataset="HM3D-Live", house="h", type="agent-graph", seed=1, tag="t",
        steps=3, tool_calls=4, rounds=2, finished=True, run_state="finished",
        evaluation_outcome="completed", answer=["chair"], elapsed_s=2.5,
    )
    monkeypatch.setattr(store, "ROWS_PATH", tmp_path / "episode_rows.json")
    monkeypatch.setattr(store, "_ROWS", {"e": ((1, 2), row)})
    store._save_rows()
    monkeypatch.setattr(store, "_ROWS", {})
    monkeypatch.setattr(store, "_rows_loaded", False)
    store._load_rows()
    assert store._ROWS == {"e": ((1, 2), row)}
    monkeypatch.setattr(store, "ROWS_VERSION", store.ROWS_VERSION + 1)
    monkeypatch.setattr(store, "_ROWS", {})
    monkeypatch.setattr(store, "_rows_loaded", False)
    store._load_rows()
    assert store._ROWS == {}


def test_a_saved_row_this_code_cannot_read_drops_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    row = store.EpisodeRow(
        episode_id="e", dataset="HM3D-Live", house="h", type="agent-graph", seed=1,
        steps=3, tool_calls=4, rounds=2, finished=True, run_state="finished",
        evaluation_outcome="completed",
    )
    monkeypatch.setattr(store, "ROWS_PATH", tmp_path / "episode_rows.json")
    monkeypatch.setattr(store, "_ROWS", {"e": ((1, 2), row)})
    monkeypatch.setattr(store, "_UNREADABLE", {"u": (5, 6)})
    store._save_rows()
    saved = json.loads(store.ROWS_PATH.read_text())
    stale = json.loads(json.dumps(saved["rows"]["e"]))
    stale["row"]["type"] = "agent-retired"
    saved["rows"]["old"] = stale
    store.ROWS_PATH.write_text(json.dumps(saved))
    monkeypatch.setattr(store, "_ROWS", {})
    monkeypatch.setattr(store, "_UNREADABLE", {})
    monkeypatch.setattr(store, "_rows_loaded", False)
    store._load_rows()
    assert store._ROWS == {"e": ((1, 2), row)}
    assert store._UNREADABLE == {"u": (5, 6)}


async def test_an_unreadable_record_is_read_again_only_once_it_changes(tmp_path, monkeypatch):
    root = tmp_path / "episodes"
    root.mkdir()
    monkeypatch.setattr(state_models, "EPISODES_DIR", root)
    repository = EpisodeRepository(root)
    monkeypatch.setattr(episode_repository, "episodes", repository)
    repository.write_state("good", _state())
    broken = root / "broken" / "dashboard" / "state.json"
    broken.parent.mkdir(parents=True)
    broken.write_text('{"schema_version": 11}')
    loads: list[str] = []
    load = state_models.load_episode_state

    def counted(episode_id: str) -> EpisodeState:
        loads.append(episode_id)
        return load(episode_id)

    monkeypatch.setattr(state_models, "load_episode_state", counted)
    listing = EpisodeStore(tmp_path / "nodes")

    assert [row.episode_id for row in await listing.list_episodes()] == ["good"]
    assert loads.count("broken") == 1
    monkeypatch.setattr(store, "_ROWS", {})
    monkeypatch.setattr(store, "_UNREADABLE", {})
    monkeypatch.setattr(store, "_rows_loaded", False)
    assert [row.episode_id for row in await listing.list_episodes()] == ["good"]
    assert loads.count("broken") == 1
    broken.write_text('{"schema_version": 11, "dataset": "test"}')
    await listing.list_episodes()
    assert loads.count("broken") == 2


@pytest.mark.parametrize("settings", [
    types.AgentSettings.of("agent-unpaced"), types.AgentSettings.of("agent-geometric"),
])
async def test_a_record_lists_under_its_settings(tmp_path, monkeypatch, settings):
    root = tmp_path / "episodes"
    root.mkdir()
    monkeypatch.setattr(state_models, "EPISODES_DIR", root)
    repository = EpisodeRepository(root)
    monkeypatch.setattr(episode_repository, "episodes", repository)
    saved = _state()
    saved.settings = settings
    repository.write_state("episode", saved)

    [row] = await EpisodeStore(tmp_path / "nodes").list_episodes()

    assert row.type == settings.method

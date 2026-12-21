"""Give every test its own data root, so none reads or writes the real corpus.

`agent.state` reads ``$PACEDNAV_DATA_ROOT`` at import, and `agent.sim.world` derives
``GT_DIR`` and ``EPISODES_DIR`` from it, so the derived paths are re-pointed for a test that
needs a scratch root.
"""

from __future__ import annotations

from pathlib import Path
from collections.abc import Iterator

import a11
import pytest


@pytest.fixture
def scratch_episodes(tmp_path: Path) -> Iterator[Path]:
    """Point the episode directory at ``tmp_path``, leaving the ground truth in place.

    `agent.sim.world.EPISODES_DIR` and `agent.state.EPISODES_DIR` are module constants read at
    import, so both are rebound here and restored after.
    """
    from agent import state as episode_state
    from agent.sim import world

    episodes = tmp_path / "episodes"
    episodes.mkdir()
    before = (world.EPISODES_DIR, episode_state.EPISODES_DIR)
    world.EPISODES_DIR = episodes
    episode_state.EPISODES_DIR = episodes
    try:
        yield episodes
    finally:
        world.EPISODES_DIR, episode_state.EPISODES_DIR = before


@pytest.fixture(autouse=True)
def fresh_spatial_caches() -> Iterator[None]:
    """Start every test with empty routing, sight, approach and map-grid caches."""
    from agent.sim import world
    from agent.episode import queries
    from agent.mapping import floor_paths, frontier

    queries._ROUTING.clear()
    frontier._SIGHTS.clear()
    floor_paths._APPROACHES.clear()
    world.live_map_grids.cache_clear()
    yield


@pytest.fixture(autouse=True)
def scratch_episode_rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the episode index's row cache in ``tmp_path``, starting empty, so a test that lists
    episodes never reads or overwrites the real corpus's ``episode_rows.json``."""
    from agent.records import store

    monkeypatch.setattr(store, "ROWS_PATH", tmp_path / "episode_rows.json")
    monkeypatch.setattr(store, "_ROWS", {})
    monkeypatch.setattr(store, "_UNREADABLE", {})
    monkeypatch.setattr(store, "_rows_loaded", False)


@pytest.fixture(autouse=True)
def no_detector_service(monkeypatch: pytest.MonkeyPatch) -> None:
    """Detect nothing where an episode on detector perception captures, so no test starts the
    perception service."""
    from agent.sim import session
    from baselines.msgnav import perception

    monkeypatch.setattr(perception, "detector", lambda *_: session.no_objects)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    """Skip a test whose live segmentation needs the unbuilt IPA Voronoi library."""
    outcome = yield
    error = outcome.excinfo[1] if outcome.excinfo else None
    if (
        isinstance(error, a11.status.StatusException)
        and "IPA Voronoi is unavailable" in str(error)
        and "test_missing_native_library" not in item.name
    ):
        outcome.force_exception(
            pytest.skip.Exception("build the library with scripts/build_ipa_voronoi.py")
        )

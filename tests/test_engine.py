"""Typed engine operations, gates, and step accounting."""

from __future__ import annotations

from contextlib import nullcontext

import pytest
from a11 import status as a11_status

from agent import state, types
from agent.episode import creation, steps
from agent.benchmarks import metrics


def test_a_batch_tag_prefixes_the_minted_episode_id() -> None:
    episode_id = steps.minted_id("HM3D-Live", "house", 7, "batch-run-1")

    assert episode_id.startswith("batch-run-1-HM3D-house-s7-")


def test_a_live_episode_opens_with_an_empty_map(monkeypatch, tmp_path) -> None:
    """Opening persists the seeded pose without capturing or spending a step."""
    fresh = state.EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=7,
        live=state.LiveState(
            floor_index=0,
            position=[1.0, 0.0, 2.0],
            rotation=[0.0, 0.0, 0.0, 1.0],
        ),
        graph=state.GraphState(location=""),
    )
    writes = []
    monkeypatch.setattr(steps, "generate_house", lambda **_kwargs: fresh)
    monkeypatch.setattr(steps.world, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(
        steps.repository.episodes, "locked", lambda _episode_id: nullcontext(tmp_path)
    )
    monkeypatch.setattr(
        steps.repository.episodes,
        "write_state",
        lambda _episode_id, value: writes.append(value),
    )
    monkeypatch.setattr(
        steps.repository.episodes,
        "write_status",
        lambda *_args, **_kwargs: None,
    )

    episode_id, opened = steps.open_episode(episode_id="explicit-look")

    assert episode_id == "explicit-look"
    assert opened.graph.location == ""
    assert opened.live.captures == 0
    assert opened.live.evidence.floor_cells == {}
    assert opened.graph.steps == 0
    assert writes == [opened]


def test_an_episode_records_its_action_limit(monkeypatch, tmp_path) -> None:
    fresh = state.EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=7,
        live=state.LiveState(floor_index=0, position=[1.0, 0.0, 2.0]),
        graph=state.GraphState(location=""),
    )
    monkeypatch.setattr(steps, "generate_house", lambda **_kwargs: fresh)
    monkeypatch.setattr(steps.world, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(
        steps.repository.episodes, "locked", lambda _episode_id: nullcontext(tmp_path)
    )
    monkeypatch.setattr(steps.repository.episodes, "write_state", lambda *_args: None)
    monkeypatch.setattr(steps.repository.episodes, "write_status", lambda *_a, **_k: None)

    _episode_id, opened = steps.open_episode(
        episode_id="limited", instruction="Find a chair.",
    )

    assert metrics.action_limit(opened) == metrics.MAX_ACTIONS


@pytest.mark.parametrize(
    ("benchmark", "named", "recorded"),
    [
        ({"benchmark_episode": state.BenchmarkEpisode(benchmark="goat", split="val_unseen", index=0)}, None, "wide"),
        ({"benchmark_episode": state.BenchmarkEpisode(split="val_seen", index=0)}, None, "stretch"),
        ({}, None, "wide"),
        ({"benchmark_episode": state.BenchmarkEpisode(split="val_unseen", index=0)}, "habitat", "habitat"),
        ({"benchmark_episode": state.BenchmarkEpisode(benchmark="goat", split="val_unseen", index=0)}, "stretch", "stretch"),
    ],
)
def test_an_episode_naming_no_rig_plays_its_benchmarks_rig_or_the_wide_one(
    monkeypatch, tmp_path, benchmark, named, recorded
) -> None:
    fresh = state.EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=7,
        live=state.LiveState(floor_index=0, position=[1.0, 0.0, 2.0]),
        **benchmark,
        graph=state.GraphState(location=""),
    )
    monkeypatch.setattr(steps, "generate_house", lambda **_kwargs: fresh)
    monkeypatch.setattr(steps.world, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(
        steps.repository.episodes, "locked", lambda _episode_id: nullcontext(tmp_path)
    )
    monkeypatch.setattr(steps.repository.episodes, "write_state", lambda *_args: None)
    monkeypatch.setattr(steps.repository.episodes, "write_status", lambda *_a, **_k: None)

    _episode_id, opened = steps.open_episode(episode_id="rig", camera_rig=named)

    assert opened.live.camera_rig == recorded


def test_an_id_minted_by_another_process_first_mints_the_next(monkeypatch, tmp_path) -> None:
    """Two batch workers opening one house in one second each get an episode."""
    fresh = state.EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=7,
        graph=state.GraphState(location=""),
    )
    monkeypatch.setattr(steps, "generate_house", lambda **_kwargs: fresh)
    monkeypatch.setattr(steps.world, "EPISODES_DIR", tmp_path)
    taken = tmp_path / "stem" / "dashboard"
    taken.mkdir(parents=True)
    (taken / "state.json").write_text("{}")
    minted = iter(["stem", "stem-1"])
    monkeypatch.setattr(steps, "minted_id", lambda *_args: next(minted))
    monkeypatch.setattr(
        steps.repository.episodes, "locked", lambda _episode_id: nullcontext(tmp_path)
    )
    monkeypatch.setattr(steps.repository.episodes, "write_state", lambda *_args: None)
    monkeypatch.setattr(steps.repository.episodes, "write_status", lambda *_a, **_k: None)

    episode_id, _opened = steps.open_episode()

    assert episode_id == "stem-1"
    with pytest.raises(a11_status.StatusException, match="already exists"):
        steps.open_episode(episode_id="stem")


def test_live_finish_requires_a_close_answered_object() -> None:
    current = state.EpisodeState(
        dataset="HM3D-Live", house="house", seed=0,
        graph=state.GraphState(location="area"),
        live=state.LiveState(
            position=[0.0, 0.0, 0.0],
            instances={
                "bed": state.LiveInstance(
                    node_id="bed", category="bed", room="area",
                    position=[2.0, 0.5, 0.0],
                    aabb_min=[1.0, 0.0, -1.0],
                    aabb_max=[3.0, 1.0, 1.0],
                    pixels=100,
                ),
            },
        ),
    )
    answer = [
        types.NodeRef(
            kind="object", node_id="bed", room="area", label="bed",
        ),
    ]

    current.live.position = [-0.5, 0.0, 0.0]
    with pytest.raises(a11_status.StatusException, match="must be within 1 m"):
        steps._require_live_object_approach(current, answer)

    current.live.position = [0.5, 0.0, 0.0]
    steps._require_live_object_approach(current, answer)


def test_the_step_count_and_the_log_stay_in_step() -> None:
    episode = state.EpisodeState(
        dataset="Matterport",
        house="house",
        seed=0,
        graph=state.GraphState(location="area_0", visited_rooms={"area_0"}, visit_order=["area_0"]),
    )

    episode.graph.spend("look", "looked around area_0")
    episode.graph.spend("walk", "walked area_0 -> area_1", steps=2)
    episode.graph.walked(1.25)

    assert episode.graph.steps == 3, "spend preserves an explicit recorded cost"
    assert [entry.action for entry in episode.graph.log] == ["look", "walk"]
    assert episode.graph.history == ["looked around area_0", "walked area_0 -> area_1"]
    assert episode.graph.metres == 1.25


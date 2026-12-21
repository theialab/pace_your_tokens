"""The houses a live launch may open, per benchmark split."""

from __future__ import annotations

from types import SimpleNamespace

from agent.runs import planning


def _reader(hashes: set[str]) -> SimpleNamespace:
    return SimpleNamespace(scene_hashes=lambda _directory: hashes, ROOT="unused")


def test_houses_with_episodes_counts_each_materialized_scene(monkeypatch) -> None:
    monkeypatch.setattr(
        planning.world, "materialized_houses",
        lambda: [("D", "00-bbb"), ("D", "01-aaa"), ("D", "02-ccc")],
    )
    monkeypatch.setattr(planning.engine, "available_houses", lambda houses: houses)
    monkeypatch.setattr(planning, "_reader", lambda _split: (_reader({"aaa", "bbb", "zzz"}), "d"))
    monkeypatch.setattr(planning, "_scene_size", lambda _split, house: len(house))

    # ccc has no episode file and zzz no materialized house; both drop out.
    assert planning.houses_with_episodes("goat_val_unseen") == {"00-bbb": 6, "01-aaa": 6}


def test_houses_with_episodes_is_empty_without_episode_files(monkeypatch) -> None:
    monkeypatch.setattr(planning.world, "materialized_houses", lambda: [("D", "00-bbb")])
    monkeypatch.setattr(planning.engine, "available_houses", lambda houses: houses)
    monkeypatch.setattr(planning, "_reader", lambda _split: (_reader(set()), "d"))

    assert planning.houses_with_episodes("hm3d_val_unseen") == {}

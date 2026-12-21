"""Verify HM3D scene lookup across split and assembled roots."""

from pathlib import Path
from unittest.mock import AsyncMock

import pytest
from a11 import StatusCode
from a11 import status as a11_status

from agent import engine
from agent.sim import world
from agent import state as episode_state
from agent.actions.dashboard import get_corpus
from agent.sim import assets


def write_scene(root: Path, scene_id: str, split: str) -> Path:
    scene = root / scene_id
    scene.mkdir(parents=True)
    name = scene_id.split("-", 1)[1]
    for suffix in ("basis.glb", "basis.navmesh", "semantic.glb", "semantic.txt"):
        (scene / f"{name}.{suffix}").touch()
    config = root / f"hm3d_annotated_{split}_basis.scene_dataset_config.json"
    config.write_text("{}")
    return config


def test_shared_root_resolves_each_split_config(tmp_path, monkeypatch):
    monkeypatch.setattr(assets, "ASSET_ROOT", tmp_path)
    for split, scene in (("train", "00006-train"), ("val", "00009-val")):
        config = write_scene(tmp_path / split, scene, split)
        paths = assets.scene_paths(scene)
        assert Path(paths["glb"]).parent == tmp_path / split / scene
        assert Path(paths["scene_dataset_config"]) == config
    assert assets.available_scenes() == ["00006-train", "00009-val"]
    (tmp_path / "train/00006-train/train.semantic.txt").unlink()
    assert assets.available_scenes() == ["00009-val"]


@pytest.mark.parametrize("split", ["train", "val"])
def test_flat_root_resolves_release_config(tmp_path, monkeypatch, split):
    root = tmp_path / "assembled"
    config = write_scene(root, "00001-scene", split)
    monkeypatch.setattr(assets, "ASSET_ROOT", root)
    assert Path(assets.scene_paths("00001-scene")["scene_dataset_config"]) == config
    assert assets.available_scenes() == ["00001-scene"]


def test_split_root_does_not_read_sibling_split(tmp_path, monkeypatch):
    write_scene(tmp_path / "val", "00009-val", "val")
    monkeypatch.setattr(assets, "ASSET_ROOT", tmp_path / "train")
    with pytest.raises(a11_status.StatusException) as error:
        assets.scene_paths("00009-val")
    assert error.value.status.code == StatusCode.NOT_FOUND
    assert assets.available_scenes() == []


async def test_train_picker_filters_saved_val_houses(tmp_path, monkeypatch):
    write_scene(tmp_path / "train", "00006-train", "train")
    write_scene(tmp_path / "val", "00009-val", "val")
    monkeypatch.setattr(assets, "ASSET_ROOT", tmp_path / "train")
    header = episode_state.EpisodeHeader(dataset="HM3D-Live", house="00009-val", seed=1)
    monkeypatch.setattr(episode_state, "list_episodes", lambda: ["saved-val"])
    monkeypatch.setattr(episode_state, "read_episode_header", lambda _: header)
    candidates = [("HM3D-Live", "00006-train"), ("HM3D-Live", "00009-val"),
                  ("Matterport", "graph-house")]
    monkeypatch.setattr(world, "materialized_houses", lambda: candidates)
    output = AsyncMock()
    action = AsyncMock()
    action.__getitem__.return_value = output
    await get_corpus.get_corpus(action)
    corpus = output.finalize.call_args.args[0]
    assert corpus.houses == {"HM3D-Live": ["00006-train"], "Matterport": ["graph-house"]}
    assert corpus.episode_ids == ["saved-val"]
    assert corpus.episodes[0].house == "00009-val"
    assert engine.available_houses(candidates) == [candidates[0], candidates[2]]


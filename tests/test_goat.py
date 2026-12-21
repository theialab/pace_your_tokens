"""GOAT-Bench episodes as chains: the reader, the subtasks, the batch split and the record."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest
from a11 import status as a11_status

from agent import types
from agent.runs import planning
from agent.benchmarks import chains, goat
from agent.episode import steps
from agent.state import BenchmarkEpisode, EpisodeState, GraphState, Mission, Subtask

HOUSE = "00001-fakehouse"
SCENE = HOUSE.split("-", 1)[1]


def _goal(object_id: str, children: list[str] | None = None, desc: str = "") -> dict:
    return {
        "object_category": object_id.rsplit("_", 1)[0],
        "object_id": object_id,
        "children_object_categories": children or [],
        "lang_desc": desc,
        "view_points": [{"agent_state": {"position": [1.0, 0.0, 0.0]}}],
    }


@pytest.fixture()
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    content = tmp_path / "val_unseen" / "content"
    content.mkdir(parents=True)
    episodes = 2 * [{
        "episode_id": "0",
        "scene_id": f"hm3d/val/{HOUSE}/{SCENE}.basis.glb",
        "start_position": [2.0, 0.1, 3.0],
        "start_rotation": [0.0, 0.0, 0.0, 1.0],
        "tasks": [
            ["lamp table", "object", None],
            ["armchair", "description", "armchair_290"],
            ["armchair", "image", "armchair_291", 1],
            ["armchair", "description", "armchair_292"],
        ],
    }]
    goals = {
        f"{SCENE}.basis.glb_lamp table": [_goal("lamp table_274", children=["side table"])],
        f"{SCENE}.basis.glb_side table": [_goal("side table_12")],
        f"{SCENE}.basis.glb_armchair": [
            _goal("armchair_290", desc="the armchair by the window"),
            {**_goal("armchair_291"), "image_goals": [
                {"position": [0.0, 1.0, 0.0], "rotation": [0, 0, 0, 1], "hfov": 70,
                 "image_dimensions": [512, 512]},
                {"position": [2.0, 1.2, 1.0], "rotation": [0, 0.7, 0, 0.7], "hfov": 64,
                 "image_dimensions": [512, 512]},
            ]},
            _goal("armchair_292", desc=" ".join(["word"] * (goat.DESCRIPTION_WORDS + 1))),
        ],
    }
    with gzip.open(content / f"{SCENE}.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"episodes": episodes, "goals": goals}, handle)
    monkeypatch.setattr(goat, "ROOT", tmp_path)
    goat.scene_file.cache_clear()
    yield tmp_path
    goat.scene_file.cache_clear()


def test_a_goat_chain_plays_the_tasks_goat_bench_keeps_in_order(dataset: Path) -> None:
    ref = BenchmarkEpisode(benchmark="goat", split="val_unseen", index=0)

    assert goat.scene_hashes("val_unseen") == {SCENE}
    assert chains.positions(ref, HOUSE) == [0, 1, 2]
    assert chains.start_pose(ref, HOUSE, [0, 1, 2]) == ([2.0, 0.1, 3.0], [0.0, 0.0, 0.0, 1.0])
    specs = [chains.subtask_spec(ref, HOUSE, position) for position in range(3)]
    assert [(kind, category, worded) for kind, category, worded, _ in specs] == [
        ("object", "lamp table", "Can you find the lamp table?"),
        ("description", "armchair",
         "Could you find the object exactly described as the 'the armchair by the window'?"),
        ("image", "armchair", goat.PROMPTS["image"]),
    ]
    assert [[goal["object_id"] for goal in found] for *_, found in specs] == [
        ["lamp table_274", "side table_12"], ["armchair_290"], ["armchair_291"],
    ]
    with pytest.raises(a11_status.StatusException):
        goat.episode("val_unseen", HOUSE, 2)


def test_goat_splits_name_their_benchmark_and_directory() -> None:
    assert types.BENCHMARK_SPLITS["goat_val_unseen"] == ("goat", "val_unseen")
    assert set(types.BENCHMARK_SPLITS) == set(types.BenchmarkSplit.__args__)


def test_a_goat_chain_and_its_task_kinds_round_trip() -> None:
    ref = BenchmarkEpisode(benchmark="goat", split="val_unseen", index=3)
    image = Subtask.model_validate(
        {"episode": 2, "task": "image", "mission": {"instruction": goat.PROMPTS["image"]}}
    )

    assert BenchmarkEpisode.model_validate(ref.model_dump()) == ref
    assert "benchmark" not in BenchmarkEpisode(split="val_unseen", index=0).model_dump()
    assert Subtask.model_validate(image.model_dump()) == image
    assert "task" not in image.model_copy(update={"task": "object"}).model_dump()


def test_an_image_task_shows_the_picture_goat_bench_names(
    dataset: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ref = BenchmarkEpisode(benchmark="goat", split="val_unseen", index=0)

    instance, image, camera = chains.goal_camera(ref, HOUSE, 2)

    assert (instance, image) == ("armchair_291", 1)
    assert camera["hfov"] == 64 and camera["position"] == [2.0, 1.2, 1.0]
    assert chains.goal_camera(ref, HOUSE, 1) is None
    monkeypatch.setattr(chains, "GOAL_PICTURES", tmp_path / "pictures")
    path = chains.goal_picture_path("val_unseen", HOUSE, instance, image)
    assert path == tmp_path / "pictures" / "val_unseen" / HOUSE / "armchair_291_1.jpg"
    state = EpisodeState(
        dataset="HM3D-Live",
        house=HOUSE,
        seed=1,
        benchmark_episode=ref,
        active_subtask=0,
        subtasks=[Subtask(episode=2, task="image", mission=Mission(instruction="find it"))],
        graph=GraphState(location=""),
    )
    with pytest.raises(a11_status.StatusException, match="render_goat_goals"):
        steps._goal_image(state)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"\xff\xd8goal")
    assert steps._goal_image(state) == b"\xff\xd8goal"


def test_a_goat_sweep_runs_every_episode_of_each_scene(
    dataset: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(planning, "_houses", lambda: [("HM3D-Live", HOUSE)])
    planning._scene_size.cache_clear()

    assert planning._scene_size("goat_val_unseen", HOUSE) == 2
    assert planning._sweep_indices("goat_val_unseen", HOUSE) == [0, 1]
    planning._scene_size.cache_clear()

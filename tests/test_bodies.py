"""Bodies: the navmesh each is baked into, its rasters, and the record that names it."""

from __future__ import annotations

import pytest
from a11 import status as a11_status

from agent import engine, sim as sim_package
from agent.records import repository
from agent.sim import world
from agent.episode import steps
from agent.mapping import visual_memory, projection
from agent.sim import sim
from agent.state import (
    EpisodeState, GraphState, LiveState, BenchmarkEpisode, Mission, SearchGoal, Subtask,
)

GRID = {"gh": 1, "gw": 2, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.04, "floor_y": 0.0}


def test_each_body_bakes_into_a_navmesh_named_for_its_settings() -> None:
    assert sim.body_navmesh_path("00001-fakehouse").name == (
        "00001-fakehouse.radius0.18.height0.88.navmesh"
    )
    assert sim.body_navmesh_path("00001-fakehouse", "stretch").name == (
        "00001-fakehouse.radius0.17.height1.41.climb0.1.cell0.05.navmesh"
    )


def test_grids_carry_the_named_bodys_raster(monkeypatch: pytest.MonkeyPatch) -> None:
    index = {"live_map_grids": [{
        **GRID, "blocked": [[False, True]], "blocked_by_body": {"stretch": [[True, True]]},
    }]}
    monkeypatch.setattr(world, "house_index", lambda _dataset, _house: index)
    world.live_map_grids.cache_clear()

    habitat = world.live_map_grids("HM3D-Live", "house")
    stretch = world.live_map_grids("HM3D-Live", "house", "stretch")
    world.live_map_grids.cache_clear()

    assert habitat == [{**GRID, "blocked": [[False, True]]}]
    assert stretch == [{**GRID, "blocked": [[True, True]]}]


def test_a_body_without_a_raster_asks_for_a_rebake(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        world, "house_index",
        lambda _dataset, _house: {"live_map_grids": [{**GRID, "blocked": [[False, False]]}]},
    )
    world.live_map_grids.cache_clear()

    with pytest.raises(a11_status.StatusException, match="rebake_navmesh"):
        world.live_map_grids("HM3D-Live", "house", "stretch")
    world.live_map_grids.cache_clear()


def test_a_taller_body_obstructs_on_a_taller_band() -> None:
    assert projection.body_band(sim_package.BODIES["habitat"].height_m) == projection.BODY_BAND_M
    assert projection.body_band(sim_package.BODIES["stretch"].height_m)[1] == 1.41


def test_the_record_keeps_its_body_and_defaults_to_habitat() -> None:
    stretch = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=LiveState(body="stretch"),
        graph=GraphState(location=""),
    )
    old = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=LiveState(),
        graph=GraphState(location=""),
    )

    assert EpisodeState.from_json_text(stretch.to_json_text()).body == "stretch"
    assert "body" not in old.to_dict()["live"]
    assert old.body == "habitat"


def test_a_state_built_from_flat_live_fields_keeps_its_body() -> None:
    built = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location=""),
        live=LiveState(position=[0.0, 0.0, 0.0], floor_index=0, body="stretch"),
    )

    assert built.body == "stretch"


@pytest.mark.parametrize(
    ("name", "klass"),
    [("microwave", "appliance"), ("dishwasher", "appliance"), ("stool", "seating"),
     ("monitor", "electronics"), ("trash_can", "storage"), ("potted plant", "soft_furnishing_decor"),
     ("cup", "other_object"), ("chair", "seating"), ("oven", "appliance"), ("stove", "appliance"),
     ("range hood", "appliance"), ("ceiling light", "lighting"), ("light switch", "electronics")],
)
def test_a_detector_name_paints_its_map_class(name, klass) -> None:
    assert sim.semantic_class(name) == klass


def test_a_detector_episode_keeps_the_words_its_model_added() -> None:
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=LiveState(perception="detector", vocabulary=["exercise bike"]),
        graph=GraphState(location=""),
    )

    steps.add_vocabulary(state, [" Freezer ", "exercise bike", ""])

    assert state.live.vocabulary == ["exercise bike", "freezer"]
    assert EpisodeState.from_json_text(state.to_json_text()).live.vocabulary == state.live.vocabulary


def test_every_word_the_model_names_with_detect_joins_the_detected_words() -> None:
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=LiveState(perception="detector", vocabulary=["exercise bike"]),
        graph=GraphState(location=""),
    )
    steps.add_vocabulary(state, ["mug"])
    steps.add_vocabulary(state, ["Chair", "exercise bike", "freezer"], named=True)

    assert state.live.vocabulary == ["exercise bike", "mug", "freezer"]
    assert state.live.detected == ["chair", "exercise bike", "freezer"]
    assert EpisodeState.from_json_text(state.to_json_text()).live.detected == state.live.detected


def test_a_no_detector_episode_keeps_no_vocabulary() -> None:
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=LiveState(perception="no detector"),
        graph=GraphState(location=""),
    )

    steps.add_vocabulary(state, ["freezer"])

    assert state.live.vocabulary == []


@pytest.mark.parametrize(("perception", "added"), [
    ("detector", ["flowerpot", "exercise bike"]), ("no detector", []),
])
def test_each_task_adds_its_goal_to_the_detector_vocabulary(perception, added) -> None:
    def subtask(category: str) -> Subtask:
        goal = SearchGoal(category=category, targets=[])
        return Subtask(episode=0, mission=Mission(instruction=f"find a {category}", goal=goal))

    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        subtasks=[subtask("flowerpot"), subtask("book"), subtask("exercise bike")],
        live=LiveState(perception=perception),
        graph=GraphState(location=""),
    )
    for index in range(3):
        steps._open_subtask(state, index)

    assert state.live.vocabulary == added


def test_only_an_object_task_adds_its_category_to_the_detector(monkeypatch) -> None:
    categories = {0: "flowerpot", 1: "toy giraffe", 2: "exercise bike"}
    monkeypatch.setattr(
        steps.chains, "subtask_spec",
        lambda _ref, _house, position: ("image", categories[position], "", []),
    )

    def subtask(position: int, kind: str, bound: bool) -> Subtask:
        goal = SearchGoal(category=categories[position], targets=[]) if bound else None
        mission = Mission(instruction="find it", goal=goal)
        return Subtask(episode=position, task=kind, mission=mission)

    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        benchmark_episode=BenchmarkEpisode(benchmark="goat", split="val_unseen", index=0),
        subtasks=[
            subtask(0, "object", True), subtask(1, "description", False),
            subtask(2, "image", False),
        ],
        live=LiveState(perception="detector"),
        graph=GraphState(location=""),
    )
    for index in range(3):
        steps._open_subtask(state, index)

    assert state.live.vocabulary == ["flowerpot"]


def test_a_goal_image_survives_the_record_without_a_simulator(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(steps, "episode_dir", lambda _episode_id: tmp_path)
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        subtasks=[
            Subtask(episode=0, mission=Mission(instruction="a")),
            Subtask(episode=3, task="image", mission=Mission(instruction="b")),
        ],
        active_subtask=1,
        graph=GraphState(location=""),
    )

    steps._keep_goal_image("episode", state, b"\xff\xd8picture")
    restored = EpisodeState.from_json_text(state.to_json_text())

    assert restored.subtasks[1].goal_image == "goal_images/1.jpg"
    assert restored.subtasks[0].goal_image is None
    assert visual_memory.goal_image(tmp_path, restored.subtasks[1]) == b"\xff\xd8picture"
    assert visual_memory.goal_image(tmp_path, restored.subtasks[0]) == b""

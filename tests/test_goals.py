from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.episode import goals
from agent.sim import materialize, sim


def test_instruction_asks_for_the_category() -> None:
    assert goals.instruction("chair") == "Could you find a chair?"
    assert goals.instruction("armchair") == "Could you find an armchair?"


def test_live_door_materializes_as_an_object(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(materialize.relations, "compute_containment", lambda _objects: {})
    [door] = materialize._with_bounds(
        [
            {
                "object_id": "7",
                "category": "door",
                "center": [1.0, 2.0, 3.0],
                "size": [0.2, 2.0, 0.9],
            }
        ]
    )

    tree = materialize.build_region_tree("1", [door])
    node = next(one for one in tree["nodes"] if one.get("category") == "door")

    assert node["id"] == "obj_1_7"
    assert node["type"] == "object"
    assert tree["stats"] == {"object_count": 1, "structure_count": 1, "cycle_fixups": 0}
    assert sim.semantic_class("door") == "structural_fixture"


@pytest.mark.parametrize("raw", ["ceiling", "Ceiling", " ceiling "])
def test_live_map_drops_the_ceiling(raw: str) -> None:
    assert sim.semantic_class(raw) == ""


@pytest.mark.parametrize(
    ("raw", "semantic"),
    [
        ("ceiling light", "lighting"),
        ("vent", "other_object"),
        ("shower wall", "wall"),
        ("shower floor", "floor"),
        ("nightstand", "storage"),
        ("mattress", "sleeping"),
        ("tv", "electronics"),
        ("mini fridge", "appliance"),
        ("trash_can", "storage"),
        ("not a scannet class", "other_object"),
    ],
)
def test_live_map_colours_follow_the_scannet200_table(raw: str, semantic: str) -> None:
    assert sim.semantic_class(raw) == semantic


def test_live_materialization_nests_an_object_on_its_supporter() -> None:
    objects = materialize._with_bounds([
        {
            "object_id": "1", "category": "table",
            "center": [1.0, 0.25, 1.0], "size": [2.0, 0.5, 2.0],
        },
        {
            "object_id": "2", "category": "cup",
            "center": [1.0, 0.6, 1.0], "size": [0.4, 0.2, 0.4],
        },
    ])

    tree = materialize.build_region_tree("1", objects)

    assert {
        (edge["source"], edge["target"], edge["type"]) for edge in tree["edges"]
    } >= {("obj_1_1", "obj_1_2", "on")}


def test_live_materialization_rebuilds_an_unversioned_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(materialize.world, "GT_DIR", tmp_path)
    index = tmp_path / "HM3D-Live" / "scene" / "index.json"
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps({"live": True}))

    def fail_on_rebuild() -> None:
        raise RuntimeError("rebuild")

    monkeypatch.setattr(materialize.sim, "require", fail_on_rebuild)

    with pytest.raises(RuntimeError, match="rebuild"):
        materialize.materialize_scene("scene")


def test_rematerialized_grids_keep_recorded_floors_and_append_new_storeys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class Navmesh:
        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def bounds(self) -> tuple[float, float]:
            return 0.0, 0.0

        def floor_heights(self) -> list[float]:
            return [-1.41, 1.42]

        def walkable(self, _floor_y: float) -> list[list[bool]]:
            return [[True]]

        def walkable_on(self, _grid: dict) -> list[list[bool]]:
            return [[True]]

    monkeypatch.setattr(materialize.sim, "Navmesh", Navmesh)

    grids = materialize.map_grids("scene", kept=[1.39])

    assert [grid["floor_y"] for grid in grids] == [1.39, -1.41]


def test_an_object_stands_on_the_highest_storey_under_it_in_any_floor_order() -> None:
    floor_ys = [1.39, -1.41]

    assert materialize.storey_of(floor_ys, 2.0) == 0
    assert materialize.storey_of(floor_ys, -0.5) == 1
    assert materialize.storey_of(floor_ys, -3.0) == 1
    objects = [
        {"category": "chair", "center": [0.0, y, 0.0]} for y in (-1.0,) * 5 + (2.0,) * 5
    ]
    assert materialize.region_floors(objects, floor_ys) == [1, 0]


def test_target_position_uses_the_selected_floor_height() -> None:
    node = {"aabb_min": [2.0, 0.0, 4.0], "aabb_max": [4.0, 4.0, 8.0]}

    assert goals.node_position(node, floor_y=3.2) == [3.0, 3.2, 6.0]


def test_target_position_rejects_zero_bounds() -> None:
    node = {"aabb_min": [0.0, 0.0, 0.0], "aabb_max": [0.0, 0.0, 0.0]}

    assert goals.node_position(node, floor_y=3.2) is None


def test_bind_keeps_the_benchmark_category_and_its_instances(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nodes = [
        {"id": "tv", "type": "object", "category": "tv"},
        {"id": "monitor", "type": "object", "category": "monitor"},
        {"id": "screen", "type": "object", "category": "computer screen"},
    ]
    monkeypatch.setattr(goals.world, "room_tree_nodes", lambda *_args: nodes)

    goal = goals.bind("HM3D", "house", "tv or monitor", {"monitor", "screen"}, {"room"})

    assert goal.category == "tv or monitor"
    assert [node.node_id for node in goal.targets] == ["monitor", "screen"]

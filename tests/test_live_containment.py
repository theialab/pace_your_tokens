"""Nest live-episode objects under what their observed footprints and heights rest on."""

import pytest

from agent.mapping import nav, relations, wire
from agent.sim import session
from agent.state import EpisodeState, GraphState, LiveInstance, LiveState

GRID = {"gw": 60, "gh": 60, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.1, "floor_y": 0.0}


def _cells(x0: float, x1: float, z0: float, z1: float) -> list[int]:
    """The grid cells covering ``[x0, x1) x [z0, z1)``."""
    step = GRID["voxel_m"]
    return [
        row * GRID["gw"] + col
        for row in range(round(z0 / step), round(z1 / step))
        for col in range(round(x0 / step), round(x1 / step))
    ]


def _box(node_id: str, low: list[float], high: list[float], **kwargs) -> LiveInstance:
    """An instance whose footprint is its box's horizontal extent."""
    return LiveInstance(
        node_id=node_id, category=kwargs.pop("category", node_id), room="area_5000",
        aabb_min=low, aabb_max=high,
        position=[(a + b) / 2 for a, b in zip(low, high)],
        evidence_cells={0: _cells(low[0], high[0], low[2], high[2])}, pixels=100, **kwargs,
    )


def _state() -> EpisodeState:
    instances = {
        "floor": _box("floor", [0.0, -0.01, 0.0], [6.0, 0.01, 6.0], surface_kind="floor"),
        "wall": _box("wall", [5.0, 0.0, 0.0], [5.1, 2.5, 2.0], surface_kind="wall"),
        "table": _box("table", [0.5, 0.0, 0.5], [1.5, 0.5, 1.5]),
        "cup": _box("cup", [0.9, 0.5, 0.9], [1.1, 0.7, 1.1]),
        "box": _box("box", [3.0, 0.0, 3.0], [4.0, 1.0, 4.0]),
        "key": _box("key", [3.3, 0.2, 3.3], [3.7, 0.6, 3.7]),
        "picture": _box("picture", [4.9, 1.2, 0.5], [5.0, 1.6, 1.5]),
        "lamp": LiveInstance(
            node_id="lamp", category="lamp", room="area_5000", position=[5.0, 5.0, 5.0],
            pixels=30,
        ),
    }
    return EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(
            location="area_5000", visited_rooms={"area_5000"},
            visit_order=["area_5000"],
        ),
        live=LiveState(
            revealed_ids={"area_5000": ["table", "cup", "box", "key", "picture", "lamp"]},
            instances=instances,
        ),
    )


@pytest.fixture
def live(monkeypatch) -> EpisodeState:
    state = _state()
    session._record_supporters(state, 0)
    return state


def test_an_object_rests_on_the_lower_box_holding_its_footprint(live) -> None:
    found = nav._physical_supporters(live, 0, set(live.live.instances))

    assert found == {"cup": "table", "key": "box"}


def test_a_box_holding_a_sliver_of_the_footprint_supports_nothing(live) -> None:
    # A window frame above a vase by the wall: the vase's box holds one of its eight cells.
    live.live.instances["vase"] = _box("vase", [4.5, 0.0, 0.5], [4.9, 0.9, 0.6])
    live.live.instances["frame"] = _box("frame", [4.8, 0.8, 0.5], [4.9, 2.0, 1.3])

    found = nav._physical_supporters(live, 0, set(live.live.instances))

    assert "frame" not in found


def test_an_object_level_with_another_rests_on_neither(live) -> None:
    # A door and its frame stand on a rug: all three bottoms meet the floor.
    live.live.instances["rug"] = _box("rug", [2.0, 0.0, 4.0], [3.0, 0.02, 5.0])
    live.live.instances["frame"] = _box("frame", [2.2, 0.0, 4.4], [2.8, 2.1, 4.6])
    live.live.instances["door"] = _box("door", [2.3, 0.01, 4.45], [2.7, 2.0, 4.55])

    found = nav._physical_supporters(live, 0, set(live.live.instances))

    assert not {"rug", "frame", "door"} & set(found)


def test_a_pillow_rests_on_the_couch_holding_it_whole(live) -> None:
    # The couch's evidence is its back and seat edge, missing the seat the pillows hide.
    couch = _box("couch", [0.5, 0.0, 3.0], [2.5, 0.9, 4.0])
    couch.evidence_cells[0] = _cells(0.5, 2.5, 3.0, 3.3) + _cells(0.5, 2.5, 3.9, 4.0)
    lower = _box("lower", [1.0, 0.45, 3.4], [1.5, 0.65, 3.8])
    upper = _box("upper", [1.3, 0.6, 3.5], [1.8, 0.8, 3.9])
    live.live.instances.update({"couch": couch, "lower": lower, "upper": upper})

    found = nav._physical_supporters(live, 0, set(live.live.instances))

    assert found["lower"] == "couch"
    assert found["upper"] == "couch"


def test_a_smaller_object_beneath_supports_nothing(live) -> None:
    live.live.instances["coaster"] = _box("coaster", [0.95, 0.45, 0.95], [1.05, 0.5, 1.05])

    found = nav._physical_supporters(live, 0, set(live.live.instances))

    assert found["cup"] == "table"


def test_a_recompute_clears_a_supporter_no_contact_holds(live) -> None:
    live.live.instances["cup"].aabb_min[1] = 1.5
    live.live.instances["cup"].aabb_max[1] = 1.7

    session._record_supporters(live, 0)

    assert live.live.instances["cup"].supporter == ""


def test_live_nodes_nest_by_physical_supporter(live) -> None:
    roots = nav._live_nodes(live, "area_5000")

    by_label = {root.label: root for root in roots}
    assert set(by_label) == {"table_1", "box_1", "picture_1", "lamp_1"}
    assert [child.label for child in by_label["table_1"].children] == ["cup_1"]
    assert [child.label for child in by_label["box_1"].children] == ["key_1"]
    assert by_label["lamp_1"].children == []


def test_live_graph_draws_one_relation_under_an_object(live, monkeypatch) -> None:
    monkeypatch.setattr(wire.object_groups, "groups", lambda *_: [])

    graph = wire.live_graph(live)

    relations = {(edge.source, edge.target): edge.type for edge in graph.edges}
    assert relations[("area_5000/table_1", "area_5000/cup_1")] == "on"
    assert relations[("area_5000/box_1", "area_5000/key_1")] == "on"
    assert relations[("area_5000", "area_5000/table_1")] == "in"


def test_live_graph_hangs_a_wall_window_from_its_area(monkeypatch) -> None:
    monkeypatch.setattr(wire.object_groups, "groups", lambda *_: [])
    state = _state()
    state.live.instances.update({
        "wall": LiveInstance(
            node_id="wall", category="wall", surface_kind="wall", room="area_5000",
            evidence_cells={0: [1]}, pixels=100,
        ),
        "window": LiveInstance(
            node_id="window", category="window", room="area_5000",
            supporter="wall",
            evidence_cells={0: [2]}, pixels=100,
        ),
    })
    state.live.revealed_ids["area_5000"].extend(["wall", "window"])

    graph = wire.live_graph(state)

    assert not any(node.id == "area_5000/wall" for node in graph.nodes)
    assert ("area_5000", "area_5000/window") in {
        (edge.source, edge.target) for edge in graph.edges
    }


def test_live_graph_draws_unplaced_object_without_an_edge(monkeypatch) -> None:
    monkeypatch.setattr(wire.object_groups, "groups", lambda *_: [])
    state = _state()
    state.live.instances["toilet"] = LiveInstance(
        node_id="toilet", category="toilet", pixels=100,
        evidence_cells={0: [99]},
    )
    state.live.revealed_ids[""] = ["toilet"]

    graph = wire.live_graph(state)

    orphan = next(node for node in graph.nodes if node.id == "unplaced/toilet")
    assert orphan.label == "toilet"
    assert orphan.room_id is None
    assert not any(
        edge.source == orphan.id or edge.target == orphan.id for edge in graph.edges
    )


def test_live_graph_omits_supporting_floor_plane(monkeypatch) -> None:
    monkeypatch.setattr(wire.object_groups, "groups", lambda *_: [])
    state = _state()
    state.live.instances.update({
        "floor": LiveInstance(
            node_id="floor", category="floor", pixels=100, evidence_cells={0: [0]},
            aabb_min=[0.0, 0.0, 0.0], aabb_max=[0.25, 0.05, 0.25],
        ),
        "doormat": LiveInstance(
            node_id="doormat", category="doormat", pixels=100, evidence_cells={0: [8]},
            aabb_min=[0.5, 0.05, 0.5], aabb_max=[1.5, 0.1, 1.5],
        ),
    })
    state.live.revealed_ids[""] = ["floor", "doormat"]

    graph = wire.live_graph(state)

    assert not any(node.id == "unplaced/floor" for node in graph.nodes)
    assert any(node.id == "unplaced/doormat" for node in graph.nodes)


def test_live_graph_omits_unplaced_surfaces(monkeypatch) -> None:
    monkeypatch.setattr(wire.object_groups, "groups", lambda *_: [])
    state = _state()
    state.live.instances["wall"] = LiveInstance(
        node_id="wall", category="wall", pixels=100,
        evidence_cells={0: [99]},
    )
    state.live.revealed_ids[""] = ["wall"]

    graph = wire.live_graph(state)

    assert not any(node.id == "unplaced/wall" for node in graph.nodes)


def test_a_wall_mirror_hangs_on_the_wall_behind_it_not_the_wall_at_its_corner() -> None:
    def obj(object_id: str, low: list[float], high: list[float]) -> dict:
        center = [(a + b) / 2 for a, b in zip(low, high)]
        size = [b - a for a, b in zip(low, high)]
        return {
            "object_id": object_id, "center": center, "size": size,
            "bbox": relations.object_aabb_corners(center, size),
        }

    mirror = obj("mirror", [3.28, 3.6, -0.28], [3.31, 4.6, 0.93])
    corner = obj("corner", [3.25, 2.7, -0.35], [3.95, 4.8, -0.26])
    behind = obj("behind", [3.31, 2.7, -0.28], [3.37, 5.2, 2.6])

    found = relations.compute_containment([corner, mirror, behind])

    assert relations.face_contact(behind, mirror) > 1.0 > relations.face_contact(corner, mirror)
    assert found["hanging_on"] == {"corner": [], "mirror": [], "behind": ["mirror"]}

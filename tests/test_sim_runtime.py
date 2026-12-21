"""Process-local live publications and their wire projection."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

from agent.mapping import wire
from agent.sim import runtime, session
from agent.state import (
    AreaName,
    EpisodeState,
    GraphState,
    LiveArea,
    LiveInstance,
    LiveState,
    SurveyEvidence,
)


def test_route_publication_copies_and_clears() -> None:
    registry = runtime.LiveRuntimeRegistry()
    route = [[1.0, 2.0, 3.0]]

    registry.remember_route("episode", route)
    route[0][0] = 9.0
    published = registry.latest_route("episode")
    published[0][0] = 8.0

    assert registry.latest_route("episode") == [[1.0, 2.0, 3.0]]
    registry.remember_route("episode", [])
    assert registry.latest_route("episode") == []


def test_sensor_frames_use_only_the_matching_open_scene() -> None:
    registry = runtime.LiveRuntimeRegistry()
    calls = []
    scene = SimpleNamespace(
        sensor_frames=lambda position, rotation: calls.append((position, rotation)) or {
            "colour": b"fresh"
        }
    )
    registry._scene = (("HM3D-Live", "house"), scene)

    assert registry.sensor_frames(
        "HM3D-Live", "house", [1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0]
    ) == {"colour": b"fresh"}
    assert calls == [([1.0, 2.0, 3.0], [0.0, 0.0, 0.0, 1.0])]
    assert registry.sensor_frames("HM3D-Live", "other", [], []) is None


def test_scene_switch_defers_close_while_the_old_scene_is_in_use(monkeypatch) -> None:
    registry = runtime.LiveRuntimeRegistry()
    first = SimpleNamespace(close=Mock())
    second = SimpleNamespace(close=Mock())
    scenes = iter((first, second))
    monkeypatch.setattr(runtime.sim, "open_scene", lambda *_args, **_kwargs: next(scenes))

    with registry.using_scene("HM3D-Live", "first") as held:
        assert held is first
        assert registry.scene_for("HM3D-Live", "second") is second
        first.close.assert_not_called()

    first.close.assert_called_once_with()
    second.close.assert_not_called()


def test_release_defers_close_while_the_scene_is_in_use(monkeypatch) -> None:
    registry = runtime.LiveRuntimeRegistry()
    scene = SimpleNamespace(close=Mock())
    monkeypatch.setattr(runtime.sim, "open_scene", lambda *_args, **_kwargs: scene)

    with registry.using_scene("HM3D-Live", "house"):
        assert registry.release_scene()
        scene.close.assert_not_called()

    scene.close.assert_called_once_with()


def test_live_survey_projects_area_names_and_transient_route(monkeypatch) -> None:
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(
            location="region_4",
            visited_rooms={"region_4"},
            visit_order=["region_4"],
            area_names={
                "region_4": AreaName(
                    alias="kitchen_1", name="kitchen", evidence=["area_0/sink_0"],
                ),
            },
        ),
        live=LiveState(position=[1.0, 0.0, 2.0], rotation=[0.0, 0.0, 0.0, 1.0]),
    )
    # The house is never materialized here.
    monkeypatch.setattr(wire.world, "live_map_grids", lambda *_: [])
    monkeypatch.setattr(
        wire.session, "latest_route", lambda episode_id: [[1.0, 0.0, 2.0]]
    )

    survey = wire.live_survey(state, episode_id="episode")

    # The graph draws the compact area id and keeps the area's name separate.
    assert survey.graph.nodes[0].label == "A0"
    assert survey.area_names == {"region_4": "kitchen"}
    assert survey.route == [[1.0, 0.0, 2.0]]


def test_name_only_delta_updates_the_live_dashboard_graph(monkeypatch) -> None:
    before = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="region_4", visited_rooms={"region_4"},
                         visit_order=["region_4"]),
        live=LiveState(position=[1.0, 0.0, 2.0], rotation=[0.0, 0.0, 0.0, 1.0]),
    )
    after = before.model_copy(deep=True)
    after.graph.area_names["region_4"] = AreaName(
        alias="kitchen_1", name="kitchen", evidence=["area_0/sink_0"],
    )
    monkeypatch.setattr(wire.world, "live_map_grids", lambda *_: [])

    delta = wire.map_delta("episode", before, after, 10, 11)

    assert delta.trail == []
    assert delta.survey is not None
    assert delta.survey.area_names == {"region_4": "kitchen"}


def test_merged_areas_keep_both_names_until_renamed() -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(
            location="left", visited_rooms={"left", "right"},
            visit_order=["left", "right"],
            area_names={
                "left": AreaName(alias="kitchen_1", name="kitchen", evidence=["area_0/sink"]),
                "right": AreaName(alias="living_room_1", name="living room",
                                  evidence=["area_1/tv"]),
            },
            area_aliases={"kitchen_1": "left", "living_room_1": "right"},
        ),
        live=LiveState(),
    )
    known = [
        LiveArea(id="left", core=[1], cells=[1]),
        LiveArea(id="right", core=[2], cells=[2]),
    ]
    found = [LiveArea(id="left", core=[1, 2], cells=[1, 2])]

    session._reconcile_area_refs(state, known, found)

    claim = state.graph.area_names["left"]
    assert claim.display_name == "kitchen / living room"
    assert claim.display_alias == "kitchen_1 / living_room_1"
    assert claim.inherited[0].evidence == ["area_1/tv"]
    assert state.graph.area_aliases["living_room_1"] == "left"
    assert "right" not in state.graph.area_names
    assert AreaName.model_validate_json(claim.model_dump_json()) == claim


def test_the_seed_picks_a_floor_and_orders_the_rest_behind_it() -> None:
    """A live episode's floor comes from its seed, evenly, and `agent-graph-play` mirrors it."""
    from collections import Counter

    from agent.sim import sim

    assert sim._seeded_floors(3, 4) == [3, 0, 1, 2]
    assert sorted(sim._seeded_floors(3, 4)) == [0, 1, 2, 3], "every floor is a fallback"
    assert sim._seeded_floors(0, 0) == []

    picked = Counter(sim._seeded_floors(seed, 3)[0] for seed in range(999))
    assert set(picked.values()) == {333}, picked
    assert all(sim._seeded_floors(seed, 2)[0] == seed % 2 for seed in range(20)), (
        "`agent-graph-play` computes the same `seed % floors` for its preview"
    )


def test_a_node_in_an_unentered_area_draws_its_own_unentered_block(monkeypatch) -> None:
    """A look through an opening places a node in an area bound to that area's own block.

    The area need not be entered to draw one: registering `visit_order` the moment anything in
    it is revealed (`agent.episode.moves.register_area`) gives it a display id, so
    `nav.find_node_ref` reaches its nodes by that area and `nav_state.md` marks the block
    its own block rather than collapsing it into an undifferentiated list.
    """
    from agent.mapping import nav
    from agent.state import LiveInstance

    # The house is never materialized here, and the live branch is what the labels come off.

    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(
            location="area_1",
            visited_rooms={"area_1"},
            visit_order=["area_1", "area_9"],
        ),
        live=LiveState(
            position=[0.0, 0.0, 0.0],
            revealed_ids={
                "area_1": ["obj_1", "obj_2"],
                "area_9": ["obj_3", "obj_4", "obj_5"],
            },
            instances={
                "obj_1": LiveInstance(node_id="obj_1", category="couch", room="area_1", pixels=10),
                "obj_2": LiveInstance(node_id="obj_2", category="wall", room="area_1", pixels=10),
                "obj_3": LiveInstance(node_id="obj_3", category="led tv", room="area_9", pixels=10),
                "obj_4": LiveInstance(node_id="obj_4", category="wall", room="area_9", pixels=10),
                "obj_5": LiveInstance(node_id="obj_5", category="led tv", room="area_9", pixels=8),
            },
        ),
    )

    assert nav.rendered_rooms(state) == ["area_1", "area_9"]
    assert nav.find_node_ref(state, "led_tv_1") == [("area_9", "obj_3")]
    assert nav.find_node_ref(state, "led_tv_2") == [("area_9", "obj_5")]

    doc = nav.project(state)
    unentered = doc.room(nav.room_display_id(state, "area_9"))
    assert unentered is not None
    assert not unentered.entered
    text = doc.render()
    assert f"## {unentered.display_id}" in text


def test_an_empty_segmented_area_draws_an_unentered_block(monkeypatch) -> None:
    from agent.mapping import nav

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(
            location="occupied", visited_rooms={"occupied"},
            visit_order=["occupied", "empty"],
        ),
        live=LiveState(
            areas={0: [LiveArea(id="occupied"), LiveArea(id="empty")]},
        ),
    )

    assert nav.rendered_rooms(state) == ["occupied", "empty"]
    empty = nav.project(state).room("A1")
    assert empty is not None
    assert not empty.entered
    assert empty.nodes == []


def test_revealed_instance_moves_out_of_its_previous_area() -> None:
    from agent.sim import session
    from agent.state import LiveInstance

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="old"),
        live=LiveState(
            revealed_ids={"old": ["chair", "lamp"], "new": ["chair"]},
            instances={
                "chair": LiveInstance(
                    node_id="chair", category="chair", room="new", pixels=10,
                ),
                "lamp": LiveInstance(
                    node_id="lamp", category="lamp", room="old", pixels=10,
                ),
            },
        ),
    )

    session._rehome_revealed(state)

    assert state.live.revealed_ids == {"new": ["chair"], "old": ["lamp"]}


def test_entered_area_resegments_when_wall_evidence_arrives() -> None:
    from agent.mapping import areas
    from agent.sim import session

    width, height = 140, 60
    grid = {
        "gw": width, "gh": height, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 0.04, "floor_y": 0.0,
    }

    def cells(row0, row1, col0, col1):
        return {
            row * width + col
            for row in range(row0, row1)
            for col in range(col0, col1)
        }

    room = cells(5, 55, 5, 135)
    divider = cells(5, 25, 69, 71) | cells(45, 55, 69, 71)
    floor = room - divider
    walls = set(divider)
    for cell in room:
        row, col = divmod(cell, width)
        for d_row in (-1, 0, 1):
            for d_col in (-1, 0, 1):
                near_row, near_col = row + d_row, col + d_col
                near = near_row * width + near_col
                if (
                    0 <= near_row < height
                    and 0 <= near_col < width
                    and near not in room
                ):
                    walls.add(near)
    before = areas.segment(grid, 0, cells(5, 55, 71, 135), set())
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(
            location=before[0].id,
            visited_rooms={before[0].id},
            visit_order=[before[0].id],
        ),
        live=LiveState(
            position=[4.0, 0.0, 1.2],
            areas={0: before},
            evidence=SurveyEvidence(
                floor_cells={0: floor}, nav_wall_cells={0: divider},
                wall_cells={0: walls},
            ),
        ),
    )

    found = session.resegment(state, grid, 0)

    assert len(before) == 1
    assert len(found) == 2
    assert before[0].id in {area.id for area in found}
    holding = areas.holding(
        grid, areas.index(found), session.cell_of(grid, 4.0, 1.2),
    )
    assert holding == state.graph.location


def test_resegmentation_rehomes_an_instance_from_an_obsolete_area() -> None:
    grid = {
        "gw": 4, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="current"),
        live=LiveState(
            instances={
                "chair": LiveInstance(
                    node_id="chair", category="chair", room="obsolete", pixels=10,
                    position=[2.5, 0.0, 0.5],
                ),
            },
            revealed_ids={"obsolete": ["chair"]},
        ),
    )

    session._place_instances(state, grid, {0: "current", 1: "current", 2: "new", 3: "new"})
    session._rehome_revealed(state)

    assert state.live.instances["chair"].room == "new"
    assert state.live.revealed_ids == {"new": ["chair"]}


def test_resegmentation_keeps_a_window_with_its_wall(monkeypatch) -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="inside"),
        live=LiveState(
            instances={
                "wall": LiveInstance(
                    node_id="wall", category="wall", surface_kind="wall",
                    room="inside", evidence_cells={0: [1]}, pixels=20,
                ),
                "window": LiveInstance(
                    node_id="window", category="window", room="other",
                    evidence_cells={0: [2]}, pixels=20,
                ),
            },
            revealed_ids={"inside": ["wall"], "other": ["window"]},
        ),
    )
    monkeypatch.setattr(
        session.nav, "_physical_supporters",
        lambda *_: {"window": "wall"},
    )

    session._record_supporters(state, 0)
    session._rehome_revealed(state)

    window = state.live.instances["window"]
    assert (window.room, window.supporter) == ("inside", "wall")
    assert state.live.revealed_ids == {"inside": ["wall", "window"]}


def test_route_fold_files_chains_from_recorded_supporters(monkeypatch) -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="inside"),
        live=LiveState(
            instances={
                "wall": LiveInstance(
                    node_id="wall", category="wall", surface_kind="wall",
                    room="inside", evidence_cells={0: [1]}, pixels=20,
                ),
                "window": LiveInstance(
                    node_id="window", category="window", room="other",
                    evidence_cells={0: [2]}, pixels=20,
                    supporter="wall",
                ),
            },
        ),
    )

    def classify(*_args):
        raise AssertionError("a route fold classifies no containment")

    monkeypatch.setattr(session.nav, "_physical_supporters", classify)

    session._record_supporters(state, 0, observe=False)

    window = state.live.instances["window"]
    assert (window.room, window.supporter) == ("inside", "wall")


def test_containment_chain_shares_its_top_supporters_area(monkeypatch) -> None:
    def instance(node_id: str, room: str, surface_kind: str | None = None) -> LiveInstance:
        return LiveInstance(
            node_id=node_id, category=node_id, surface_kind=surface_kind,
            room=room, evidence_cells={0: [1]}, pixels=20,
        )

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="kitchen"),
        live=LiveState(
            instances={
                "floor": instance("floor", "dining", "floor"),
                "cabinet": instance("cabinet", "kitchen"),
                "counter": instance("counter", "nook"),
                "sink": instance("sink", "nook"),
                "railing": instance("railing", ""),
                "platform": instance("platform", "hall"),
            },
            revealed_ids={
                "dining": ["floor"], "kitchen": ["cabinet"], "nook": ["counter", "sink"],
                "": ["railing"], "hall": ["platform"],
            },
        ),
    )
    monkeypatch.setattr(
        session.nav, "_physical_supporters",
        lambda *_: {
            "cabinet": "floor",
            "counter": "cabinet",
            "sink": "counter",
            "platform": "railing",
        },
    )

    session._record_supporters(state, 0)
    session._rehome_revealed(state)

    rooms = {node_id: inst.room for node_id, inst in state.live.instances.items()}
    assert rooms == {
        "floor": "dining", "cabinet": "kitchen", "counter": "kitchen", "sink": "kitchen",
        "railing": "hall", "platform": "hall",
    }
    assert state.live.revealed_ids == {
        "dining": ["floor"], "kitchen": ["cabinet", "counter", "sink"],
        "hall": ["platform", "railing"],
    }


def test_resegmentation_recovers_a_crossing_from_the_walked_trail() -> None:
    grid = {
        "gw": 4, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="right"),
        live=LiveState(
            position=[3.5, 0.0, 0.5],
            pose_history=[[0.5, 0.0, 0.5], [1.5, 0.0, 0.5], [3.5, 0.0, 0.5]],
        ),
    )
    found = [
        LiveArea(id="left", cells=[0, 1]),
        LiveArea(id="right", cells=[3]),
    ]

    session._reconcile_walked_areas(state, grid, found)

    assert state.graph.traversed_edges == {("left", "right")}
    assert state.graph.visited_rooms == {"left", "right"}
    assert state.live.evidence.floor_cells == {}


def test_area_partition_only_delta_updates_the_dashboard(monkeypatch) -> None:
    before = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area_0"), live=LiveState(),
    )
    after = before.model_copy(deep=True)
    after.live.areas = {
        0: [LiveArea(id="area_0", cells=[1, 2], floor_index=0)],
        1: [LiveArea(id="area_3", cells=[3], floor_index=1)],
    }
    monkeypatch.setattr(wire.world, "live_map_grids", lambda *_: [])

    delta = wire.map_delta("episode", before, after, 10, 11)

    assert delta.survey is not None
    assert [(area.floor_index, area.cells) for area in delta.survey.areas] == [
        (0, [1, 2]), (1, [3]),
    ]
    restored = wire.LiveSurvey.model_validate_json(delta.survey.model_dump_json())
    assert restored.areas == delta.survey.areas

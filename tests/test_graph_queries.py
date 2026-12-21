"""Queries use observed references and surveyed routes without changing episode state."""

import asyncio
from types import SimpleNamespace

import a11
import pytest
from a11 import status as a11_status
from a11.sdk import llm

from agent import actions, engine, state as models, types
from agent.episode import text_map
from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent.actions import play_episode, stalls
from agent.actions.skills import move as move_action
from agent.episode import queries
from agent.episode import recall as episode_recall
from agent.mapping.floor_paths import FloorPaths, cells_with_clearance, pose_connector
from agent.mapping import floor_paths, frontier, wire
from agent.sim import session
from agent.records.repository import EpisodeRepository
from agent.episode.session import EpisodeSession


def walk_numbers(batch) -> list[int]:
    """The batch numbers of a hypothesis batch's walks, in batch order."""
    return [index for index, entry in enumerate(batch.candidates, 1) if entry.action == "walk"]


def look_numbers(batch) -> list[int]:
    """The batch numbers of a hypothesis batch's looks, in batch order."""
    return [index for index, entry in enumerate(batch.candidates, 1) if entry.action == "look"]


@pytest.fixture
def observed(monkeypatch, tmp_path):
    grid = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)
    cells = set(range(35)) - {3, 10, 17, 24, 33}
    state = models.EpisodeState(
        dataset="HM3D-Live", house="query-test", seed=1,
        graph=models.GraphState(location="raw", visited_rooms={"raw"}, visit_order=["raw"]),
        live=models.LiveState(
            floor_index=0, position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=models.SurveyEvidence(floor_cells={0: cells}),
            instances={
                "a": models.LiveInstance(node_id="a", category="chair", room="raw", pixels=1,
                                         position=[4.5, 0.0, 1.5], evidence_cells={0: [11]}),
                "b": models.LiveInstance(node_id="b", category="chair", room="raw", pixels=1,
                                         position=[1.5, 0.0, 4.5], evidence_cells={0: [29]}),
                "hidden": models.LiveInstance(node_id="hidden", category="sofa", room="raw", pixels=1,
                                              position=[0.5, 0.0, 0.5]),
            },
            revealed_ids={"raw": ["a", "b"]},
            areas={0: [models.LiveArea(id="raw", core=[8], cells=sorted(cells))]},
            openings={"raw": [models.Frontier(id="raw/1", cells=[34], position=[6.5, 0, 4.5])]},
        ),
    )
    monkeypatch.setattr(world, "house_index", lambda *_: {"live": True, "rooms": {}, "nodes": {},
                                                       "edges": [], "live_map_grids": [grid]})
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create("query-test", state)
    return state, grid, episodes


def test_shortest_path_uses_the_observed_detour(observed):
    state, grid, _ = observed
    paths = FloorPaths(grid, state.live.evidence.floor_cells[0], state.live.position)
    distance, points = paths.route({11})
    assert distance > 3
    assert any(point[2] == 4.5 for point in points)
    assert all(paths.cell(point) in paths.cells for point in points)


def test_unknown_cells_and_diagonal_corners_do_not_connect():
    grid = dict(gw=2, gh=2, min_x=0, min_z=0, voxel_m=1)
    paths = FloorPaths(grid, {0, 3}, [0.5, 0, 0.5])
    assert paths.route({3}) == (None, [])
    assert paths.route({0}) == (0, [[0.5, 0, 0.5]])

    bounded = FloorPaths(grid, {0, 1, 2, 3}, [0.5, 0, 0.5], max_distance=1.0)
    assert bounded.route({3}) == (None, [])


def test_obstacle_clearance_removes_nearby_floor_cells():
    grid = dict(gw=7, gh=3, min_x=0, min_z=0, voxel_m=0.1)

    cells = cells_with_clearance(grid, range(21), {10}, 0.18)

    assert 10 not in cells
    assert 9 not in cells
    assert 3 not in cells
    assert 1 in cells


def test_unknown_routing_admits_unseen_cells_but_not_observed_walls():
    grid = dict(gw=3, gh=1, min_x=0, min_z=0, voxel_m=1)

    open_cells = floor_paths.routing_cells(
        grid, {0, 2}, set(), [0.5, 0.0, 0.5], 0.18, unknown_walkable=True,
    )
    divided = floor_paths.routing_cells(
        grid, {0, 2}, {1}, [0.5, 0.0, 0.5], 0.18, unknown_walkable=True,
    )

    assert open_cells == {0, 1, 2}
    assert divided == {0, 2}


def test_contact_cells_leave_routing_with_their_edge_neighbours():
    grid = dict(gw=5, gh=1, min_x=0, min_z=0, voxel_m=0.1)

    cells = floor_paths.routing_cells(
        grid, set(range(5)), set(), [0.05, 0.0, 0.05], 0.18, contacts={2},
    )

    assert cells == {0, 4}


def test_body_beside_a_contact_escapes_away_from_it():
    grid = dict(gw=5, gh=1, min_x=0, min_z=0, voxel_m=0.1)

    cells = floor_paths.routing_cells(
        grid, set(range(5)), set(), [0.15, 0.0, 0.05], 0.18, contacts={2},
    )

    assert cells == {0, 1, 4}


def test_pose_connector_uses_navmesh_without_surveying_its_cells():
    grid = dict(
        gw=5, gh=3, min_x=0, min_z=0, voxel_m=1,
        blocked=[
            [False, False, True, False, False],
            [False, False, False, False, False],
            [False, False, False, False, False],
        ],
    )
    surveyed = {4}

    connector = pose_connector(grid, surveyed, [0.5, 0.0, 0.5])

    assert {0, 4} <= connector
    assert floor_paths.FloorPaths(grid, connector, [0.5, 0.0, 0.5]).route({4})[1]
    assert surveyed == {4}


def test_visible_paths_connect_an_unsurveyed_robot_pose_to_observed_floor(observed):
    state, grid, _ = observed
    grid["blocked"] = [[False] * 7 for _ in range(5)]
    state.live.evidence.floor_cells[0] -= {8, 9}
    before = set(state.live.evidence.floor_cells[0])

    paths = queries.VisiblePaths(state)

    assert paths.paths.cell(state.live.position) in paths.paths.distance
    assert paths.route("A0/chair_1").status == "reachable"
    assert state.live.evidence.floor_cells[0] == before


def test_visible_paths_measure_the_route_over_unsurveyed_cells(observed):
    state, _, _ = observed

    route = queries.VisiblePaths(state).route("A0/chair_1")

    assert route.status == "reachable"
    assert route.unseen_m == pytest.approx(1.0)
    assert "(1.00 m unseen)" in route.render()


def test_visible_paths_escape_from_a_pose_outside_clearance(observed, monkeypatch):
    state, _, _ = observed
    monkeypatch.setattr(floor_paths, "cells_with_clearance", lambda *_args: {16})

    paths = queries.VisiblePaths(state)

    assert 16 in paths.paths.distance


def test_area_on_another_floor_is_unplaced_from_the_current_floor(observed):
    state, _, _ = observed
    state.graph.visited_rooms.add("upper")
    state.graph.visit_order.append("upper")
    state.live.areas[1] = [models.LiveArea(id="upper", core=[0], cells=[0])]
    paths = queries.VisiblePaths(state)

    route = paths.route("A1")

    assert route.status == "target_unplaced"
    assert route.points == []


def test_queries_preserve_state_and_match_only_revealed_objects(observed):
    state, _, episodes = observed
    episodes.write_state("query-test", state)
    before = episodes.read_state("query-test").to_json_text()
    found = queries.find(engine.load_state("query-test"), category="CHAIR")
    assert [item.ref for item in found.matches] == ["A0/chair_1", "A0/chair_2"]
    assert queries.find(engine.load_state("query-test"), category="sofa").matches == []
    area = queries.find(engine.load_state("query-test"), kind="any", area="A0")
    assert area.document is not None and area.document.area == "A0"
    assert "chair" in area.document.text
    assert [item.ref for item in area.matches] == [
        "A0/chair_1", "A0/chair_2", "A0:F1",
    ]
    assert engine.path("query-test", "A0/chair_1").status == "reachable"
    assert episodes.read_state("query-test").to_json_text() == before


def test_an_area_recall_folds_and_a_node_recall_lists_exact_labels(observed):
    area = queries.find(engine.load_state("query-test"), kind="any", area="A0")
    category = queries.find(engine.load_state("query-test"), kind="any", area="A0", node="chair")
    exact = queries.find(engine.load_state("query-test"), kind="any", area="A0", node="chair_2")

    assert "chair x2" in area.document.text and "chair_1" not in area.document.text
    assert "chair_1" in category.document.text and "chair_2" in category.document.text
    assert [item.ref for item in category.matches] == ["A0/chair_1", "A0/chair_2"]
    assert "chair_1" not in exact.document.text and "chair_2" in exact.document.text
    with pytest.raises(a11_status.StatusException):
        queries.find(engine.load_state("query-test"), kind="any", area="A0", node="sofa")


def test_current_area_takes_a_label(observed):
    revision = engine.load_state("query-test").revision
    lines = engine.note("query-test", {"A0": "sitting room"}, "chairs")

    assert lines == ['A0 "sitting room?"']
    assert engine.load_state("query-test").revision == revision
    assert engine.load_state("query-test").graph.area_names["raw"].alias == "sitting_room_1"
    assert engine.load_state("query-test").graph.steps == 0


def test_unentered_area_takes_a_label_and_bad_labels_are_skipped(observed):
    state, _, episodes = observed
    state.graph.location = "other"
    state.graph.visited_rooms = {"other"}
    state.graph.visit_order = ["raw", "other"]
    state.live.areas[0].append(models.LiveArea(id="other", core=[6], cells=[6]))
    episodes.write_state("query-test", state)
    logged = len(state.graph.log)

    lines = engine.note(
        "query-test", {"A0": "sitting room", "A5": "hall", "A1": "!!"}, "chairs",
    )

    assert lines == [
        'A0 "sitting room?"',
        "note skipped: 'A5' is not an observed area",
        "note skipped: '!!' needs letters or digits",
    ]
    current = engine.load_state("query-test")
    assert current.graph.area_names["raw"].alias == "sitting_room_1"
    assert len(current.graph.log) == logged and current.graph.steps == 0


def test_merge_names_and_one_label_replaces_them(observed):
    state, _, episodes = observed
    state.graph.area_names["raw"] = models.AreaName(
        alias="kitchen_1", name="kitchen", evidence=["A0/chair_1"],
        inherited=[models.AreaName(
            alias="living_room_1", name="living room", evidence=["A0/chair_2"],
        )],
    )
    state.graph.area_aliases = {"kitchen_1": "raw", "living_room_1": "raw"}
    episodes.write_state("query-test", state)

    claim = engine.load_state("query-test").graph.area_names["raw"]
    assert claim.display_alias == "kitchen_1 / living_room_1"
    engine.note("query-test", {"A0": "open plan room"}, "one purpose")

    current = engine.load_state("query-test")
    assert current.graph.area_names["raw"].display_name == "open plan room"
    assert current.graph.area_names["raw"].inherited == []
    assert nav.resolve_room_display_id(current, "kitchen_1") is None
    assert current.graph.area_names["raw"].display_alias == "open_plan_room_1"


async def test_exited_area_label_survives_relabel_recall_and_clear(observed):
    state, _, episodes = observed
    state.graph.location = "other"
    state.graph.visited_rooms.add("other")
    state.graph.visit_order.append("other")
    state.graph.traversed_edges.add(("raw", "other"))
    state.live.areas[0].append(models.LiveArea(id="other", core=[6], cells=[6]))
    episodes.write_state("query-test", state)
    session = EpisodeSession("query-test", model_views=True)

    engine.note("query-test", {"A0": "living room"}, "a chair")
    assert engine.load_state("query-test").graph.area_names["raw"].alias == "living_room_1"
    recalled = await session.call_ports("recall", request={"of": ["A0"], "reason": "review"})
    assert recalled["recall"].entries[0].lines[0].endswith(' "living room?"')
    report = queries.find(engine.load_state("query-test"), "any", area="A0").render()
    assert report.startswith("## A0: living room?")
    assert "name reason: a chair" in report
    assert "name evidence" not in report

    engine.note("query-test", {"A0": "sitting room"}, "revise")
    current = engine.load_state("query-test")
    assert current.graph.area_names["raw"].alias == "sitting_room_1"

    assert engine.note("query-test", {"A0": ""}, "clear") == [
        "cleared note for A0",
    ]
    assert "raw" not in engine.load_state("query-test").graph.area_names


def test_an_area_label_survives_a_json_round_trip(observed):
    steps = engine.load_state("query-test").graph.steps

    lines = engine.note("query-test", {"A0": "kitchen", "A9": "hall"}, "a stove")

    assert lines == ['A0 "kitchen?"', "note skipped: 'A9' is not an observed area"]
    saved = engine.load_state("query-test")
    restored = models.EpisodeState.from_json_text(saved.to_json_text())
    assert restored.graph.area_names["raw"].name == "kitchen"
    assert restored.graph.area_aliases["kitchen_1"] == "raw"
    assert restored.graph.steps == steps
    assert restored.to_json_text() == saved.to_json_text()

    assert engine.note("query-test", {"A0": ""}, "none") == ["cleared note for A0"]
    cleared = models.EpisodeState.from_json_text(engine.load_state("query-test").to_json_text())
    assert "raw" not in cleared.graph.area_names


def test_no_ask_requests_notes():
    assert text_map.MOVE == "finish or move"
    assert "note" not in play_episode._recover("move", "finish") and "note" not in play_episode._actions_left_none("finish")


def test_visible_area_edges_come_from_shared_surveyed_boundaries(observed):
    state, _, _ = observed
    state.graph.visit_order.append("next")
    state.live.areas[0] = [
        models.LiveArea(id="raw", core=[0], cells=[0, 1]),
        models.LiveArea(id="next", core=[2], cells=[2, 3]),
    ]
    state.live.instances["next-node"] = models.LiveInstance(
        node_id="next-node", category="lamp", room="next", pixels=1,
        position=[2.5, 0.0, 0.5],
    )
    state.live.revealed_ids["next"] = ["next-node"]

    assert nav.visible_area_edges(state) == {("next", "raw")}
    observed_edge = next(
        edge for edge in nav.project(state).edges
        if isinstance(edge, models.ObservedEdge)
    )
    assert (observed_edge.a, observed_edge.b) == ("A1", "A0")

    state.graph.traversed_edges.add(("next", "raw"))
    assert not any(
        isinstance(edge, models.ObservedEdge) for edge in nav.project(state).edges
    )
    assert any(
        isinstance(edge, models.TraversedEdge) for edge in nav.project(state).edges
    )


def test_navigation_view_omits_duplicate_live_frontier_ids(observed):
    state, _, _ = observed
    state.live.openings["raw"].append(state.live.openings["raw"][0].model_copy())

    way_outs = [
        edge for edge in nav.project(state).edges
        if isinstance(edge, models.OpenDoor)
    ]

    assert [(edge.room, edge.door) for edge in way_outs] == [("A0", 1)]
    assert way_outs[0].unseen_boundary
    view = nav.project(state)
    text = view.render()
    assert "A0:F1" in text










def test_unplaced_object_uses_nearest_area_as_unconfirmed_containment(observed):
    state, _, _ = observed
    state.live.instances["outside"] = models.LiveInstance(
        node_id="outside", category="lamp", pixels=12,
        evidence_cells={0: {3}}, position=[3.5, 0.0, 0.5],
    )
    state.live.revealed_ids[""] = ["outside"]

    assert nav.provisional_object_areas(state) == {"outside": "raw"}
    assert state.live.instances["outside"].room == ""

    view = nav.project(state)
    lamp = next(node for node in view.room("A0").nodes if node.label == "lamp")
    assert lamp.unconfirmed
    assert "lamp" not in view.unplaced
    assert "lamp" in nav.unplaced_objects(state)
    assert "    ~lamp at 117°, 2.2 m\n" in view.render()
    assert "    ~lamp at 117°, 2.2 m\n" in view.render(for_model=True)

    graph = wire.live_graph(state)
    provisional = next(node for node in graph.nodes if node.id == "unplaced/outside")
    assert provisional.room_id == "raw"
    assert [
        (edge.source, edge.target, edge.type, edge.tree)
        for edge in graph.edges
        if edge.target == provisional.id
    ] == [("raw", "unplaced/outside", "unconfirmed", True)]
    assert not any(node.id == "raw/lamp" for node in graph.nodes)


def test_dashboard_graph_links_nearby_objects_without_group_nodes(observed):
    state, _, _ = observed
    state.live.instances["b"].position = [5.5, 0.0, 1.5]
    graph = wire.live_graph(state)

    assert not any(node.type == "group" for node in graph.nodes)
    assert [
        (edge.source, edge.target) for edge in graph.edges if edge.type == "near"
    ] == [("raw/chair_1", "raw/chair_2")]


def test_live_dashboard_graph_omits_stale_registered_areas(observed):
    state, _, _ = observed
    state.graph.visit_order.append("stale")

    graph = wire.live_graph(state)

    assert {node.id for node in graph.nodes if node.type == "room"} == {"raw"}
    assert "stale" not in {edge.source for edge in graph.edges}
    assert "stale" not in {edge.target for edge in graph.edges}


def test_provisional_spawn_remains_queryable_beside_a_distant_area(monkeypatch):
    distant = models.LiveArea(id="distant", cells=[1], core=[1], floor_index=0)
    state = models.EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=models.GraphState(
            location="spawn", visited_rooms={"spawn"}, visit_order=["spawn", "distant"],
        ),
        live=models.LiveState(areas={0: [distant]}),
    )

    session._reconcile_area_refs(state, [], [distant])

    assert state.graph.visited_rooms == {"spawn"}
    assert [room.display_id for room in nav.project(state).rooms] == ["A0", "A1"]
    assert queries.find(state, "object", area="A0").matches == []


def test_live_dashboard_graph_omits_surfaces(observed, monkeypatch):
    state, _, _ = observed
    view = models.NavStateDoc(
        dataset=state.dataset,
        house=state.house,
        location="A0",
        rooms=[models.RoomView(
            display_id="A0",
            label="unknown area",
            nodes=[models.KnownNode(
                label="wall_0",
                depth=1,
                children=[models.KnownNode(label="picture_0", depth=2)],
            ), models.KnownNode(label="ceiling_wall_0", depth=1)],
        )],
    )
    monkeypatch.setattr(wire.nav, "project", lambda _state: view)
    monkeypatch.setattr(wire.nav, "rendered_rooms", lambda _state: ["raw"])
    monkeypatch.setattr(wire.nav, "display_ids", lambda *_: {})
    monkeypatch.setattr(wire.nav, "visible_area_edges", lambda _state: set())
    monkeypatch.setattr(wire.object_groups, "observed_ids", lambda *_: [])
    monkeypatch.setattr(wire.object_groups, "groups", lambda *_: [])

    graph = wire.live_graph(state)

    assert {node.id for node in graph.nodes} == {"raw", "raw/picture_0"}
    assert [(edge.source, edge.target) for edge in graph.edges] == [("raw", "raw/picture_0")]


def test_area_documents_render_the_nested_navigation_tree():
    view = models.NavStateDoc(
        dataset="example",
        house="house",
        location="A0",
        rooms=[models.RoomView(
            display_id="A0",
            label="unknown area",
            nodes=[models.KnownNode(
                label="couch",
                depth=1,
                children=[models.KnownNode(label="cushion", depth=2)],
            )],
        )],
    )

    [document] = queries.view_documents(view)

    assert document.render().startswith(
        "## A0\n    couch\n        cushion"
    )
    assert "cushion in couch" not in document.render()
    assert "room with" not in document.render()


def test_a_bare_category_names_the_object_nearest_the_body(observed):
    state, _, episodes = observed
    state.live.position = [4.5, 0, 1.5]
    episodes.write_state("query-test", state)
    state = engine.load_state("query-test")
    assert nav.resolve_object_handle(state, "chair") == "A0/chair_1"
    state.live.revealed_ids = {}
    assert queries.find(state).matches == []


def test_graph_references_have_typed_spatial_grounding(observed):
    state, _, _ = observed
    paths = queries.VisiblePaths(state)

    pose = paths.grounding("here")
    area = paths.grounding("A0")
    obj = paths.grounding("A0/chair_1")
    way_out = paths.grounding("A0:F1")
    paths.views["view_0_opening"] = paths.views["A0:F1"]
    rendered_frontier = paths.grounding(paths.resolve("A0:F1"))
    view = paths.grounding("view_0_opening")

    assert (pose.kind, area.kind, obj.kind, way_out.kind, view.kind) == (
        "pose", "area", "object", "frontier", "view",
    )
    assert all(
        grounding.revision == state.revision and grounding.floor_index == 0
        for grounding in (pose, area, obj, way_out, view)
    )
    assert pose.cells <= area.cells
    assert obj.cells
    assert rendered_frontier == way_out
    assert way_out.cells
    assert way_out.heading is not None
    assert (view.cells, view.heading) == (way_out.cells, way_out.heading)
    assert paths.route(way_out.reference).heading == way_out.heading

    assert nav.reference_token("A0/1:kitchen?") == "A0/1"
    assert nav.reference_token("A0:F1") == "A0:F1"
    assert nav.reference_token("A0:chair_1") == "A0/chair_1"
    assert paths.route("A0:chair_1").target == "A0/chair_1"
    assert paths.route("A0:F1").target == "A0:F1"

def test_a_contained_object_routes_beside_the_nearest_part_of_its_holder(observed):
    state, _, _ = observed
    sofa, pillow = state.live.instances["a"], state.live.instances["b"]
    sofa.category, sofa.label, sofa.position = "sofa", "sofa_1", [5.5, 0.0, 1.0]
    sofa.aabb_min, sofa.aabb_max = [4.0, 0.0, 0.0], [7.0, 0.8, 2.0]
    sofa.supporter = "floor"
    pillow.category, pillow.label = "pillow", "pillow_1"
    pillow.position = [6.5, 0.6, 0.5]
    pillow.aabb_min, pillow.aabb_max = [6.2, 0.5, 0.2], [6.8, 0.8, 0.8]
    pillow.supporter = "a"
    state.live.instances["floor"] = models.LiveInstance(
        node_id="floor", category="floor", room="raw", pixels=1, surface_kind="floor",
        position=[3.5, 0.0, 2.5],
    )
    state.live.revealed_ids["raw"].append("floor")
    state.live.evidence.floor_cells[0] -= {4, 5, 6, 11, 12, 13}
    paths = queries.VisiblePaths(state)

    assert nav.resting_root(state, "raw", "b") == "a"
    assert paths.paths.cell(paths.route("A0/sofa_1").points[-1]) == 19
    route = paths.route("A0/pillow_1")
    assert route.target == "A0/pillow_1"
    assert paths.paths.cell(route.points[-1]) == 20


def test_named_source_starts_at_the_approach_reached_from_here(observed):
    _state, _, _ = observed
    first = engine.path("query-test", "A0/chair_2")
    second = engine.path("query-test", "A0/chair_1", source="A0/chair_2")
    assert second.points[0] == first.points[-1]
    assert second.source == "A0/chair_2"
    assert engine.path("query-test", "A0/chair_2", source="A0/chair_2").distance_m == 0


def test_area_routes_use_the_nearest_cell_not_the_eroded_core(observed):
    state, _, episodes = observed
    state.live.areas[0][0].core = [0]
    episodes.write_state("query-test", state)

    route = engine.path("query-test", "A0")

    assert route.distance_m == 0
    assert route.points == [state.live.position]


def test_unknown_cells_connect_observed_objects(observed):
    state, _, episodes = observed
    state.live.evidence.floor_cells[0] -= {31}
    episodes.write_state("query-test", state)
    assert engine.path("query-test", "A0/chair_1").status == "reachable"
    assert engine.path(
        "query-test", "A0/chair_2", source="A0/chair_1",
    ).status == "reachable"


def test_object_without_surveyed_approach_uses_a_speculative_route(observed):
    state, _, _ = observed
    state.live.evidence.floor_cells[0].difference_update({4, 11, 12, 18})
    paths = queries.VisiblePaths(state)

    assert paths.grounding("A0/chair_1").cells == set()

    route = paths.route("A0/chair_1")

    assert route.status == "reachable"
    assert paths.paths.cell(route.points[-1]) not in paths.surveyed


def test_references_are_visible_unambiguous_and_episode_bound(observed):
    for ref in ("sofa", "A0/sofa", "A0/2", "A999"):
        with pytest.raises(a11_status.StatusException) as failure:
            engine.path("query-test", ref)
        assert failure.value.status.code == a11.StatusCode.INVALID_ARGUMENT
    with engine.pinned("different-episode"):
        with pytest.raises(a11_status.StatusException) as failure:
            engine.path("query-test", "A0/chair_1")
    assert failure.value.status.code == a11.StatusCode.PERMISSION_DENIED


def test_missing_pose_and_object_position_are_structural(observed):
    state, _, episodes = observed
    state.live.instances["a"].position = []
    episodes.write_state("query-test", state)
    assert engine.path("query-test", "A0/chair_1").status == "target_unplaced"
    state.live.position = None
    episodes.write_state("query-test", state)
    assert engine.path("query-test", "A0/chair_2").status == "source_unplaced"


def test_live_path_uses_the_physical_trail_when_raster_blocks_the_pose(observed):
    state, grid, episodes = observed
    grid["blocked"] = [[False] * 7 for _ in range(5)]
    grid["blocked"][1][1] = True
    state.live.evidence.nav_wall_cells[0] = {8}
    state.live.pose_history = [[0.95, 0.0, 1.5], [1.5, 0.0, 1.5]]
    episodes.write_state("query-test", state)

    route = engine.path("query-test", "A0/chair_2")

    assert route.status == "reachable"
    assert route.points[0] == state.live.position


def test_unknown_routing_uses_only_the_current_floor(observed):
    state, grid, episodes = observed
    state.live.evidence.floor_cells[0] = {8, 11}
    state.live.evidence.floor_cells[1] = set(range(35))
    grid["blocked"] = [[False] * 7 for _ in range(5)]
    episodes.write_state("query-test", state)
    with_other_floor = engine.path("query-test", "A0/chair_1")
    state.live.evidence.floor_cells[1] = set()
    episodes.write_state("query-test", state)
    assert engine.path("query-test", "A0/chair_1") == with_other_floor
    assert with_other_floor.status == "reachable"


def test_object_pathfinding_stops_near_the_target_position():
    grid = dict(gw=30, gh=1, min_x=0, min_z=0, voxel_m=0.04)
    paths = FloorPaths(grid, set(range(18)), [0.02, 0, 0.02])

    goals = paths.object_goals([0.82, 0, 0.02])

    assert goals == {17}
    assert paths.route(goals)[1][-1] == paths.point(17)


def test_known_walls_block_routes_and_object_approaches():
    grid = dict(gw=5, gh=1, min_x=0, min_z=0, voxel_m=0.2)
    paths = FloorPaths(grid, {0, 1, 3, 4}, [0.1, 0, 0.1])
    assert paths.approach([0.9, 0, 0.1], {2}) == {3, 4}
    assert paths.route(paths.approach([0.9, 0, 0.1], {2})) == (None, [])


async def test_query_actions_return_typed_answers_and_prose(observed):
    session = EpisodeSession("query-test", model_views=True)
    assert set(session.offered) == {
        "detect", "recall", "path", "move", "finish", "note",
    }
    outputs = await asyncio.wait_for(session.call_ports(
        "path", request={"to": ["chair", "A0", "F9"], "reason": "route to the observed chair"},
    ), 5)
    assert isinstance(outputs["result"], types.Routes)
    assert "hypotheses" not in outputs
    lines = outputs["report"].splitlines()
    assert lines[0].startswith("chair@") and " route=" in lines[0]
    assert lines[1].startswith("A0 route=")
    assert lines[2] == "F9 names no open frontier"
    assert "m" in lines[0].split("route=", 1)[1]
    assert session.registry.get_schema("path").output_to_json_field == {"report": "$"}
    logged = engine.load_state("query-test").graph.log[-1]
    assert logged.action == "path" and logged.steps == 0 and logged.value == outputs["result"]

    outputs = await asyncio.wait_for(session.call_ports(
        "recall", request={"of": ["A0"], "reason": "inspect the observed area graph"},
    ), 5)
    assert isinstance(outputs["recall"], types.Recall)
    assert outputs["report"] == outputs["recall"].render()
    assert "chair@" in outputs["report"]
    assert "frontiers F1@" in outputs["report"]
    assert session.registry.get_schema("recall").output_to_json_field == {"report": "$"}
    assert engine.load_state("query-test").graph.steps == 0


async def test_recall_takes_a_list_of_entries(observed):
    session = EpisodeSession("query-test", model_views=True)

    listed = await session.call_ports("recall", request={"of": ["A0", "chair", "sofa"]})
    assert [entry.kind for entry in listed["recall"].entries] == ["area", "category", "missing"]
    with pytest.raises(a11_status.StatusException):
        await session.call_ports("recall", request={"of": []})
    with pytest.raises(a11_status.StatusException):
        await session.call_ports("recall", request={"of": ["A0"] * 9})


async def test_recall_here_reads_as_the_body_point(observed):
    state = engine.load_state("query-test")
    where = episode_recall.Reading(state, 1.0).here()
    session = EpisodeSession("query-test", model_views=True)

    listed = await session.call_ports("recall", request={"of": ["here", where]})
    here, named = listed["recall"].entries
    assert here.entry == "here" and (here.kind, here.lines) == (named.kind, named.lines)
    assert here.kind == "point" and where.startswith("@")


def test_revision_change_ends_a_provider_round_without_a_new_capture():
    started = SimpleNamespace(
        revision=10, graph=SimpleNamespace(steps=4),
        finished=False, live=SimpleNamespace(captures=2, detected=[]),
    )
    latest = SimpleNamespace(
        revision=11, graph=SimpleNamespace(steps=4),
        finished=False, live=SimpleNamespace(captures=2, detected=[]),
    )

    assert play_episode._round_is_complete(started, latest)


def test_graph_planning_result_keeps_the_provider_call_open():
    state = SimpleNamespace(
        revision=10, graph=SimpleNamespace(steps=4),
        finished=False, live=SimpleNamespace(captures=2, detected=[]),
    )

    assert not play_episode._round_is_complete(state, state)


def test_reads_share_one_provider_round_however_many_there_are():
    state = SimpleNamespace(
        revision=10, graph=SimpleNamespace(steps=4),
        finished=False, live=SimpleNamespace(captures=2, detected=[]),
    )

    for _ in range(20):
        assert not play_episode._round_is_complete(state, state)


def test_new_capture_resets_failed_walk_recovery():
    walks = stalls.Stalls()
    walks.after(["move"], False, True)
    walks.after(["move"], False, False)
    assert walks.failed_walks == 1
    walks.after(["move"], False, True)
    assert walks.recovering
    walks.after(["move"], True, True)
    assert walks.failed_walks == 0


def test_observation_prompt_names_a_request_line_beside_the_next_move():
    prompt = play_episode.system_instructions(models.EpisodeState(
        dataset="HM3D-Live", house="h", seed=0, graph=models.GraphState(location=""),
    ))

    assert "A `request:` line asks for something other than the next move" in prompt
    assert "# Choose the next move" in prompt


def test_move_recovery_asks_to_turn_in_place():
    text = play_episode._recover("move", "finish")

    assert "Repeated moves produced no new observation" in text
    assert "Call `move` with face left or right" in text
    assert "`walk`" not in text and "`look`" not in text


def test_category_tree_merges_leaf_siblings_and_keeps_parents_apart():
    from agent.episode import render
    node = models.KnownNode
    nodes = [
        node(label="bed_0", depth=1, children=[
            node(label="pillow_0", depth=2), node(label="pillow_1", depth=2),
        ]),
        node(label="bed_1", depth=1, children=[
            node(label="pillow_2", depth=2), node(label="pillow_3", depth=2),
            node(label="pillow_4", depth=2),
        ]),
        node(label="wall", depth=1, children=[node(label="window", depth=2)]),
    ]
    assert models.category_tree(nodes) == [
        "bed_0", "    pillow x2", "bed_1", "    pillow x3", "wall", "    window",
    ]


def test_visible_paths_reuse_the_routing_field_until_evidence_changes(observed):
    state, _, _ = observed

    first = queries.VisiblePaths(state)
    again = queries.VisiblePaths(state)
    state.live.evidence.wall_cells[0] = set(state.live.evidence.wall_cells.get(0, set())) | {0}
    changed = queries.VisiblePaths(state)

    assert again.paths is first.paths
    assert changed.paths is not first.paths
    assert 0 in changed.walls


def test_an_object_approach_keeps_the_body_clear_of_obstacles_under_a_mounted_target():
    grid = dict(gw=1, gh=10, min_x=0, min_z=0, voxel_m=0.1)
    paths = FloorPaths(grid, range(10), [0.05, 0.0, 0.95])
    tv = models.LiveInstance(
        node_id="tv", pixels=1, category="tv", position=[0.05, 1.75, 0.1], aabb_min=[0.0, 1.5, 0.0],
        aabb_max=[0.1, 2.0, 0.2],
    )
    fireplace = models.LiveInstance(
        node_id="fireplace", pixels=1, category="fireplace", position=[0.05, 0.5, 0.15], aabb_min=[0.0, 0.0, 0.0],
        aabb_max=[0.1, 1.0, 0.3],
    )
    state = SimpleNamespace(
        live=SimpleNamespace(instances={"tv": tv, "fireplace": fireplace}), body="habitat",
    )
    obstacles = queries.body_obstacles(state, 0.0)
    assert obstacles == [fireplace]

    approach = queries.ObjectApproach(paths, set(), obstacles)
    goals = approach.object_cells(tv, paths.cells, 1.0)
    assert {round(paths.point(cell)[2], 2) for cell in goals} == {0.65}


def test_an_object_approach_stands_inside_its_holders_box_beyond_the_holders_footprint():
    grid = dict(gw=1, gh=10, min_x=0, min_z=0, voxel_m=0.1)
    paths = FloorPaths(grid, range(10), [0.05, 0.0, 0.95])
    candle = models.LiveInstance(
        node_id="candle", pixels=1, category="candle", position=[0.05, 0.55, 0.05],
        aabb_min=[0.0, 0.5, 0.0], aabb_max=[0.1, 0.6, 0.1],
    )
    surround = models.LiveInstance(
        node_id="surround", pixels=1, category="bathtub platform", position=[0.05, 0.25, 0.3],
        aabb_min=[0.0, 0.0, 0.0], aabb_max=[0.1, 0.5, 0.6], evidence_cells={0: [0, 1]},
    )

    approach = queries.ObjectApproach(paths, set(), [surround], 0)
    goals = approach.object_cells(candle, paths.cells, 1.0, holder=surround)
    assert {round(paths.point(cell)[2], 2) for cell in goals} == {0.55}


def test_an_object_approach_ends_in_the_patch_of_sight_its_route_reaches_first():
    # Row 0 holds the body at column 0 and the microwave at column 10, with a wall under it
    # at row 1; row 2 is the long way round to the far side.
    grid = dict(gw=20, gh=3, min_x=0, min_z=0, voxel_m=0.1)
    paths = FloorPaths(grid, set(range(60)) - {10, 30}, [0.05, 0.0, 0.05])
    microwave = models.LiveInstance(
        node_id="microwave", pixels=1, category="microwave", position=[1.05, 1.4, 0.05],
        aabb_min=[1.0, 1.2, 0.0], aabb_max=[1.1, 1.6, 0.1], evidence_cells={0: [10]},
        sight_cells={0: [1, 2, 14, 15, 16]},
    )

    goals = queries.ObjectApproach(paths, {10, 30}, [], 0).object_cells(
        microwave, paths.cells, 1.0,
    )
    _distance, points = paths.route(goals)

    assert goals == {2, 15}
    assert paths.cell(points[-1]) == 2


def test_an_object_approach_stops_square_to_the_middle_of_a_face():
    # A 1.2 m wide cabinet along x; the body can stand anywhere on an open 3 m square.
    grid = dict(gw=30, gh=30, min_x=0, min_z=0, voxel_m=0.1)
    paths = FloorPaths(grid, set(range(900)), [0.05, 0.0, 2.95])
    cabinet = models.LiveInstance(
        node_id="cabinet", pixels=1, category="cabinet", position=[1.5, 0.4, 0.5],
        aabb_min=[0.9, 0.0, 0.3], aabb_max=[2.1, 0.8, 0.7],
    )

    goals = queries.ObjectApproach(paths, set(), [], 0).object_cells(cabinet, paths.cells, 1.0)

    assert [round(value, 2) for value in paths.point(
        next(cell for cell in goals if paths.point(cell)[2] > 0.7)
    )[::2]] == [1.45, 1.15]
    assert all(
        0.9 <= point[0] <= 2.1 or 0.3 <= point[2] <= 0.7
        for point in map(paths.point, goals)
    )


def test_an_object_approach_drops_a_patch_that_sees_only_a_corner():
    # The cabinet is seen from a patch off its corner, nearer the body, and from a patch square
    # to its south face.
    grid = dict(gw=30, gh=30, min_x=0, min_z=0, voxel_m=0.1)
    paths = FloorPaths(grid, set(range(900)), [0.05, 0.0, 0.05])
    corner = [row * 30 + col for row in range(6, 9) for col in range(6, 9)]
    face = [row * 30 + col for row in range(22, 24) for col in range(12, 19)]
    cabinet = models.LiveInstance(
        node_id="cabinet", pixels=1, category="cabinet", position=[1.5, 0.4, 1.5],
        aabb_min=[1.2, 0.0, 1.2], aabb_max=[1.8, 0.8, 1.8], sight_cells={0: corner + face},
    )

    goals = queries.ObjectApproach(paths, set(), [], 0).object_cells(cabinet, paths.cells, 1.0)

    assert goals == {22 * 30 + 14}


def test_a_corner_only_approach_keeps_the_cells_nearest_a_face():
    grid = dict(gw=30, gh=30, min_x=0, min_z=0, voxel_m=0.1)
    paths = FloorPaths(grid, set(range(900)), [0.05, 0.0, 0.05])
    corner = [row * 30 + col for row in range(5, 12) for col in range(5, 12)
              if row < 11 or col < 11]
    cabinet = models.LiveInstance(
        node_id="cabinet", pixels=1, category="cabinet", position=[1.5, 0.4, 1.5],
        aabb_min=[1.2, 0.0, 1.2], aabb_max=[1.8, 0.8, 1.8], sight_cells={0: corner},
    )

    goals = queries.ObjectApproach(paths, set(), [], 0).object_cells(cabinet, paths.cells, 1.0)

    assert goals and all(
        min(1.25 - paths.point(cell)[0], 1.25 - paths.point(cell)[2]) <= 0.2 for cell in goals
    )


def test_body_on_a_blocked_cell_without_a_connector_escapes_to_clear_floor():
    grid = dict(gw=5, gh=1, min_x=0, min_z=0, voxel_m=0.1)

    cells = floor_paths.routing_cells(grid, set(range(5)), {1}, [0.15, 0.0, 0.05], 0.0)

    assert cells == {0, 1, 2, 3, 4}


def test_a_walk_to_an_area_of_furniture_footprint_stops_beside_it(observed):
    state, grid, episodes = observed
    grid["blocked"] = [[False] * 7 for _ in range(5)]
    grid["blocked"][1][5] = True
    state.live.evidence.nav_wall_cells[0] = {12}
    state.live.areas[0].append(models.LiveArea(id="seat", core=[12], cells=[12]))
    state.graph.visit_order.append("seat")
    episodes.write_state("query-test", state)

    paths = queries.VisiblePaths(state)
    target = nav.room_display_id(state, "seat")
    ground = paths.grounding(target).cells

    assert ground and 12 not in ground and ground <= paths.surveyed
    assert engine.path("query-test", target).status == "reachable"


def test_a_walk_to_a_surveyed_area_the_raster_blocks_stops_beside_it(observed):
    state, grid, episodes = observed
    grid["blocked"] = [[False] * 7 for _ in range(5)]
    grid["blocked"][1][5] = True
    world.live_map_grids.cache_clear()
    state.live.areas[0].append(models.LiveArea(id="seat", core=[12], cells=[12]))
    state.graph.visit_order.append("seat")
    episodes.write_state("query-test", state)

    paths = queries.VisiblePaths(state)
    target = nav.room_display_id(state, "seat")
    ground = paths.grounding(target).cells

    assert 12 in paths.surveyed and 12 not in paths.paths.cells
    assert ground and ground <= paths.paths.cells
    assert engine.path("query-test", target).status == "reachable"


def test_leaving_an_area_marks_only_the_frontier_the_body_crossed(observed):
    state, _grid, _episodes = observed
    world.live_map_grids.cache_clear()

    assert session.walked_frontier(state, "raw", [0.5, 0.0, 0.5], leads_to="next") is None
    assert not state.live.openings["raw"][0].walked
    assert session.walked_frontier(state, "raw", [6.2, 0.0, 4.2], leads_to="next") == "raw/1"
    assert state.live.openings["raw"][0].walked
    assert state.live.openings["raw"][0].leads_to == "next"


def test_a_frontier_records_the_walks_that_arrived_and_what_a_look_there_gained(observed):
    state, _grid, _episodes = observed
    world.live_map_grids.cache_clear()
    state.live.position = [6.5, 0.0, 3.5]
    state.graph.spend(
        "walk", "walked", pose=list(state.live.position),
        progress=models.NavigationProgress(
            action="walk", destination="A0:F1", status="arrived",
        ),
    )
    session.count_arrival(state)
    way_out = state.live.openings["raw"][0]
    assert way_out.arrived == 1 and way_out.gained_m2 is None

    session.record_gain(state, session.frontier_stop(state))
    assert way_out.gained_m2 == 0.0
    stop = session.frontier_stop(state)
    grid = world.live_map_grids(state.dataset, state.house, state.body)[0]
    beside = frontier.near_cells(grid, way_out.cells, 1) - stop[1]
    state.live.evidence.free_cells[0] = set(state.live.evidence.free_cells.get(0, set())) | beside
    session.record_gain(state, stop)
    voxel = float(grid["voxel_m"])
    assert way_out.gained_m2 == round(len(beside) * voxel * voxel, 1) > 0

    state.live.position = [5.5, 0.0, 3.5]
    assert session.frontier_stop(state) is None
    stored = models.Frontier.model_validate(way_out.model_dump())
    assert (stored.arrived, stored.gained_m2) == (1, way_out.gained_m2)
    assert nav.resolve_room_edge_ref(state, "A0:F1") == ("raw", "raw/1")
    assert queries.frontier_facts(state)["A0:F1"].arrived == 1


def test_ray_cells_mark_the_floor_track_from_the_camera_up_to_the_object():
    grid = dict(gw=10, gh=1, min_x=0, min_z=0, voxel_m=0.1)

    assert session.ray_cells(grid, [0.05, 0.88, 0.05], {5}) == {0, 1, 2, 3, 4}
    assert session.ray_cells(grid, [0.05, 0.88, 0.05], set()) == set()


def test_a_wall_mirror_is_approached_only_from_where_its_rays_came():
    # Cells 0-4 face the mirror; cell 5 is its wall; cells 6-9 lie behind the wall.
    grid = dict(gw=10, gh=1, min_x=0, min_z=0, voxel_m=0.1)
    paths = FloorPaths(grid, [*range(5), *range(6, 10)], [0.05, 0.0, 0.05])
    mirror = models.LiveInstance(
        node_id="mirror", pixels=1, category="mirror", position=[0.52, 1.5, 0.05],
        aabb_min=[0.5, 1.0, 0.0], aabb_max=[0.54, 2.0, 0.1], evidence_cells={0: [5]},
        sight_cells={0: [1, 2, 3, 4]},
    )
    approach = queries.ObjectApproach(paths, {5}, [], 0)

    goals = approach.object_cells(mirror, paths.cells, 1.0, reached_only=False)

    assert goals and all(paths.point(cell)[0] < 0.5 for cell in goals)
    assert not approach.sees(6, mirror)
    without_rays = mirror.model_copy(update={"sight_cells": {}})
    assert queries.ObjectApproach(paths, {5}, [], 0).sees(6, without_rays)


def test_a_route_to_the_closest_approach_says_so(observed, monkeypatch):
    state, _, _ = observed
    paths = queries.VisiblePaths(state)
    here = paths.paths.cell(state.live.position)
    reached = next(cell for cell in sorted(paths.surveyed) if cell != here and cell in paths.paths.distance)
    monkeypatch.setattr(
        queries.VisiblePaths, "object_cells",
        lambda self, _instance, _cells, radius=None, *_args, **_kwargs: set() if radius else {reached},
    )

    route = paths.route("A0/chair_1", closest=True)

    assert route.status == "reachable" and route.closest
    assert not paths.route("A0/chair_1").closest


def test_a_point_on_furniture_drawn_as_wall_stays_in_sight() -> None:
    """Wall cells within `POINT_REACH_M` of a point target block no line to it; a wall farther
    out does."""
    grid = {"gw": 20, "gh": 20, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.1}
    paths = queries.FloorPaths(grid, (), [1.05, 0.0, 0.25])
    furniture = {row * 20 + col for row in range(13, 16) for col in range(9, 12)}
    target, viewer = [1.05, 0.0, 1.55], paths.cell([1.05, 0.0, 0.25])

    assert queries.ObjectApproach(paths, furniture).sees_point(viewer, target)
    wall = {8 * 20 + col for col in range(20)}
    assert not queries.ObjectApproach(paths, furniture | wall).sees_point(viewer, target)

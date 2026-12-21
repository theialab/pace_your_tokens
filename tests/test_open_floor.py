"""Expose surveyed floor as model-chosen live walk targets."""

import math

import pytest
from a11 import status as a11_status

from agent import engine, types
from agent.mapping import nav
from agent.actions.skills import move
from agent.episode import points, queries
from agent.benchmarks import SUCCESS_RADIUS_M
from agent.mapping import open_floor, wire
from agent.state import (
    EpisodeState,
    GraphState,
    LiveArea,
    LiveInstance,
    Frontier,
    LiveState,
    SurveyEvidence,
)

WIDTH = 100
GRID = {
    "gw": WIDTH,
    "gh": 100,
    "min_x": 0.0,
    "min_z": 0.0,
    "voxel_m": 0.04,
    "floor_y": 0.0,
}


def _state() -> EpisodeState:
    cells = [row * WIDTH + col for row in range(20, 81) for col in range(20, 81)]
    return EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(
            location="area_5000",
            visited_rooms={"area_5000"},
            visit_order=["area_5000"],
        ),
        live=LiveState(
            evidence=SurveyEvidence(floor_cells={0: set(cells)}),
            floor_index=0,
            position=[2.0, 0.0, 2.0],
            rotation=[0.0, 0.0, 0.0, 1.0],
            look_poses=[[2.0, 0.0, 2.0]],
            areas={
                0: [
                    LiveArea(
                        id="area_5000",
                        cells=cells,
                        core=cells,
                        position=[2.0, 0.0, 2.0],
                        floor_index=0,
                    )
                ]
            },
        ),
    )






def test_stationary_targets_do_not_require_floor_evidence_under_body(monkeypatch) -> None:
    monkeypatch.setattr(open_floor.world, "live_map_grids", lambda *_: [GRID])
    state = _state()
    body_cell = open_floor.FloorPaths(
        GRID, (), state.live.position,
    ).cell(state.live.position)
    state.live.evidence.floor_cells[0].discard(body_cell)

    targets = open_floor.stationary_targets(state)

    assert [target.direction for target in targets] == [
        "left", "right", "down",
    ]
    assert [target.pitch_degrees for target in targets] == [
        0.0, 0.0, -open_floor.LOOK_PITCH_DEGREES,
    ]
    assert {target.cell for target in targets} == {body_cell}


def test_nav_state_omits_open_floor_targets(monkeypatch) -> None:
    monkeypatch.setattr(open_floor.world, "live_map_grids", lambda *_: [GRID])

    text = nav.project(_state()).render()

    assert "open floor" not in text


def test_live_graph_omits_open_floor_targets(monkeypatch) -> None:
    monkeypatch.setattr(open_floor.world, "live_map_grids", lambda *_: [GRID])
    state = _state()

    graph = wire.live_graph(state)

    assert not any(node.type == "open_floor" for node in graph.nodes)
    assert [(node.id, node.label) for node in graph.nodes if node.type == "room"] == [
        ("area_5000", "A0"),
    ]


@pytest.fixture
def visible_floor(monkeypatch):
    monkeypatch.setattr(open_floor.world, "live_map_grids", lambda *_: [GRID])
    return _state()


def test_observed_object_approach_falls_back_to_unsurveyed_floor(visible_floor):
    state = visible_floor
    observed = [3.1, 1.5, 2.0]
    state.live.instances["window_1"] = LiveInstance(
        node_id="window_1", category="window", room=state.graph.location,
        position=observed, pixels=100,
    )
    state.live.revealed_ids[state.graph.location] = ["window_1"]
    route = engine.visible_route(state, "window")
    assert route.status == "reachable"
    assert math.dist(route.points[-1][::2], observed[::2]) <= SUCCESS_RADIUS_M
    assert state.live.instances["window_1"].position == observed
    state.live.evidence.floor_cells[0] = {5050}
    speculative = engine.visible_route(state, "window")
    assert speculative.status == "reachable"
    assert speculative.points[-1] == route.points[-1]


def test_observed_object_walk_stops_at_the_approach_standoff(visible_floor):
    state = visible_floor
    state.live.instances["door_frame_1"] = LiveInstance(
        node_id="door_frame_1", category="door frame", room=state.graph.location,
        position=[3.1, 1.5, 2.0], pixels=100,
    )
    state.live.revealed_ids[state.graph.location] = ["door_frame_1"]

    route = engine.visible_route(state, "door_frame")

    assert route.status == "reachable"
    assert route.points[-1] == pytest.approx([2.9, 0.0, 2.0], abs=0.05)


def test_observed_object_approach_has_no_wall_towards_the_object(visible_floor):
    state = visible_floor
    wall = {row * WIDTH + 60 for row in range(0, 71)}
    state.live.evidence.wall_cells[0] = wall
    state.live.evidence.nav_wall_cells[0] = {
        row * WIDTH + col for row in range(20, 41) for col in range(61, 76)
    }
    state.live.instances["toilet_1"] = LiveInstance(
        node_id="toilet_1", category="toilet", room=state.graph.location,
        position=[2.6, 0.3, 1.2], aabb_min=[2.5, 0.0, 1.1], aabb_max=[2.7, 0.6, 1.3],
        pixels=100,
    )
    state.live.revealed_ids[state.graph.location] = ["toilet_1"]

    route = engine.visible_route(state, "toilet")

    assert route.status == "reachable"
    assert route.points[-1][0] > 2.44
    assert any(point[2] > 2.84 for point in route.points)


def test_a_wall_between_body_and_object_breaks_the_clear_line(visible_floor):
    state = visible_floor
    toilet = LiveInstance(
        node_id="toilet_1", category="toilet", room=state.graph.location,
        position=[2.6, 0.3, 2.0], aabb_min=[2.5, 0.0, 1.9], aabb_max=[2.7, 0.6, 2.1],
        pixels=100,
    )

    assert queries.in_sight(state, toilet) is True
    state.live.evidence.wall_cells[0] = {row * WIDTH + 60 for row in range(0, 100)}
    assert queries.in_sight(state, toilet) is False


def test_observed_object_approach_stands_in_its_segmented_area(visible_floor):
    state = visible_floor
    other_cells = {
        row * WIDTH + col for row in range(20, 81) for col in range(65, 81)
    }
    state.live.areas[0][0].cells = sorted(
        set(state.live.areas[0][0].cells) - other_cells
    )
    state.live.areas[0][0].core = state.live.areas[0][0].cells
    state.live.areas[0].append(LiveArea(
        id="other", cells=sorted(other_cells), core=sorted(other_cells),
        position=[3.0, 0.0, 2.0], floor_index=0,
    ))
    state.live.instances["window_1"] = LiveInstance(
        node_id="window_1", category="window", room="other",
        position=[3.1, 1.5, 2.0], pixels=100,
    )
    state.live.revealed_ids["other"] = ["window_1"]

    targets = open_floor.object_targets(state, "window_1")

    assert targets
    assert all(target.cell in other_cells for target in targets)


def test_glimpsed_area_route_may_cross_unknown_floor(visible_floor):
    state = visible_floor
    state.graph.visit_order.append("other")
    state.live.areas[0].append(
        LiveArea(id="other", position=[3.0, 0.0, 2.0], floor_index=0)
    )
    state.live.instances["tv"] = LiveInstance(
        node_id="tv", category="television", room="other",
        position=[3.0, 1.0, 2.0], pixels=100,
    )
    state.live.revealed_ids["other"] = ["tv"]
    assert "other" not in state.graph.visited_rooms
    assert engine.visible_route(state, "A1/television").status == "reachable"
    state.live.evidence.floor_cells[0] -= {r * WIDTH + 55 for r in range(100)}
    assert engine.visible_route(state, "A1/television").status == "reachable"


def test_area_route_crosses_an_unseen_hole_surveyed_floor_encloses(visible_floor):
    state = visible_floor
    floor = state.live.evidence.floor_cells[0]
    other = [row * WIDTH + col for row in range(20, 81) for col in range(84, 96)]
    hole = {row * WIDTH + col for row in range(45, 56) for col in range(81, 84)}
    floor.update(other)
    floor.update(row * WIDTH + col for row in range(20, 81) for col in range(81, 84))
    floor.difference_update(hole)
    state.graph.visit_order.append("other")
    state.live.areas[0].append(
        LiveArea(id="other", cells=other, core=other, position=[3.6, 0.0, 2.0], floor_index=0)
    )
    probe = open_floor.FloorPaths(GRID, (), state.live.position)

    route = engine.visible_route(state, "A1", closest=True)

    assert route.status == "reachable"
    assert probe.cell(route.points[-1]) in other
    assert any(probe.cell(point) in hole for point in route.points)
    assert route.unseen_m
    assert all(abs(point[2] - 2.0) < 0.2 for point in route.points)


def test_area_route_enters_where_the_area_is_nearest_not_at_its_centroid(visible_floor):
    state = visible_floor
    floor = state.live.evidence.floor_cells[0]
    other = [row * WIDTH + col for row in range(20, 81) for col in range(84, 96)]
    floor.update(other)
    floor.update(row * WIDTH + col for row in range(20, 81) for col in range(81, 84))
    state.graph.visit_order.append("other")
    state.live.areas[0].append(
        LiveArea(id="other", cells=other, core=other, position=[3.6, 0.0, 3.2], floor_index=0)
    )
    probe = open_floor.FloorPaths(GRID, (), state.live.position)

    route = engine.visible_route(state, "A1", closest=True)

    assert route.status == "reachable"
    assert probe.cell(route.points[-1]) in other
    assert route.distance_m == pytest.approx(1.36, abs=0.05)


def test_frontier_routes_end_on_the_observed_cluster(visible_floor):
    state = visible_floor
    state.live.openings[state.graph.location] = [
        Frontier(id=state.graph.location + "/1", cells=[5080, 5180], position=[3.22, 0, 2.02]),
    ]
    route = engine.visible_route(state, "A0:F1")
    assert route.status == "reachable"
    assert route.points[-1] == [3.22, 0.0, 2.02]
    assert route.heading == pytest.approx(math.pi / 2)

    state.graph.traversed_edges.add(("known", "crossing"))
    paths = open_floor.FloorPaths(
        GRID, state.live.evidence.floor_cells[0], state.live.position,
    )
    target = open_floor.frontier_target(
        state, state.live.openings[state.graph.location][0], paths,
    )
    assert target is not None and target.position == (3.22, 0.0, 2.02)

    state.live.openings[state.graph.location][0].walked = True
    target = open_floor.frontier_target(
        state, state.live.openings[state.graph.location][0], paths,
    )
    assert target is not None and target.position == (3.22, 0.0, 2.02)
    state.live.openings[state.graph.location][0].walked = False
    state.graph.traversed_edges.clear()

    state.live.look_poses.extend([
        [3.22, 0.0, 2.06, math.pi / 2],
        [3.22, 0.0, 2.02, math.pi / 2],
    ])
    assert engine.visible_route(state, "A0:F1").status == "reachable"


def test_frontier_route_omits_a_captured_stationary_pose(visible_floor):
    state = visible_floor
    state.live.position = [3.22, 0.0, 2.06]
    state.live.look_poses.append([3.22, 0.0, 2.06, math.pi / 2])
    state.live.openings[state.graph.location] = [
        Frontier(id=state.graph.location + "/1", cells=[5180], position=state.live.position),
    ]

    assert engine.visible_route(state, "A0:F1").status == "target_unplaced"


def test_frontier_behind_a_wall_has_no_known_path(visible_floor):
    state = visible_floor
    state.live.evidence.wall_cells[0] = {
        row * WIDTH + col for row in range(100) for col in range(82, 85)
    }
    state.live.openings[state.graph.location] = [
        Frontier(id=state.graph.location + "/1", cells=[50 * WIDTH + 95], position=[3.8, 0, 2.0]),
    ]

    assert engine.visible_route(state, "A0:F1").status == "no_known_path"


def test_here_names_the_stationary_pose(visible_floor):
    route = engine.visible_route(visible_floor, "here")
    assert route.status == "reachable"
    assert route.distance_m == 0
    assert route.points == [visible_floor.live.position]




def test_blocked_object_view_is_not_reissued(monkeypatch):
    monkeypatch.setattr(open_floor.world, "live_map_grids", lambda *_: [GRID])
    state = _state()
    state.live.instances["bed"] = LiveInstance(
        node_id="bed", category="bed", room=state.graph.location,
        position=[3.1, 0.5, 2.0], pixels=100,
    )
    target = open_floor.object_targets(state, "bed")[0]
    state.graph.spend("walk", "", progress={
        "action": "walk",
        "destination": f"view_20_{target.token.removeprefix('open_')}",
        "status": "blocked",
    })

    offered = {candidate.token for candidate in open_floor.object_targets(state, "bed")}

    assert target.token not in offered


def test_unissued_view_id_explains_revision_recovery(visible_floor):
    visible_floor.revision = 55

    with pytest.raises(a11_status.StatusException) as raised:
        engine.visible_route(visible_floor, "view_55_3de4ef2f")

    assert "was not returned by rank at revision 55" in raised.value.status.message
    assert "Never edit a view id" in raised.value.status.message


def test_markdown_progress_survives_projection_and_parsing(monkeypatch):
    monkeypatch.setattr(open_floor.world, "live_map_grids", lambda *_: [GRID])
    state = _state()
    state.graph.spend("walk", "", progress={
        "action": "walk", "destination": "A0",
        "status": "arrived",
        "remaining_metres": 0.0, "metres_since_look": 1.2,
        "new_surveyed_cells": 0, "observation_required": True,
    })
    state.graph.spend("guess", "")
    text = nav.project(EpisodeState.from_json_text(state.to_json_text())).render()
    assert "## progress\nlast action: walk" in text
    assert "walk status: arrived" in text
    assert "look required before moving: true" in text



def test_frontier_off_the_eroded_route_is_reached_through_the_nearest_routed_cell() -> None:
    state = _state()
    frontier = Frontier(id="area_5000/1", cells=[50 * WIDTH + 80], position=[3.22, 0, 2.02])
    routed = {cell for cell in state.live.evidence.floor_cells[0] if cell % WIDTH < 79}
    paths = open_floor.FloorPaths(GRID, routed, state.live.position)

    target = open_floor.frontier_target(state, frontier, paths)

    assert target is not None and target.cell in paths.distance
    assert math.dist(target.position[::2], paths.point(frontier.cells[0])[::2]) <= (
        open_floor.frontier_snap_m("habitat") + GRID["voxel_m"]
    )


def test_frontier_standoff_stands_on_surveyed_floor() -> None:
    state = _state()
    frontier = Frontier(id="area_5000/1", cells=[50 * WIDTH + 80], position=[3.22, 0, 2.02])
    paths = open_floor.FloorPaths(GRID, state.live.evidence.floor_cells[0], state.live.position)
    state.live.evidence.floor_cells[0] = {
        cell for cell in state.live.evidence.floor_cells[0] if not 50 <= cell % WIDTH <= 65
    }

    target = open_floor.frontier_target(state, frontier, paths)

    assert target is not None and target.cell in state.live.evidence.floor_cells[0]


def test_a_no_path_walk_refusal_lists_the_other_frontiers(visible_floor):
    state = visible_floor
    state.live.evidence.wall_cells[0] = {
        row * WIDTH + col for row in range(100) for col in range(82, 85)
    }
    state.live.openings[state.graph.location] = [
        Frontier(id=state.graph.location + "/1", cells=[50 * WIDTH + 95], position=[3.8, 0, 2.0]),
        Frontier(id=state.graph.location + "/2", cells=[50 * WIDTH + 10], position=[0.4, 0, 2.0]),
    ]

    route = engine.visible_route(state, "A0:F1")
    target = points.resolve(state, "F1")
    message = move._refusal(state, route, target).splitlines()

    assert message == ["F1 route=none", "other frontiers F2"]


def test_a_refused_walk_to_an_object_lists_the_other_destinations(visible_floor):
    state = visible_floor
    state.live.instances["window_1"] = LiveInstance(
        node_id="window_1", category="window", room=state.graph.location,
        position=[3.1, 1.5, 2.0], pixels=100,
    )
    state.live.revealed_ids[state.graph.location] = ["window_1"]
    route = engine.visible_route(state, "window").model_copy(update={"status": "target_unplaced"})
    target = types.Target(kind="object", ref="window@(0.0,0.0)", node_id="window_1")

    message = move._refusal(state, route, target).splitlines()

    assert message[0] == "window@(0.0,0.0) route=none"
    assert message[-1].startswith("other frontiers ")
    assert move._refusal(state, route, None).splitlines() == ["A0/window route=none"]


def test_a_refused_walk_names_links_only_to_a_player_sending_them(visible_floor):
    state = visible_floor
    route = types.FloorRoute(
        revision=0, source="A0", target="A0:F1", floor_index=0, status="reachable",
        distance_m=3.0, through=["A0", "A1", "A0"],
    )
    target = types.Target(kind="frontier", ref="F1", opening=state.graph.location + "/1")

    assert move._refusal(state, route, target) == "F1 route=3.0m links=A0:A1,A1:A0"
    state.settings = types.AgentSettings(targets=["point", "object", "frontier"])
    assert move._refusal(state, route, target) == "F1 route=3.0m"

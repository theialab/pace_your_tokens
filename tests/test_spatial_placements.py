"""Stable live labels and the bearings and distances the agent-visible graph carries."""

import math

import pytest

from agent import engine, sim
from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent import state as models
from agent.episode import outcomes, queries, render, verbs
from agent.records.repository import EpisodeRepository


@pytest.fixture
def placed(monkeypatch, tmp_path):
    """A body at (1.5, 1.5) facing -Z, two chairs 3 m away, a wall, and one frontier."""
    grid = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)
    cells = set(range(35)) - {3, 10, 17, 24, 33}
    state = models.EpisodeState(
        dataset="HM3D-Live", house="placement-test", seed=1,
        graph=models.GraphState(location="raw", visited_rooms={"raw"}, visit_order=["raw"]),
        live=models.LiveState(
            floor_index=0, position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=models.SurveyEvidence(floor_cells={0: cells}),
            instances={
                "a": models.LiveInstance(node_id="a", category="chair", room="raw", pixels=1,
                                         position=[4.5, 0.0, 1.5]),
                "b": models.LiveInstance(node_id="b", category="chair", room="raw", pixels=1,
                                         position=[1.5, 0.0, 4.5]),
                "w": models.LiveInstance(node_id="w", category="wall", room="raw", pixels=1,
                                         surface_kind="wall", position=[2.5, 0.0, 1.5]),
            },
            revealed_ids={"raw": ["a", "b", "w"]},
            areas={0: [models.LiveArea(
                id="raw", core=[8], cells=sorted(cells), position=[3.5, 0.0, 2.5],
            )]},
            openings={"raw": [models.Frontier(id="raw/1", cells=[34], position=[6.5, 0, 4.5])]},
        ),
    )
    monkeypatch.setattr(world, "house_index", lambda *_: {
        "live": True, "rooms": {}, "nodes": {}, "edges": [], "live_map_grids": [grid],
    })
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create("placement-test", state)
    return state


def test_instances_are_labelled_per_category_from_one_in_discovery_order() -> None:
    live = models.LiveState.model_validate({"instances": {
        "x": {"node_id": "x", "category": "chair", "pixels": 1},
        "y": {"node_id": "y", "category": "led tv", "pixels": 1},
        "z": {"node_id": "z", "category": "chair", "pixels": 1},
    }})

    assert [i.label for i in live.instances.values()] == ["chair_1", "led_tv_1", "chair_2"]
    assert models.instance_label(live.instances, "chair") == "chair_3"
    assert models.LiveState.model_validate(live.model_dump()).instances == live.instances


def test_a_label_survives_a_later_instance_of_its_category() -> None:
    live = models.LiveState(instances={
        "x": models.LiveInstance(node_id="x", category="door", label="door_1", pixels=1),
    })
    live.instances["y"] = models.LiveInstance(
        node_id="y", category="door", label=models.instance_label(live.instances, "door"),
        pixels=1,
    )

    assert {i.node_id: i.label for i in live.instances.values()} == {"x": "door_1", "y": "door_2"}


@pytest.mark.parametrize(("target", "bearing"), [
    ([0.0, 0.0, 1.0], 0), ([1.0, 0.0, 0.0], 90), ([0.0, 0.0, -1.0], 180),
    ([-1.0, 0.0, 0.0], -90),
])
def test_a_placement_bearing_shares_the_facing_frame(target, bearing) -> None:
    place = nav.placement_between([0.0, 0.0, 0.0], target)
    facing = math.degrees(sim.heading_of(sim.coeffs_of(math.radians(bearing))))

    assert place == models.Placement(bearing_deg=bearing, distance_m=1.0)
    assert round(facing) % 360 == bearing % 360


def test_the_projected_view_places_nodes_areas_and_frontiers(placed) -> None:
    view = nav.project(placed)
    text = view.render()

    assert "## A0 at 63°, 2.2 m, 30 m²\n" in text
    assert "    chair_1 at 90°, 3.0 m\n" in text
    assert "    chair_2 at 0°, 3.0 m\n" in text
    assert "    wall_1 at 90°, 1.0 m\n" in text
    assert "A0:F1 at 59°, 5.8 m, 1.0 m wide\n" in text
    assert view.rooms[0].nodes[0].place == models.Placement(bearing_deg=90, distance_m=3.0)


def test_a_wall_stands_at_its_nearest_cell_and_an_object_at_its_centroid(placed) -> None:
    for node_id in ("w", "a"):
        placed.live.instances[node_id].evidence_cells = {0: [1, 5, 15]}
    grid = nav.floor_grid(placed)

    assert nav.instance_placement(placed, "w", grid) == models.Placement(
        bearing_deg=180, distance_m=1.0,
    )
    assert nav.instance_placement(placed, "a", grid) == models.Placement(
        bearing_deg=104, distance_m=1.4,
    )


def test_path_gives_the_straight_line_between_two_references(placed) -> None:
    route = engine.path("placement-test", "A0/chair_2", source="A0/chair_1")

    assert route.straight == models.Placement(bearing_deg=-45, distance_m=4.2)
    assert "; straight at -45°, 4.2 m" in route.render()


def test_a_route_names_the_areas_and_unseen_floor_it_crosses(placed) -> None:
    paths = queries.VisiblePaths(placed)
    row = 1.5

    crossing = paths.through([[x, 0.0, row] for x in (1.5, 2.5, 3.5, 4.5, 5.5)])
    clipped = paths.through([[x, 0.0, row] for x in (2.6, 2.9, 3.2, 4.0, 4.5)])

    assert crossing == ["A0", "unseen floor", "A0"]
    assert clipped == ["A0"]


def test_a_look_result_names_objects_as_the_model_reads_them(placed) -> None:
    named = verbs._named(placed, ["a", "b"], nav.floor_grid(placed))
    look = outcomes.LookOutcome(room=nav.room_display_id(placed, "raw"), revealed=named)

    assert render.look(look) == "noticed 2 new things in A0: chair@90/3.0, chair@0/3.0."


def test_a_sweep_names_each_node_as_its_latest_capture_does() -> None:
    parts = [
        outcomes.LookOutcome(room="A0", revealed=[outcomes.RevealedNode(id="a", label=label)])
        for label in ("chair@90/3.0", "chair@90/3.1")
    ]

    merged = engine._sweep_outcome(parts, captured=True)

    assert [node.label for node in merged.revealed] == ["chair@90/3.1"]

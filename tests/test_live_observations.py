"""Verify live observation memory, novelty, and movement preconditions."""

from contextlib import nullcontext
import json
import math
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import importlib

import pytest
from a11 import StatusCode
from a11 import status as a11_status

from agent import benchmarks, engine, sim as sim_package, types
from agent.mapping import nav
from agent import state as state_models
from agent.episode import queries, verbs
from agent.mapping import visual_memory, frontier, projection
from agent.sim import session, sim
from agent.state import (
    EpisodeState, GraphState, LiveArea, LiveInstance, Frontier, LiveState,
    BenchmarkEpisode, NavigationProgress,
)


@pytest.fixture
def observing(monkeypatch, tmp_path):
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="old", visited_rooms={"old"}, visit_order=["old"]),
        live=LiveState(
            floor_index=0, position=[1.0, 0.0, 1.0], rotation=[0.0, 0.0, 0.0, 1.0],
            revealed_ids={"old": ["chair"]},
            look_poses=[[0.0, 0.0, 0.0, 0.0]],
            observation_required=True, metres_since_look=2.0,
        ),
    )
    capture = projection.Capture(
        position=state.live.position, heading=0.0, floor_index=0,
        instances=[
            projection.InstanceSeen(node_id="chair", category="chair", pixels=100),
            projection.InstanceSeen(node_id="lamp", category="lamp", pixels=100),
        ],
    )

    def absorb(_episode, current, _capture, _grid, **_kwargs):
        current.live.captures += 1
        current.live.revealed_ids = {"new": ["chair"]}
        current.live.instances = {
            item.node_id: LiveInstance(node_id=item.node_id, category=item.category, room="new", pixels=100)
            for item in capture.instances
        }
        current.graph.location = "new"
        current.graph.visited_rooms = {"new"}
        current.graph.visit_order = ["new"]
        current.live.evidence.floor_cells = {0: {1, 2}}

    monkeypatch.setattr(nav, "display_ids", lambda *_: {"chair": "chair", "lamp": "lamp"})
    monkeypatch.setattr(session, "scene_for", lambda *_: SimpleNamespace(capture=lambda *_a, **_k: (capture, {})))
    monkeypatch.setattr(session, "absorb", absorb)
    monkeypatch.setattr(session, "affine_of", lambda *_: {})
    monkeypatch.setattr(session, "remember_capture", lambda *_: None)
    monkeypatch.setattr(session, "area_at", lambda *_: "new")
    monkeypatch.setattr(session, "nodes_for", lambda *_: [])
    monkeypatch.setattr(visual_memory, "keep", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(verbs.world, "live_map_grids", lambda *_: [{"floor_y": 0.0}])
    monkeypatch.setattr(sim, "floor_for", lambda *_: 0)
    monkeypatch.setattr(state_models, "episode_dir", lambda *_: tmp_path)

    return state


def test_walk_capture_can_defer_topology_rebuild(monkeypatch):
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area"), live=LiveState(),
    )
    capture = projection.Capture(
        position=[0.0, 0.0, 0.0], heading=0.0, floor_index=0, floor_cells=[0],
        instances=[
            projection.InstanceSeen(node_id="chair", category="chair", pixels=100),
        ],
    )
    monkeypatch.setattr(
        session, "resegment",
        lambda *_args: pytest.fail("intermediate walk capture rebuilt topology"),
    )
    grid = {"gw": 1, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    session.absorb("episode", state, capture, grid, rebuild_topology=False)

    assert state.live.captures == 1
    assert state.live.evidence.floor_cells == {0: {0}}
    assert state.live.instances["chair"].category == "chair"


def test_a_capture_stamps_its_floor_with_the_words_it_searched_for() -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area"), live=LiveState(perception="detector"),
    )
    grid = {"gw": 3, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}
    capture = projection.Capture(
        position=[0.5, 0.0, 0.5], heading=0.0, floor_index=0, floor_cells=[0, 1],
    )

    session.absorb("episode", state, capture, grid, rebuild_topology=False)
    assert state.live.evidence.vocabulary_cells == {}

    state.live.vocabulary = ["kettle", "toy car"]
    later = projection.Capture(
        position=[1.5, 0.0, 0.5], heading=0.0, floor_index=0, floor_cells=[1],
        nav_wall_cells=[2],
    )
    session.absorb("episode", state, later, grid, rebuild_topology=False)

    assert state.live.evidence.vocabulary_cells == {0: {1: 2, 2: 2}}
    restored = EpisodeState.model_validate_json(state.model_dump_json())
    assert restored.live.evidence.vocabulary_cells == {0: {1: 2, 2: 2}}


def test_capture_assigns_instance_evidence_to_completed_floor() -> None:
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="area"),
        live=LiveState(
            areas={0: [state_models.LiveArea(id="area", cells=[0, 1], core=[0])]},
            revealed_ids={"": ["chair"]},
        ),
    )
    capture = projection.Capture(
        position=[0.5, 0.0, 0.5],
        heading=0.0,
        floor_index=0,
        floor_cells=[0],
        nav_wall_cells=[1],
        votes=[
            projection.VoxelVote(
                x=1.5, z=0.5, klass=1, pixels=30, node_id="chair",
            ),
        ],
        instances=[
            projection.InstanceSeen(
                node_id="chair", category="chair", position=[9.0, 0.0, 9.0], pixels=30,
            ),
        ],
    )
    grid = {"gw": 2, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    session.absorb("episode", state, capture, grid, rebuild_topology=False)

    assert state.live.evidence.floor_cells == {0: {0, 1}}
    assert state.live.instances["chair"].evidence_cells == {0: [1]}
    json.dumps(state.live.instances["chair"].model_dump())
    assert state.live.instances["chair"].room == "area"
    assert state.live.revealed_ids == {"area": ["chair"]}


def test_semantic_floor_and_object_form_the_same_area() -> None:
    grid = {
        "gw": 10, "gh": 10, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
    }
    floor_votes = [
        projection.VoxelVote(
            x=col + 0.5, z=row + 0.5, klass=1, pixels=30, node_id="floor",
        )
        for row in range(10)
        for col in range(10)
    ]
    capture = projection.Capture(
        position=[5.5, 0.0, 5.5], heading=0.0, floor_index=0,
        votes=[
            *floor_votes,
            projection.VoxelVote(
                x=5.5, z=5.5, klass=2, pixels=30, node_id="doormat",
            ),
        ],
        instances=[
            projection.InstanceSeen(
                node_id="floor", category="floor", pixels=3000,
                aabb_min=[0.0, 0.0, 0.0], aabb_max=[10.0, 0.05, 10.0],
            ),
            projection.InstanceSeen(
                node_id="doormat", category="doormat", pixels=30,
                aabb_min=[5.0, 0.05, 5.0], aabb_max=[6.0, 0.1, 6.0],
            ),
        ],
    )
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location=""), live=LiveState(),
    )

    session.absorb("semantic-floor-area", state, capture, grid)
    session.release_votes("semantic-floor-area")

    assert state.live.instances["floor"].room
    assert state.live.instances["doormat"].room == state.live.instances["floor"].room


def test_instance_placement_rehomes_but_does_not_unplace_known_containment() -> None:
    instance = LiveInstance(
        node_id="toilet",
        category="toilet",
        room="left",
        evidence_cells={0: [10, 11]},
        position=[0.5, 0.0, 0.5],
        pixels=100,
    )
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="left"),
        live=LiveState(
            areas={0: [
                state_models.LiveArea(id="left", cells=[0, 1], core=[0]),
                state_models.LiveArea(id="right", cells=[10, 11], core=[11]),
            ]},
            instances={"toilet": instance},
        ),
    )
    grid = {"gw": 12, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    session._place_instances(
        state, grid, {0: "left", 1: "left", 10: "right", 11: "right"}
    )

    assert instance.room == "right"

    session._place_instances(state, grid, {0: "left", 1: "left"})

    assert instance.room == "right"


def test_instance_placement_floods_area_ownership_to_observed_walls() -> None:
    painting = LiveInstance(
        node_id="painting", category="painting", room="",
        evidence_cells={0: [3]}, pixels=100,
    )
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area"),
        live=LiveState(
            areas={0: [state_models.LiveArea(id="area", cells=[0], core=[0])]},
            evidence=state_models.SurveyEvidence(wall_cells={0: [1, 2, 3]}),
            instances={"painting": painting},
        ),
    )
    grid = {"gw": 5, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    session._place_instances(state, grid, {0: "area"})

    assert painting.room == "area"


def test_instance_placement_includes_floor_touching_at_a_corner() -> None:
    doormat = LiveInstance(
        node_id="doormat", category="doormat", evidence_cells={0: [3]}, pixels=100,
    )
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area"),
        live=LiveState(
            areas={0: [state_models.LiveArea(id="area", cells=[0], core=[0])]},
            instances={"doormat": doormat},
        ),
    )
    grid = {"gw": 2, "gh": 2, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    session._place_instances(state, grid, {0: "area"})

    assert doormat.room == "area"


def test_instance_placement_inherits_observed_floor_plane_area() -> None:
    floor = LiveInstance(
        node_id="floor", category="floor", position=[0.5, 0.0, 0.5],
        evidence_cells={0: [8]}, aabb_min=[0.0, 0.0, 0.0],
        aabb_max=[0.25, 0.05, 0.25], pixels=100,
    )
    doormat = LiveInstance(
        node_id="doormat", category="doormat", evidence_cells={0: [8]},
        aabb_min=[0.5, 0.05, 0.5], aabb_max=[1.5, 0.1, 1.5], pixels=100,
    )
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area"),
        live=LiveState(instances={"floor": floor, "doormat": doormat}),
    )
    grid = {"gw": 3, "gh": 3, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    session._place_instances(state, grid, {0: "area"})

    assert floor.room == "area"
    assert floor.surface_kind == "floor"
    assert doormat.room == "area"


def test_unplaced_revealed_instance_does_not_return_to_its_old_area(
    monkeypatch,
) -> None:
    instance = LiveInstance(
        node_id="toilet", category="toilet", room="",
        evidence_cells={0: [10]}, pixels=100,
    )
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visit_order=["area"]),
        live=LiveState(
            areas={0: [state_models.LiveArea(id="area", cells=[0], core=[0])]},
            instances={"toilet": instance}, revealed_ids={"area": ["toilet"]},
        ),
    )
    grid = {"gw": 12, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    session._place_instances(state, grid, {0: "area"})
    session._rehome_revealed(state)

    assert instance.room == ""
    assert state.live.revealed_ids == {"": ["toilet"]}
    assert session.nodes_for(state, {"toilet"}) == ["unplaced/toilet"]


def test_live_projection_uses_instance_room_before_bucket_rewrite(monkeypatch) -> None:
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area"),
        live=LiveState(
            instances={
                "doormat": LiveInstance(
                    node_id="doormat", category="doormat", room="area", pixels=100,
                ),
            },
            revealed_ids={"": ["doormat"]},
        ),
    )

    assert nav.known_ids(state, "") == frozenset()
    assert nav.discovery_order(state, "area") == ["doormat"]


def test_instance_is_visible_after_its_first_capture(monkeypatch):
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="area"),
        live=LiveState(),
    )
    monkeypatch.setattr(session, "resegment", lambda *_: [])
    monkeypatch.setattr(session, "_register_areas", lambda *_: None)
    monkeypatch.setattr(session, "_place_instances", lambda *_: None)
    monkeypatch.setattr(session, "_rehome_revealed", lambda *_: None)
    monkeypatch.setattr(session, "_refresh_frontiers", lambda *_args, **_kwargs: None)
    grid = {"gw": 1, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}

    first = projection.Capture(
        position=[0.0, 0.0, 0.0],
        heading=0.0,
        floor_index=0,
        instances=[
            projection.InstanceSeen(node_id="chair", category="chair", pixels=100)
        ],
    )
    session.absorb("episode", state, first, grid)

    assert session.visible_instance_ids(state, first) == ["chair"]


def test_current_view_keeps_a_revealed_room_after_resegmentation(monkeypatch):
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area"),
        live=LiveState(
            instances={
                "painting": LiveInstance(
                    node_id="painting", category="painting", pixels=100,
                ),
            },
            revealed_ids={"area": ["painting"]},
        ),
    )
    monkeypatch.setattr(nav, "display_ids", lambda *_: {"painting": "painting_0"})

    assert session.nodes_for(state, {"painting"}) == ["area", "area/painting_0"]


def test_live_look_counts_discoveries_across_area_reassignment(observing):
    updated, result = verbs.look(observing, "episode", direction="left")

    assert [node.label for node in result.revealed] == ["lamp"]
    assert [node.label for node in result.visible] == ["chair", "lamp"]
    assert result.new_instances == 1
    assert result.new_surveyed_cells == 2
    assert updated.graph.log[-1].progress.new_instances == 1
    assert updated.graph.log[-1].progress.destination == "left"
    assert not updated.live.observation_required
    assert updated.live.metres_since_look == 0
    assert len(updated.live.look_poses) == 2


def test_captured_sensor_pitches_are_distinct_views() -> None:
    level = [1.0, 0.0, 1.0, 0.5]
    up = [1.0, 0.0, 1.0, 0.5, sim_package.LOOK_PITCH_DEGREES]
    down = [1.0, 0.0, 1.0, 0.5, -sim_package.LOOK_PITCH_DEGREES]

    assert not verbs._same_pose(level, up)
    assert not verbs._same_pose(up, down)
    assert verbs._same_pose(up, list(up))


def test_returning_to_a_captured_pose_does_not_recapture(observing):
    observing.live.look_poses[0][3] = verbs.facing(observing)
    updated, _ = verbs.look(observing, "episode")
    updated.live.position = [0.0, 0.0, 0.0]
    _, result = verbs.look(updated, "episode")

    assert result.pose_repeated
    assert updated.live.captures == 1


def test_observation_gate_survives_storage(observing):
    saved = EpisodeState.from_json_text(observing.to_json_text())
    with pytest.raises(a11_status.StatusException) as error:
        engine.check_live_walk(saved, "area_0")
    assert error.value.status.code == StatusCode.FAILED_PRECONDITION
    assert error.value.status.message == (
        "Call move with face left, right, up or down before walking again."
    )
    assert saved.live.position == observing.live.position
    assert saved.live.metres_since_look == 2.0


def test_blocked_retry_requires_new_capture_or_another_approach(observing):
    observing.live.observation_required = False
    for _ in range(2):
        observing.graph.spend(
            "walk", "", pose=observing.live.position, capture=observing.live.captures,
            progress=NavigationProgress(action="walk", destination="area_0/door", status="blocked"),
        )
    observing.graph.spend("guess", "")
    saved = EpisodeState.from_json_text(observing.to_json_text())
    for _ in range(2):
        with pytest.raises(a11_status.StatusException, match=r"door@\(1\.0,2\.0\) was blocked twice"):
            engine.check_live_walk(saved, "area_0/door", "door@(1.0,2.0)")
        saved.graph.refuse("walk", "blocked twice")
    engine.check_live_walk(saved, "area_1")
    saved.live.position = [2.0, 0.0, 1.0]
    engine.check_live_walk(saved, "area_0/door")
    saved.live.position = observing.live.position
    saved.live.captures += 1
    saved.graph.spend(
        "look", "", capture=saved.live.captures,
        progress=NavigationProgress(action="look", new_instances=1),
    )
    engine.check_live_walk(saved, "area_0/door")


@pytest.mark.parametrize(
    "destination, status, surveyed, crossed, captures",
    [
        ("area_0", "segment_limit", True, ["old"], 1),
        ("area_0", "segment_limit", False, [], 1),
        ("area_0", "segment_limit", True, ["new"], 1),
        ("area_0", "survey_boundary", True, ["old"], 1),
    ],
)
async def test_known_transit_requires_no_intermediate_look(
    observing, monkeypatch, destination, status, surveyed, crossed, captures
):
    """`Walk` itself keeps the survey current as it moves
    (`test_walker.test_routed_walk_captures_at_least_every_survey_gap`), so `_walk_live` sets
    no `observation_required` after it: unsurveyed ground or an area outside what was looked at
    before leaves it exactly as the walk found it, whatever `Walk` did."""
    walk_action = importlib.import_module("agent.actions.skills.move")
    observing.live.observation_required = False
    observing.live.evidence.floor_cells = {0: {1} if surveyed else set()}
    observing.graph.spend("look", "", capture=1)
    walk = SimpleNamespace(
        done=True, crossings=crossed, distance_m=1.0, stopped_by=status,
        pose={"remaining_m": 0.0 if status == "arrived" else 1.0}, en_route_ids=[],
    )
    monkeypatch.setattr(engine, "read_live", lambda *_: observing)
    monkeypatch.setattr(walk_action.repository.episodes, "mutating", lambda *_: nullcontext())
    monkeypatch.setattr(walk_action.repository.episodes, "publish_state", lambda *_a, **_k: None)
    monkeypatch.setattr(engine, "display_id", lambda _episode, room: room)
    monkeypatch.setattr(engine, "view", lambda *_: None)
    monkeypatch.setattr(sim, "require", lambda: None)
    monkeypatch.setattr(engine, "visible_route", lambda *_, **__: types.FloorRoute(
        revision=0, source="here", target=destination, floor_index=0,
        status="reachable", distance_m=1, points=[[1, 0, 1], [2, 0, 1]],
    ))
    monkeypatch.setattr(walk_action.walker, "Walk", lambda *_a, **_k: walk)
    monkeypatch.setattr(walk_action.control, "Control", lambda *_: AsyncMock())

    result, *_ = await walk_action._walk_live(
        SimpleNamespace(get_header=lambda *_a, **_k: ""), "episode", destination,
        "Return through surveyed ground.",
    )

    assert result.observation_required is False
    assert observing.graph.log[-1].progress.observation_required is False
    assert observing.live.metres_since_look == 0.0
    assert result.observation is not None
    engine.check_live_walk(observing, destination)

    assert observing.live.captures == captures


async def test_walk_to_view_passes_its_heading_to_the_continuous_route(
    observing, monkeypatch,
):
    walk_action = importlib.import_module("agent.actions.skills.move")
    observing.live.observation_required = False
    observing.live.evidence.floor_cells = {0: {1}}
    observing.graph.spend("look", "", capture=1)
    walk = SimpleNamespace(
        done=True, crossings=[], distance_m=0.0, stopped_by="arrived",
        pose={"remaining_m": 0.0}, en_route_ids=[],
    )
    scene = SimpleNamespace(
        capture=lambda *_a, **_k: (
            projection.Capture(
                position=observing.live.position, heading=0.0, floor_index=0,
            ),
            {},
        ),
    )
    monkeypatch.setattr(engine, "read_live", lambda *_: observing)
    monkeypatch.setattr(walk_action.repository.episodes, "mutating", lambda *_: nullcontext())
    monkeypatch.setattr(walk_action.repository.episodes, "publish_state", lambda *_a, **_k: None)
    monkeypatch.setattr(engine, "display_id", lambda _episode, room: room)
    monkeypatch.setattr(engine, "view", lambda *_: None)
    monkeypatch.setattr(engine, "visible_route", lambda *_, **__: types.FloorRoute(
        revision=0, source="here", target="view_0_choice", floor_index=0,
        status="reachable", distance_m=0.0, points=[observing.live.position],
        heading=0.0,
    ))
    monkeypatch.setattr(sim, "require", lambda: None)
    monkeypatch.setattr(session, "scene_for", lambda *_: scene)
    monkeypatch.setattr(walk_action.queries, "route_standpoint", lambda *_: "")
    headings = []

    def make_walk(*_args, **kwargs):
        headings.append(kwargs.get("final_heading"))
        observing.live.rotation = sim_package.coeffs_of(kwargs["final_heading"])
        return walk

    monkeypatch.setattr(walk_action.walker, "Walk", make_walk)
    monkeypatch.setattr(walk_action.control, "Control", lambda *_: AsyncMock())

    result, *_ = await walk_action._walk_live(
        SimpleNamespace(get_header=lambda *_a, **_k: ""),
        "episode", "view_0_choice", "Observe this rank view.",
    )

    assert headings == [0.0]
    assert result.heading == pytest.approx(0.0)
    assert result.observation is not None
    assert observing.live.captures == 1
    assert observing.graph.log[-1].capture == 1


async def test_a_walk_takes_no_capture_on_surveyed_floor(
    observing, monkeypatch,
):
    walk_action = importlib.import_module("agent.actions.skills.move")
    observing.live.observation_required = False
    observing.live.evidence.floor_cells = {0: {1}}
    observing.graph.spend("look", "", capture=1)
    walk = SimpleNamespace(
        done=True, crossings=[], distance_m=0.0, stopped_by="arrived",
        pose={"remaining_m": 0.0}, en_route_ids=[],
    )
    scene = SimpleNamespace(
        capture=lambda *_a, **_k: (
            projection.Capture(position=observing.live.position, heading=0.0, floor_index=0),
            {},
        ),
    )
    monkeypatch.setattr(engine, "read_live", lambda *_: observing)
    monkeypatch.setattr(walk_action.repository.episodes, "mutating", lambda *_: nullcontext())
    monkeypatch.setattr(walk_action.repository.episodes, "publish_state", lambda *_a, **_k: None)
    monkeypatch.setattr(engine, "display_id", lambda _episode, room: room)
    monkeypatch.setattr(engine, "view", lambda *_: None)
    monkeypatch.setattr(engine, "visible_route", lambda *_, **__: types.FloorRoute(
        revision=0, source="here", target="view_0_choice", floor_index=0,
        status="reachable", distance_m=0.0, points=[observing.live.position],
        heading=0.0,
    ))
    monkeypatch.setattr(sim, "require", lambda: None)
    monkeypatch.setattr(session, "scene_for", lambda *_: scene)
    monkeypatch.setattr(walk_action.queries, "route_standpoint", lambda *_: "")
    skipping = []

    def make_walk(*_args, **kwargs):
        skipping.append(kwargs["familiar"])
        return walk

    monkeypatch.setattr(walk_action.walker, "Walk", make_walk)
    monkeypatch.setattr(walk_action.control, "Control", lambda *_: AsyncMock())

    await walk_action._walk_live(
        SimpleNamespace(get_header=lambda *_a, **_k: ""),
        "episode", "view_0_choice", "Observe this rank view.",
    )

    assert skipping == ["none"]


async def test_long_walk_records_one_step_and_full_trail(observing, monkeypatch):
    destination = "area_0"
    walk_action = importlib.import_module("agent.actions.skills.move")
    observing.live.observation_required = False
    observing.live.evidence.floor_cells = {0: set(range(20))}
    observing.graph.spend("look", "", capture=1)
    steps_before = observing.graph.steps
    captures_before = observing.live.captures

    def route(*_args, **_kwargs):
        for distance in range(1, 9):
            yield {
                "position": [1.0 + distance, 0.0, 1.0],
                "rotation": observing.live.rotation, "heading": 0.0, "floor_index": 0,
                "distance_m": float(distance), "remaining_m": 8.0 - distance,
                "elapsed_ms": distance * 1000,
                "stopped_by": "arrived" if distance == 8 else "",
            }

    scene = SimpleNamespace(
        walk_route=route, walk_forward=route, path=lambda *_: {"found": False},
        capture=lambda *_a, **_k: (
            projection.Capture(
                position=observing.live.position,
                heading=0.0,
                floor_index=0,
            ),
            None,
        ),
    )
    monkeypatch.setattr(engine, "read_live", lambda *_: observing)
    monkeypatch.setattr(walk_action.world, "live_map_grids", lambda *_: [{
        "gw": 10, "gh": 2, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False] * 10 for _ in range(2)],
    }])
    monkeypatch.setattr(walk_action.repository.episodes, "mutating", lambda *_: nullcontext())
    monkeypatch.setattr(walk_action.repository.episodes, "publish_state", lambda *_a, **_k: None)
    monkeypatch.setattr(engine, "display_id", lambda _episode, room: room)
    monkeypatch.setattr(engine, "view", lambda *_: None)
    monkeypatch.setattr(sim, "require", lambda: None)
    monkeypatch.setattr(session, "scene_for", lambda *_: scene)
    monkeypatch.setattr(session, "cell_of", lambda *_: 1)
    monkeypatch.setattr(session, "area_at", lambda *_: "old")
    monkeypatch.setattr(session, "absorb", lambda *_a, **_k: None)
    monkeypatch.setattr(engine, "visible_route", lambda *_, **__: types.FloorRoute(
        revision=0, source="here", target=destination, floor_index=0,
        status="reachable", distance_m=8, points=[[1, 0, 1], [9, 0, 1]],
    ))
    published = []
    monkeypatch.setattr(
        walk_action.repository.episodes,
        "publish_state",
        lambda *_args, **kwargs: published.append(kwargs),
    )
    control = AsyncMock()
    control.__aenter__.return_value = SimpleNamespace(stopping=False, wait_while_paused=AsyncMock())
    monkeypatch.setattr(walk_action.control, "Control", lambda *_: control)
    monkeypatch.setattr(walk_action.asyncio, "sleep", AsyncMock())
    monkeypatch.setattr(walk_action, "time", SimpleNamespace(monotonic=lambda: 0.0))
    action = MagicMock()
    action.log = AsyncMock()
    action.__getitem__.return_value.put = AsyncMock()

    result, *_ = await walk_action._walk_live(
        action, "episode", destination, "Return through observed ground.",
    )

    assert result.reached and result.metres == 8.0
    assert not result.observation_required
    assert observing.graph.steps == steps_before + 1
    assert observing.live.captures == captures_before
    assert observing.live.metres_since_look == 0.0
    restored = EpisodeState.from_json_text(observing.to_json_text())
    record = restored.graph.log[-1]
    assert record.progress.status == "arrived"
    assert record.capture == captures_before
    assert record.trail == len(restored.live.pose_history) == 9
    assert result.observation is not None
    assert restored.live.pose_history[-1] == [9.0, 0.0, 1.0]
    assert action.log.await_args_list == []
    assert action.__getitem__.return_value.put.call_args.args[0].terminal
    assert all(call.args == (0,) for call in walk_action.asyncio.sleep.await_args_list)
    assert published[-1] == {}
    # The route crosses surveyed floor alone, so it takes no capture and writes the record
    # once, at its end.
    assert published[:-1] == []


@pytest.mark.parametrize("novelty", [0, 1])
def test_stalled_approach_survives_uninformative_looks(observing, novelty):
    observing.live.observation_required = False
    for _ in range(2):
        with observing.graph.calling("move"):
            observing.graph.spend(
                "walk", "", pose=observing.live.position, capture=observing.live.captures,
                progress=NavigationProgress(
                    action="walk", destination="cabinet", status="observation_required",
                ),
            )
            observing.live.captures += 1
            observing.graph.spend(
                "look", "", capture=observing.live.captures,
                progress=NavigationProgress(
                    action="look", new_instances=novelty, new_surveyed_cells=0,
                ),
            )
    saved = EpisodeState.from_json_text(observing.to_json_text())
    if novelty:
        engine.check_live_walk(saved, "cabinet")
    else:
        with pytest.raises(a11_status.StatusException, match="gained no evidence") as error:
            engine.check_live_walk(saved, "cabinet")
        assert error.value.status.code == StatusCode.FAILED_PRECONDITION
        engine.check_live_walk(saved, "shelf")
        saved.live.position[0] += 0.3
        engine.check_live_walk(saved, "cabinet")


def test_frontier_clusters_share_a_connected_unsurveyed_component() -> None:
    grid = {"gw": 80, "gh": 5, "voxel_m": 0.04}
    groups = [[161], [225]]

    merged = frontier.merge_boundary_groups(grid, groups, set(groups[0] + groups[1]))

    assert merged == [[161, 225]]


def test_observed_cells_split_an_unsurveyed_boundary() -> None:
    grid = {"gw": 8, "gh": 5, "voxel_m": 0.04}
    groups = [[17], [20]]
    barrier = {row * 8 + 2 for row in range(5)}

    merged = frontier.merge_boundary_groups(
        grid, groups, barrier | set(groups[0] + groups[1])
    )

    assert merged == groups


def test_unsurveyed_boundary_does_not_join_segmented_areas() -> None:
    grid = {"gw": 8, "gh": 5, "voxel_m": 0.04}
    groups = [[17], [20]]

    merged = frontier.merge_boundary_groups(
        grid, groups, set(groups[0] + groups[1]), ["area_0", "area_1"]
    )

    assert merged == groups


def test_split_frontier_reuses_a_frontier_id_once(monkeypatch) -> None:
    grid = {
        "gw": 32, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0,
    }
    groups = [list(range(16)), list(range(16, 32))]
    area = LiveArea(id="area", core=[0], cells=list(range(32)))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visited_rooms={"area"}, visit_order=["area"]),
        live=LiveState(openings={
            "area": [Frontier(id="area/1", cells=list(range(32)))],
        }),
    )
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(range(32)))
    monkeypatch.setattr(frontier, "clusters", lambda *_args: groups)
    monkeypatch.setattr(frontier, "merge_boundary_groups", lambda *_args: groups)

    session._refresh_frontiers(state, grid, 0, [area], set(), set())

    assert [way_out.id for way_out in state.live.openings["area"]] == ["area/1", "area/2"]


def test_a_frontier_narrower_than_the_body_is_no_frontier(monkeypatch) -> None:
    grid = {"gw": 40, "gh": 4, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.04}
    speck = [row * 40 + col for row in range(4) for col in range(4)]
    doorway = list(range(20, 36))
    area = LiveArea(id="area", core=[0], cells=list(range(160)))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visited_rooms={"area"}, visit_order=["area"]),
        live=LiveState(),
    )
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(speck + doorway))
    monkeypatch.setattr(frontier, "clusters", lambda *_args: [speck, doorway])
    monkeypatch.setattr(frontier, "merge_boundary_groups", lambda grid, groups, *_args: groups)

    session._refresh_frontiers(state, grid, 0, [area], set(), set())

    assert [way_out.cells for way_out in state.live.openings["area"]] == [doorway]


def test_a_frontier_moved_within_a_body_radius_keeps_its_id(monkeypatch) -> None:
    grid = {"gw": 80, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.04}
    area = LiveArea(id="area", core=[0], cells=list(range(80)))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visited_rooms={"area"}, visit_order=["area"]),
        live=LiveState(openings={"area": [
            Frontier(
                id="area/1", cells=list(range(16)), walked=True, crossed_at=[0.5, 0.0, 0.0],
                leads_to="hall",
            ),
            Frontier(id="area/2", cells=list(range(40, 56))),
        ]}),
    )
    moved = [list(range(19, 35)), list(range(64, 80))]
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(range(80)))
    monkeypatch.setattr(frontier, "clusters", lambda *_args: moved)
    monkeypatch.setattr(frontier, "merge_boundary_groups", lambda grid, groups, *_args: groups)

    session._refresh_frontiers(state, grid, 0, [area], set(), set())

    near, far = state.live.openings["area"]
    assert (near.id, near.cells, near.walked, near.leads_to) == ("area/1", moved[0], True, "hall")
    assert (far.id, far.cells, far.walked) == ("area/3", moved[1], False)


@pytest.mark.parametrize(("crossed_at", "walked"), [([0.5, 0.0, 0.0], True), ([0.02, 0.0, 0.0], False)])
def test_a_frontier_stays_walked_while_it_holds_a_cell_beside_its_crossing(
    monkeypatch, crossed_at, walked,
) -> None:
    grid = {"gw": 80, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.04}
    area = LiveArea(id="area", core=[0], cells=list(range(80)))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visited_rooms={"area"}, visit_order=["area"]),
        live=LiveState(openings={"area": [
            Frontier(id="area/1", cells=list(range(16)), walked=True, crossed_at=crossed_at),
        ]}),
    )
    grown = [list(range(19, 35))]
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(range(80)))
    monkeypatch.setattr(frontier, "clusters", lambda *_args: grown)
    monkeypatch.setattr(frontier, "merge_boundary_groups", lambda grid, groups, *_args: groups)

    session._refresh_frontiers(state, grid, 0, [area], set(), set())

    [way_out] = state.live.openings["area"]
    assert (way_out.id, way_out.walked) == ("area/1", walked)
    assert way_out.crossed_at == (crossed_at if walked else [])


def test_a_merged_frontier_stands_on_its_cell_nearest_the_middle(monkeypatch) -> None:
    grid = {"gw": 80, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.04}
    strips = [list(range(0, 20)), list(range(40, 60))]
    area = LiveArea(id="area", core=[0], cells=list(range(80)))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visited_rooms={"area"}, visit_order=["area"]),
        live=LiveState(),
    )
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(range(80)))
    monkeypatch.setattr(frontier, "clusters", lambda *_args: strips)
    monkeypatch.setattr(
        frontier, "merge_boundary_groups", lambda *_args: [strips[0] + strips[1]],
    )

    session._refresh_frontiers(state, grid, 0, [area], set(), set())

    [way_out] = state.live.openings["area"]
    assert way_out.position == frontier.world_of(grid, 19)


def test_a_level_camera_leaves_a_blind_floor_radius_and_a_tilted_one_sees_its_feet() -> None:
    assert sim_package.CAMERA_RIGS["stretch"].blind_radius_m == pytest.approx(1.92, abs=0.01)
    assert sim_package.CAMERA_RIGS["habitat"].blind_radius_m == pytest.approx(1.43, abs=0.01)
    assert sim_package.CAMERA_RIGS["wide"].blind_radius_m == 0.0


def test_the_stretch_rig_perceives_three_metres_and_the_others_five() -> None:
    assert {name: rig.view_radius_m for name, rig in sim_package.CAMERA_RIGS.items()} == {
        "habitat": 5.0, "wide": 5.0, "stretch": 3.0,
    }


def test_an_enclosed_patch_below_the_view_is_a_blind_pocket() -> None:
    grid = {"gw": 30, "gh": 20, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.1}
    hole = {row * 30 + col for row in range(5, 10) for col in range(5, 10)}
    far = {row * 30 + col for row in range(5, 10) for col in range(20, 25)}
    edge = {row * 30 + col for row in range(5, 10) for col in range(0, 3)}
    surveyed = set(range(600)) - hole - far - edge
    pose = [[0.75, 0.0, 0.75]]

    assert frontier.blind_pockets(grid, surveyed, pose, 1.0) == hole
    assert frontier.blind_pockets(grid, surveyed, pose, 0.2) == set()
    assert frontier.blind_pockets(grid, surveyed, [], 1.0) == set()


def test_closed_frontier_number_is_not_reissued(monkeypatch) -> None:
    grid = {
        "gw": 64, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0,
    }
    area = LiveArea(id="area", core=[0], cells=list(range(64)))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visited_rooms={"area"}, visit_order=["area"]),
        live=LiveState(),
    )
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(range(64)))
    monkeypatch.setattr(frontier, "merge_boundary_groups", lambda grid, groups, *_args: groups)
    folds = [
        [list(range(16)), list(range(32, 48))],
        [list(range(16))],
        [list(range(16)), list(range(48, 64))],
    ]
    for groups in folds:
        monkeypatch.setattr(frontier, "clusters", lambda *_args, groups=groups: groups)
        session._refresh_frontiers(state, grid, 0, [area], set(), set())

    assert [way_out.id for way_out in state.live.openings["area"]] == ["area/1", "area/3"]
    restored = EpisodeState.from_json_text(state.to_json_text())
    assert restored.live.frontier_count == 3


def test_frontier_numbers_run_across_areas_and_follow_a_cluster_into_another(monkeypatch) -> None:
    grid = {"gw": 64, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0}
    west = LiveArea(id="west", core=[0], cells=list(range(32)))
    east = LiveArea(id="east", core=[63], cells=list(range(32, 64)))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="west", visited_rooms={"west"}, visit_order=["west", "east"]),
        live=LiveState(frontier_count=4),
    )
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(range(64)))
    monkeypatch.setattr(frontier, "merge_boundary_groups", lambda grid, groups, *_args: groups)
    monkeypatch.setattr(frontier, "clusters", lambda *_args: [list(range(16)), list(range(40, 56))])
    session._refresh_frontiers(state, grid, 0, [west, east], set(), set())
    assert [way_out.id for way_out in state.live.openings["west"]] == ["west/5"]
    assert [way_out.id for way_out in state.live.openings["east"]] == ["east/6"]

    # Re-segmentation hands the western cluster to the eastern area.
    moved = [LiveArea(id="east", core=[63], cells=list(range(64)))]
    session._refresh_frontiers(state, grid, 0, moved, set(), set())
    assert sorted(way_out.id for way_out in state.live.openings["east"]) == ["east/5", "east/6"]
    assert state.live.frontier_count == 6


def test_a_frontier_on_unassigned_floor_goes_to_the_nearest_area(monkeypatch) -> None:
    grid = {"gw": 80, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 0.04}
    area = LiveArea(id="area", core=[0], cells=list(range(20)))
    rim, far = list(range(30, 46)), list(range(60, 76))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="area", visited_rooms={"area"}, visit_order=["area"]),
        live=LiveState(),
    )
    monkeypatch.setattr(frontier, "frontier_cells", lambda *_args: set(rim + far))
    monkeypatch.setattr(frontier, "clusters", lambda *_args: [rim, far])
    monkeypatch.setattr(frontier, "merge_boundary_groups", lambda grid, groups, *_args: groups)

    session._refresh_frontiers(state, grid, 0, [area], set(), set())

    assert [way_out.cells for way_out in state.live.openings["area"]] == [rim]


def test_sensor_shadow_blocks_frontier_cells_into_enclosed_fog() -> None:
    grid = {
        "gw": 9, "gh": 9, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0,
    }
    leaf = {row * 9 + 6 for row in range(2, 7)}
    pocket = {row * 9 + 7 for row in range(3, 6)}
    doorway = {4 * 9}
    floor = set(range(81)) - leaf - pocket - doorway
    surveyed = floor | leaf
    edge = frontier.frontier_cells(grid, floor, surveyed, leaf)

    # The pocket behind the leaf closes inside the grid; the doorway's fog runs off it.
    shadowed = frontier.unhidden_frontier_cells(grid, edge, surveyed, pocket | doorway, 10.0)
    unshadowed = frontier.unhidden_frontier_cells(grid, edge, surveyed, set(), 10.0)

    beside_pocket = {2 * 9 + 7, 6 * 9 + 7, 4 * 9 + 8}
    beside_doorway = {3 * 9, 4 * 9 + 1, 5 * 9}
    assert beside_pocket | beside_doorway <= edge
    assert not beside_pocket & shadowed
    assert beside_doorway <= shadowed
    assert unshadowed == edge


def test_hidden_fog_running_past_the_radius_keeps_its_frontier() -> None:
    grid = {
        "gw": 3, "gh": 20, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0,
    }
    # One floor row over a walled strip of hidden fog, closed off 18 m down.
    floor = {0, 1, 2}
    walls = {row * 3 + col for row in range(1, 20) for col in (0, 2)} | {19 * 3 + 1}
    strip = {row * 3 + 1 for row in range(1, 19)}
    surveyed = floor | walls
    edge = frontier.frontier_cells(grid, floor, surveyed, set())

    assert frontier.unhidden_frontier_cells(grid, edge, surveyed, strip, 5.0) == edge
    assert frontier.unhidden_frontier_cells(grid, edge, surveyed, strip, 30.0) == set()


def test_projected_fog_fills_the_possible_view_cone() -> None:
    grid = {
        "gw": 9, "gh": 9, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0,
    }
    position = (4.5, 0.0, 4.5)
    visible = frontier.visible_fog_cells(
        grid, {40}, set(), set(), position, (math.pi,), 10.0, 40.0,
    )
    walled = frontier.visible_fog_cells(
        grid, {40}, {3 * 9 + col for col in range(3, 6)}, set(),
        position, (math.pi,), 10.0, 40.0,
    )

    assert visible
    assert visible < set(range(81)) - {40}
    assert walled < visible


def test_map_views_cast_only_the_octants_their_cones_meet() -> None:
    width, height = 41, 37
    blocked = {row * width + 25 for row in range(5, 30)} | {30 * width + col for col in range(41)}
    grid = dict(gw=width, gh=height, min_x=0.0, min_z=0.0, voxel_m=1.0)
    origin = (20.5, 0.0, 18.5)
    for headings in ((0.0,), (1.2,), (-2.9, 0.4), (math.pi,)):
        cones = frontier.visible_map_views(grid, blocked, set(), [(origin, headings)], 15.0, 79.0)
        full = frontier._map_visibility(width, height, 18, 20, 15, frozenset(blocked))
        expected = {
            cell for cell in full
            for row, col in [divmod(cell, width)]
            if math.hypot(row - 18, col - 20) <= 15.0
            and frontier._inside_headings(row, col, 18, 20, headings, math.radians(79.0) / 2)
        }
        assert cones == [expected]


def test_a_live_walk_ends_facing_its_object_and_sweeps_otherwise(
    observing, monkeypatch,
) -> None:
    walk_action = importlib.import_module("agent.actions.skills.move")
    observing.live.instances = {
        "chair": LiveInstance(node_id="chair", category="chair", pixels=100),
    }
    chair = types.Target(kind="object", ref="chair@(1.0,2.0)", node_id="chair", point=[1, 0, 3])
    point = types.Target(kind="point", ref="@(1.0,2.0)", point=[1, 0, 3])
    faced = []
    monkeypatch.setattr(
        walk_action.queries, "faced", lambda _state, node_id: node_id in faced,
    )

    assert walk_action._closing_looks(observing, "", chair, True) == [chair, "fan"]
    assert walk_action._closing_looks(observing, "", chair, False) == ["fan"]
    assert walk_action._closing_looks(observing, "", point, True) == ["fan"]
    assert walk_action._closing_looks(observing, "", None, False) == ["fan"]
    assert walk_action._closing_looks(observing, "left", chair, True) == ["left"]
    assert walk_action._closing_looks(observing, point, chair, True) == [point]
    faced.append("chair")
    assert walk_action._closing_looks(observing, "", chair, True) == []


def test_a_capture_faces_an_object_from_its_pose_at_its_placement(observing) -> None:
    observing.live.instances = {"chair": LiveInstance(
        node_id="chair", category="chair", pixels=100, position=[1.0, 0.0, 3.0],
    )}
    observing.live.look_poses = [[1.0, 0.0, 1.0, 0.005]]
    assert queries.faced(observing, "chair")
    observing.live.look_poses = [[1.0, 0.0, 1.0, 0.5]]
    assert not queries.faced(observing, "chair")


@pytest.mark.parametrize(("captures", "visible", "rendered"), [
    (2, {"chair"}, True),
    (2, {"lamp"}, False),
    (1, {"chair"}, None),
])
def test_the_capture_facing_a_walk_object_says_whether_it_showed_it(
    observing, monkeypatch, captures, visible, rendered,
) -> None:
    walk_action = importlib.import_module("agent.actions.skills.move")
    observing.live.captures = captures
    monkeypatch.setattr(walk_action.engine, "load_state", lambda _episode_id: observing)
    monkeypatch.setattr(
        session, "latest_capture",
        lambda _episode_id: SimpleNamespace(sequence=captures, capture=object()),
    )
    monkeypatch.setattr(session, "visible_instance_ids", lambda _state, _capture: visible)
    chair = LiveInstance(node_id="chair", category="chair", pixels=100)

    assert walk_action._faced_rendered("episode", 1, chair) is rendered


def test_a_facing_capture_rewrites_the_walk_record_beside_line(observing, monkeypatch) -> None:
    start = len(observing.graph.log)
    observing.graph.spend("walk", "", progress=NavigationProgress(
        action="walk", destination="chair", target_distance_m=0.6, target_in_sight=True,
        target_rendered=False,
    ))
    observing.graph.spend("look", "", progress=NavigationProgress(action="look"))
    monkeypatch.setattr(
        engine.repository.episodes, "update",
        lambda _episode_id, change, **_kwargs: change(observing),
    )

    engine.record_target_rendered("episode", start, True)

    walked = observing.graph.log[start].progress
    assert walked.target_rendered is True
    line = benchmarks.beside_target(
        "chair", walked.target_distance_m, walked.target_in_sight, walked.target_rendered,
    )
    assert line.endswith(".") and "not in last capture" not in line


def test_a_chain_walk_ends_early_only_at_the_approach_standoff(observing, monkeypatch) -> None:
    walker = importlib.import_module("agent.sim.walker")
    observing.live.instances = {"chair": LiveInstance(
        node_id="chair", category="chair", pixels=100, position=[1.0, 0.5, 1.8],
        evidence_cells={0: [33]},
    )}
    observing.live.position = [1.0, 0.0, 1.0]
    monkeypatch.setattr(walker.queries, "in_sight", lambda *_: True)
    chair = observing.live.instances["chair"]

    assert walker.reached(observing, chair)()[0] == "target_reached"
    observing.benchmark_episode = BenchmarkEpisode(split="val_unseen", index=0)
    assert walker.reached(observing, chair)() is None
    chair.position = [1.0, 0.5, 1.2]
    assert walker.reached(observing, chair)()[0] == "target_reached"


def test_a_walk_to_an_object_turns_where_a_look_toward_it_aims(observing, monkeypatch) -> None:
    walk_action = importlib.import_module("agent.actions.skills.move")
    walker = importlib.import_module("agent.sim.walker")
    grid = {"gw": 10, "gh": 10, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0}
    monkeypatch.setattr(nav.world, "live_map_grids", lambda *_: [grid])
    # Seen at cell 33, centre (3.5, 3.5); its raw position lies straight ahead along +Z.
    observing.live.instances = {"chair": LiveInstance(
        node_id="chair", category="chair", pixels=100, position=[1.0, 0.5, 3.0],
        evidence_cells={0: [33]},
    )}
    monkeypatch.setattr(walk_action, "_target_instance",
                        lambda state, _target: state.live.instances["chair"])
    stop = [1.0, 0.0, 1.0]
    aim = math.atan2(3.5 - 1.0, 3.5 - 1.0)
    route = types.FloorRoute(
        revision=0, source="here", target="area_0/chair", floor_index=0,
        status="reachable", distance_m=1, points=[[0.0, 0.0, 1.0], stop],
    )

    assert walk_action._final_heading(observing, route) == pytest.approx(aim)
    observing.live.position = stop
    monkeypatch.setattr(walker.queries, "in_sight", lambda *_: True)
    observing.live.instances["chair"].position = [1.0, 0.5, 1.5]
    reason, heading = walker.reached(observing, observing.live.instances["chair"])()
    assert reason == "target_reached" and heading == pytest.approx(aim)

    observing.live.look_poses = [[*stop, aim]]
    assert queries.faced(observing, "chair")
    target = types.Target(kind="object", ref="chair@(0.0,0.0)", node_id="chair")
    assert walk_action._closing_looks(observing, "", target, True) == []

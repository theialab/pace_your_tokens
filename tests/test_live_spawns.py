"""Seeded live starts use the principal navmesh island and a reproducible heading."""

from types import SimpleNamespace

import pytest
from a11 import status as a11_status

from agent import sim as sim_package, state
from agent.episode import moves, verbs
from agent.mapping import visual_memory, projection
from agent.sim import session, sim


@pytest.fixture
def spawn_scene(monkeypatch):
    samples = [[1.0, 0.0, 0.0], [2.0, 3.0, 0.0]]
    pathfinder = SimpleNamespace()
    pathfinder.sample_calls = []

    def seed(value):
        pathfinder.points = iter(samples)

    def restore(position, rotation):
        if rotation is not None:
            scene.rotation = rotation
        return position, scene.rotation

    pathfinder.seed = seed
    def sample(*, max_tries, island_index):
        pathfinder.sample_calls.append((max_tries, island_index))
        return next(pathfinder.points)

    pathfinder.get_random_navigable_point = sample
    scene = sim.Scene.__new__(sim.Scene)
    scene.dataset = "HM3D-Live"
    scene.house = "house"
    scene.body_name = "habitat"
    scene.sim = SimpleNamespace(pathfinder=pathfinder)
    scene.rotation = [0.0, 0.0, 0.0, 1.0]
    monkeypatch.setattr(scene, "_restore", restore)
    monkeypatch.setattr(scene, "_pose", lambda pose: pose)
    monkeypatch.setattr(sim.world, "live_map_grids", lambda *_: [{"floor_y": 3.0}])
    return scene


def test_first_downward_and_level_looks_are_separate_steps(monkeypatch, tmp_path) -> None:
    class Scene:
        def capture(
            self, position, _rotation, _grid, floor, detect, preview=False,
            pitch_degrees=0.0,
        ):
            previews.append(preview)
            pitches.append(pitch_degrees)
            frames = (
                {"colour": b"C", "depth": b"D"}
                if preview
                else None
            )
            return projection.Capture(
                position=list(position),
                heading=0.0,
                floor_index=floor,
                instances=(
                    [projection.InstanceSeen(
                        node_id="chair", category="chair", pixels=100,
                    )]
                    if pitch_degrees < 0
                    else []
                ),
            ), frames

    current = state.EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=state.LiveState(
            floor_index=0,
            position=[1.0, 0.0, 2.0],
            rotation=sim_package.coeffs_of(0.0),
            pose_history=[[1.0, 0.0, 2.0]],
        ),
        graph=state.GraphState(location=""),
    )
    grid = {
        "gw": 2, "gh": 2, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False, False], [False, False]],
    }
    previews = []
    pitches = []
    archived = []
    captured = []
    revealed = []
    monkeypatch.setattr(verbs.nav, "display_ids", lambda *_: {})
    monkeypatch.setattr(verbs.world, "live_map_grids", lambda *_: [grid])
    monkeypatch.setattr(session, "scene_for", lambda *_: Scene())
    monkeypatch.setattr(
        session, "absorb",
        lambda _episode, held, _capture, _grid: setattr(
            held.live, "captures", held.live.captures + 1
        ),
    )
    monkeypatch.setattr(
        visual_memory, "keep", lambda _path, sequence, *_args, **_kwargs: archived.append(sequence)
    )
    monkeypatch.setattr(
        session, "remember_capture", lambda _episode, latest: captured.append(latest)
    )
    monkeypatch.setattr(session, "area_at", lambda *_: "area_0")
    monkeypatch.setattr(
        session, "visible_instance_ids",
        lambda _held, capture: [instance.node_id for instance in capture.instances],
    )
    monkeypatch.setattr(
        moves, "stand_in", lambda held, room: setattr(held.graph, "location", room)
    )
    monkeypatch.setattr(session, "nodes_for", lambda *_: [])
    monkeypatch.setattr(
        moves, "reveal", lambda _held, ids, _room: (revealed.extend(ids), {})[1]
    )
    monkeypatch.setattr(state, "episode_dir", lambda _episode: tmp_path)

    opened, down = verbs.look(
        current, "episode",
        pitch_degrees=-sim_package.LOOK_PITCH_DEGREES,
    )
    opened, level = verbs.look(opened, "episode")

    assert previews == [True, True]
    assert pitches == [-sim_package.LOOK_PITCH_DEGREES, 0.0]
    assert archived == [1, 2]
    assert opened.live.captures == 2
    assert opened.graph.steps == 2
    assert level.room == "area_0"
    assert down.room == "area_0"
    assert opened.live.position == [1.0, 0.0, 2.0]
    assert opened.live.pose_history == [[1.0, 0.0, 2.0], [1.0, 0.0, 2.0]]
    assert len(opened.live.look_poses) == 2
    assert revealed == ["chair"]
    assert [latest.sequence for latest in captured] == [1, 2]
    assert all(latest.colour == b"C" for latest in captured)


@pytest.mark.parametrize("floor", [None, 0])
def test_spawn_uses_principal_island_and_rejects_unmapped_heights(spawn_scene, floor):
    placed = spawn_scene.place_start(0, floor)
    assert placed["position"] == [2.0, 3.0, 0.0]
    assert set(spawn_scene.sim.pathfinder.sample_calls) == {(10, 0)}


def test_spawn_heading_is_independent_of_the_previous_pose(spawn_scene):
    first = spawn_scene.place_start(0)
    spawn_scene.rotation = [0.0, 1.0, 0.0, 0.0]
    assert spawn_scene.place_start(0) == first
    assert spawn_scene.place_start(1)["rotation"] != first["rotation"]


def test_spawn_refuses_a_floor_without_navigable_positions(spawn_scene):
    pathfinder = spawn_scene.sim.pathfinder
    pathfinder.get_random_navigable_point = lambda **_kwargs: [0.0, 0.0, 0.0]
    with pytest.raises(a11_status.StatusException) as raised:
        spawn_scene.place_start(0, 0)
    assert raised.value.status.code.name == "FAILED_PRECONDITION"
    assert "no start point on floor 0" in raised.value.status.message

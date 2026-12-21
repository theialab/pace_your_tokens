"""Verify movement folds in real evidence on its own schedule, and preserves it otherwise."""

from __future__ import annotations


import pytest

from agent import mapping, sim
from agent.sim import walker
from agent.mapping import projection
from agent.state import (
    EpisodeState,
    GraphState,
    LiveInstance,
    Frontier,
    LiveState,
    SurveyEvidence,
)


class _Scene:
    def __init__(self) -> None:
        self.captures = 0
        self.pitches = []

    def walk_route(self, *_args, **_kwargs):
        yield {
            "position": [1.5, 0.0, 1.5],
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "heading": 0.0,
            "floor_index": 0,
            "distance_m": 0.02,  # short of SURVEY_GAP_M, so this alone never triggers a capture
            "remaining_m": 1.0,
            "elapsed_ms": 40,
            "stopped_by": "",
        }

    def path(self, *_args):
        return {"found": False}

    def capture(self, position, _rotation, _grid, floor_index, _detect, **kwargs):
        self.captures += 1
        self.pitches.append(kwargs.get("pitch_degrees", 0.0))
        # The real value, because a route capture is folded into the survey and archived, and
        # both read its fields.
        return (
            projection.Capture(position=list(position), heading=0.0, floor_index=floor_index),
            None,
        )


def test_surveyed_walk_allows_the_robot_pose_connector_only_for_routing() -> None:
    class RecordingScene(_Scene):
        def __init__(self) -> None:
            super().__init__()
            self.allowed = None

        def walk_route(self, *_args, **_kwargs):
            self.allowed = _args[6]
            return iter(())

    grid = {
        "gw": 4, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False, False, False, False]],
    }
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location=""),
        live=LiveState(
            floor_index=0, position=[0.5, 0.0, 0.5],
            rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=SurveyEvidence(floor_cells={0: {2, 3}}),
        ),
    )
    scene = RecordingScene()

    walker.Walk(state, scene, [3.5, 0.0, 0.5], [grid], surveyed_only=True)

    assert scene.allowed == {0, 1, 2, 3}
    assert state.live.evidence.floor_cells[0] == {2, 3}


def test_a_walk_into_unknown_floor_moves_without_a_downward_capture() -> None:
    grid = {
        "gw": 4, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False, False, False, False]],
    }
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            floor_index=0, position=[0.5, 0.0, 0.5],
            rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=SurveyEvidence(floor_cells={0: {0, 3}}),
        ),
    )
    scene = _Scene()
    walk = walker.Walk(
        state, scene, [3.5, 0.0, 0.5], [grid], surveyed_only=True,
    )

    walk.step()
    assert -sim.LOOK_PITCH_DEGREES not in scene.pitches
    assert walk.distance_m == 0.02


def test_a_walk_reaching_the_unseen_boundary_takes_no_downward_capture(monkeypatch) -> None:
    class BoundaryScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            yield {
                "position": [1.5, 0.0, 0.5],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "heading": 0.0,
                "floor_index": 0,
                "distance_m": 1.0,
                "remaining_m": 1.0,
                "elapsed_ms": 40,
                "stopped_by": "",
            }

    grid = {
        "gw": 3, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False, False, False]],
    }
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            floor_index=0, position=[0.5, 0.0, 0.5],
            rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=SurveyEvidence(floor_cells={0: {0, 1}}),
        ),
    )
    scene = BoundaryScene()
    rebuilds = []

    def absorb(*_args, **kwargs):
        rebuilds.append(kwargs.get("rebuild_topology", True))

    monkeypatch.setattr(walker.session, "absorb", absorb)

    walk = walker.Walk(
        state,
        scene,
        [2.5, 0.0, 0.5],
        [grid],
        surveyed_only=True,
        route_points=[
            [0.5, 0.0, 0.5],
            [1.5, 0.0, 0.5],
            [2.5, 0.0, 0.5],
        ],
    )

    walk.step()
    assert -sim.LOOK_PITCH_DEGREES not in scene.pitches
    assert all(rebuild is False for rebuild in rebuilds)


@pytest.mark.parametrize("known", [set(), {0, 1}])
def test_walk_does_not_add_its_body_clearance_to_the_survey(known: set[int]) -> None:
    grid = {
        "gw": 3,
        "gh": 3,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "floor_y": 0.0,
        "blocked": [[False] * 3 for _ in range(3)],
    }
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0]
        ),
    )
    state.live.evidence.floor_cells = {0: set(known)}
    scene = _Scene()
    walk = walker.Walk(state, scene, [1.5, 0.0, 2.5], [grid])
    assert walk.step() is None
    assert state.live.evidence.floor_cells[0] == known
    assert scene.captures == 0
    assert state.live.captures == 0
    assert walk.distance_m == 0.02


def test_walk_stops_before_publishing_another_floor() -> None:
    class CrossingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            yield {
                "position": [1.5, 3.0, 1.5],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "heading": 0.0,
                "floor_index": 1,
                "distance_m": 1.0,
                "remaining_m": 0.0,
                "elapsed_ms": 400,
                "stopped_by": "arrived",
            }

    grids = [
        {"floor_y": 0.0, "blocked": [[False]]},
        {"floor_y": 3.0, "blocked": [[False]]},
    ]
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            floor_index=0,
            position=[0.5, 0.0, 0.5],
            rotation=[0.0, 0.0, 0.0, 1.0],
        ),
    )

    walk = walker.Walk(state, CrossingScene(), [0.5, 3.0, 0.5], grids)

    assert walk.step() is None
    assert walk.done
    assert walk.stopped_by == "floor_boundary"
    assert state.live.position == [0.5, 0.0, 0.5]


def test_walk_returns_a_terminal_sample_at_its_distance_limit() -> None:
    class LongScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for distance in (0.5, 1.0, 1.5):
                yield {
                    "position": [1.5, 0.0, 1.5 + distance],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0,
                    "floor_index": 0,
                    "distance_m": distance,
                    "remaining_m": 2.0 - distance,
                    "elapsed_ms": int(distance * 1000),
                    "stopped_by": "",
                }

    grid = {
        "gw": 4,
        "gh": 4,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "floor_y": 0.0,
        "blocked": [[False] * 4 for _ in range(4)],
    }
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0]
        ),
    )
    walk = walker.Walk(
        state,
        LongScene(),
        [1.5, 0.0, 3.5],
        [grid],
        sample_interval_ms=2000,
        max_distance_m=1.0,
    )

    assert walk.step() is None
    sample = walk.step()

    assert sample is not None and sample.terminal
    assert sample.distance_m == 1.0
    assert sample.remaining_m == 1.0
    assert walk.done and walk.stopped_by == "segment_limit"
    assert state.live.position == [1.5, 0.0, 2.5]


@pytest.mark.parametrize("distance, required", [(0.0, False), (0.25, True)])
def test_survey_boundary_requires_a_look_only_after_progress(
    distance: float, required: bool,
) -> None:
    """A boundary at the captured starting point leaves another destination walkable."""
    class BoundaryScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            yield {
                "position": [1.5, 0.0, 1.5 + distance],
                "rotation": [0.0, 0.0, 0.0, 1.0],
                "heading": 0.0,
                "floor_index": 0,
                "distance_m": distance,
                "remaining_m": 1.0,
                "elapsed_ms": 40,
                "stopped_by": "survey_boundary",
            }

    grid = {"floor_y": 0.0, "blocked": [[False]]}
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            floor_index=0,
            position=[1.5, 0.0, 1.5],
            rotation=[0.0, 0.0, 0.0, 1.0],
            look_poses=[
                [1.5, 0.0, 1.5, heading]
                for heading in (0.0, 1.570796, 3.141593, -1.570796)
            ],
        ),
    )
    walk = walker.Walk(state, BoundaryScene(), [1.5, 0.0, 2.5], [grid])

    sample = walk.step()

    assert sample is not None and sample.terminal
    assert walk.stopped_by == "survey_boundary"
    assert state.live.observation_required is required


def test_routed_walk_takes_no_capture_on_elapsed_time_alone(monkeypatch) -> None:
    """Time walked short of `mapping.SURVEY_GAP_M` and a capture turn takes no capture."""
    class SamplingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for elapsed in (40, 1500):
                yield {
                    "position": [1.5, 0.0, 1.5],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0,
                    "floor_index": 0,
                    "distance_m": elapsed / 100_000,  # well under SURVEY_GAP_M throughout
                    "remaining_m": 1.0,
                    "elapsed_ms": elapsed,
                    "stopped_by": "",
                }

    scene = SamplingScene()
    absorbed = []
    rebuilds = []

    def absorb(*args, **kwargs):
        absorbed.append(args[2])
        rebuilds.append(kwargs.get("rebuild_topology", True))

    monkeypatch.setattr(walker.session, "absorb", absorb)
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0]
        ),
    )
    grid = {
        "gw": 3,
        "gh": 3,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "floor_y": 0.0,
        "blocked": [[False] * 3 for _ in range(3)],
    }
    walk = walker.Walk(
        state,
        scene,
        [1.5, 0.0, 2.5],
        [grid],
        episode_id="episode",
        sample_interval_ms=2000,
    )

    assert walk.step() is None
    assert not walk.captured
    assert walk.step() is None
    assert not walk.captured
    assert walk.captures == 0
    assert scene.captures == 0
    assert absorbed == []


def test_routed_walk_captures_every_thirty_degrees_while_turning(monkeypatch) -> None:
    class TurningScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            headings = [index * 0.2 for index in range(1, 16)]
            headings.append(3.141592653589793)
            previous = 0.0
            for index, heading in enumerate(headings, 1):
                yield {
                    "position": [1.5, 0.0, 1.5],
                    "rotation": sim.coeffs_of(heading),
                    "heading": heading,
                    "floor_index": 0,
                    "distance_m": 0.0,
                    "remaining_m": 0.0,
                    "elapsed_ms": index * 40,
                    "stopped_by": "arrived" if index == len(headings) else "",
                    "turned_rad": abs(heading - previous),
                }
                previous = heading

    scene = TurningScene()
    absorbed = []
    monkeypatch.setattr(
        walker.session, "absorb", lambda *args, **_kwargs: absorbed.append(args[2]),
    )
    monkeypatch.setattr(walker.visual_memory, "keep", lambda *_args, **_kwargs: None)
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            position=[1.5, 0.0, 1.5], rotation=sim.coeffs_of(0.0)
        ),
    )
    grid = {
        "gw": 3,
        "gh": 3,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "floor_y": 0.0,
        "blocked": [[False] * 3 for _ in range(3)],
    }
    walk = walker.Walk(
        state,
        scene,
        [1.5, 0.0, 1.5],
        [grid],
        episode_id="episode",
    )

    samples = []
    while not walk.done:
        sample = walk.step()
        if sample is not None:
            samples.append(sample)

    assert walk.stopped_by == "arrived"
    assert walk.distance_m == 0.0
    assert walk.captures == 5
    assert scene.captures == 5
    assert len(absorbed) == 5
    assert len([sample for sample in samples if not sample.terminal]) == 5
    assert samples[-1].terminal


def test_routed_walk_captures_at_least_every_survey_gap(monkeypatch) -> None:
    """No time interval requested: a capture still folds in once `SURVEY_GAP_M` accumulates,
    and it resets ``metres_since_look`` the same as an explicit look would."""
    class SamplingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for distance in (0.02, mapping.SURVEY_GAP_M + 0.01):
                yield {
                    "position": [1.5, 0.0, 1.5 + distance],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0,
                    "floor_index": 0,
                    "distance_m": distance,
                    "remaining_m": 1.0,
                    "elapsed_ms": 40,
                    "stopped_by": "",
                }

    scene = SamplingScene()
    absorbed = []
    monkeypatch.setattr(
        walker.session, "absorb", lambda *args, **_kwargs: absorbed.append(args[2]),
    )
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0], metres_since_look=1.0,
        ),
    )
    grid = {
        "gw": 3,
        "gh": 3,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "floor_y": 0.0,
        "blocked": [[False] * 3 for _ in range(3)],
    }
    walk = walker.Walk(state, scene, [1.5, 0.0, 3.0], [grid], episode_id="episode")

    assert walk.step() is None
    assert not walk.captured
    assert walk.step() is None
    assert walk.captured
    assert scene.captures == 1
    assert len(absorbed) == 1
    assert state.live.metres_since_look == 0.0


def test_a_teleported_walk_captures_only_once_it_leaves_surveyed_floor(monkeypatch) -> None:
    """Surveyed floor is crossed with no capture yet counts its robot actions, and the first
    pose off it takes the capture that fell due on the way."""
    class CrossingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for index, z in enumerate((1.2, 1.5, 1.9, 2.3), 1):
                yield {
                    "position": [0.5, 0.0, z],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0,
                    "floor_index": 0,
                    "distance_m": z - 1.1,
                    "remaining_m": 1.0,
                    "elapsed_ms": index * 500,
                    "stopped_by": "",
                }

    scene = CrossingScene()
    monkeypatch.setattr(walker.session, "absorb", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(walker.visual_memory, "keep", lambda *_args, **_kwargs: None)
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(position=[0.5, 0.0, 1.1], rotation=[0.0, 0.0, 0.0, 1.0]),
    )
    state.live.evidence.floor_cells[0] = {0, 1}
    grid = {
        "gw": 1,
        "gh": 3,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "floor_y": 0.0,
        "blocked": [[False] for _ in range(3)],
    }
    walk = walker.Walk(
        state, scene, [0.5, 0.0, 2.7], [grid], episode_id="episode",
        familiar="none",
    )

    for _ in range(3):
        walk.step()
    assert scene.captures == 0
    assert walker.metrics.actions_taken(state) == 4
    walk.step()
    assert walk.captured
    assert scene.captures == 1


def test_a_walk_over_familiar_floor_takes_no_capture(monkeypatch, scratch_episodes) -> None:
    """A ``none`` walk takes no capture where one falls due on surveyed floor: no perception,
    no fold, no cells and no archived frame."""
    class CrossingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for index, z in enumerate((1.2, 1.5, 1.9), 1):
                yield {
                    "position": [0.5, 0.0, z], "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0, "floor_index": 0, "distance_m": z - 1.1,
                    "remaining_m": 1.0, "elapsed_ms": index * 500, "stopped_by": "",
                }

    scene = CrossingScene()
    absorbed = []
    monkeypatch.setattr(walker.session, "absorb", lambda *args, **_kwargs: absorbed.append(args))
    monkeypatch.setattr(walker.session, "detector", lambda *_: pytest.fail("perception ran"))
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(position=[0.5, 0.0, 1.1], rotation=[0.0, 0.0, 0.0, 1.0]),
    )
    state.live.evidence.floor_cells[0] = {0, 1}
    grid = {
        "gw": 1, "gh": 3, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False] for _ in range(3)],
    }
    walk = walker.Walk(
        state, scene, [0.5, 0.0, 2.7], [grid], episode_id="episode", familiar="none",
    )

    for _ in range(3):
        walk.step()

    where = walker.episode_state.episode_dir("episode")
    assert scene.captures == 0 and not absorbed and walk.captures == 0
    assert state.live.captures == 0
    assert walker.visual_memory.deltas(where) == []
    assert state.live.evidence.floor_cells[0] == {0, 1} and not state.live.instances
    assert not state.live.evidence.wall_cells and not state.live.look_poses


@pytest.mark.parametrize(("searched", "captured"), [({0: 1, 1: 1}, False), ({}, True)])
def test_surveyed_floor_not_searched_for_a_word_is_captured_again(
    monkeypatch, searched, captured,
) -> None:
    """Surveyed floor teleports only where its captures searched for every vocabulary word."""
    class CrossingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for index, z in enumerate((1.2, 1.5, 1.9), 1):
                yield {
                    "position": [0.5, 0.0, z],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0,
                    "floor_index": 0,
                    "distance_m": z - 1.1,
                    "remaining_m": 1.0,
                    "elapsed_ms": index * 500,
                    "stopped_by": "",
                }

    scene = CrossingScene()
    monkeypatch.setattr(walker.session, "absorb", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(walker.visual_memory, "keep", lambda *_args, **_kwargs: None)
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(
            position=[0.5, 0.0, 1.1], rotation=[0.0, 0.0, 0.0, 1.0], vocabulary=["cactus"],
        ),
    )
    state.live.evidence.floor_cells[0] = {0, 1, 2}
    state.live.evidence.vocabulary_cells[0] = searched
    grid = {
        "gw": 1, "gh": 3, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False] for _ in range(3)],
    }
    walk = walker.Walk(
        state, scene, [0.5, 0.0, 2.7], [grid], episode_id="episode",
        familiar="none",
    )

    for _ in range(2):
        walk.step()
    assert (scene.captures > 0) == captured


def test_a_teleported_walk_captures_before_its_route_leaves_surveyed_floor(monkeypatch) -> None:
    """With a supplied route, the capture fires on surveyed floor once the route within
    `SURVEY_GAP_M` ahead crosses unsurveyed floor."""
    class CrossingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for index, z in enumerate((1.2, 1.5, 1.8), 1):
                yield {
                    "position": [0.5, 0.0, z],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0,
                    "floor_index": 0,
                    "distance_m": z - 1.1,
                    "remaining_m": 2.7 - z,
                    "elapsed_ms": index * 200,
                    "stopped_by": "",
                }

    scene = CrossingScene()
    monkeypatch.setattr(walker.session, "absorb", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(walker.visual_memory, "keep", lambda *_args, **_kwargs: None)
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(position=[0.5, 0.0, 1.1], rotation=[0.0, 0.0, 0.0, 1.0]),
    )
    state.live.evidence.floor_cells[0] = {0, 1}
    grid = {
        "gw": 1,
        "gh": 3,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "floor_y": 0.0,
        "blocked": [[False] for _ in range(3)],
    }
    walk = walker.Walk(
        state, scene, [0.5, 0.0, 2.7], [grid], episode_id="episode",
        route_points=[[0.5, 0.0, 1.1], [0.5, 0.0, 2.7]], familiar="none",
    )

    walk.step()
    walk.step()
    assert scene.captures == 0
    walk.step()
    assert walk.captured
    assert scene.captures == 1


def test_walk_crosses_into_a_new_area_without_stopping(monkeypatch) -> None:
    """A walk does not pause to ask for a look: it takes its own captures as it goes
    (`test_routed_walk_captures_at_least_every_survey_gap`), so entering an area nothing has
    looked at yet does not stop or reroute it either."""
    class TransitScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            for step in range(1, 17):
                metres = step / 2
                yield {
                    "position": [0.5 + metres, 0.0, 0.5],
                    "rotation": [0.0, 0.0, 0.0, 1.0],
                    "heading": 0.0,
                    "floor_index": 0,
                    "distance_m": metres,
                    "remaining_m": 8.0 - metres,
                    "elapsed_ms": step * 40,
                    "stopped_by": "arrived" if step == 16 else "",
                }

    grid = {
        "gw": 10, "gh": 1, "min_x": 0.0, "min_z": 0.0,
        "voxel_m": 1.0, "floor_y": 0.0, "blocked": [[False] * 10],
    }
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location="old", visited_rooms={"old"}, visit_order=["old"]),
        live=LiveState(
            floor_index=0, position=[0.5, 0.0, 0.5],
            rotation=[0.0, 0.0, 0.0, 1.0],
            openings={
                "old": [Frontier(id="old/1", position=[3.5, 0.0, 0.5])],
            },
        ),
    )
    state.live.evidence.floor_cells = {0: set(range(10))}
    monkeypatch.setattr(walker.session, "absorb", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(walker.session.world, "live_map_grids", lambda *_args: [grid])
    monkeypatch.setattr(
        walker.session, "area_at",
        lambda _state, _floor, position: "middle" if 3.5 <= position[0] < 4.0 else "old",
    )
    scene = TransitScene()
    walk = walker.Walk(state, scene, [8.5, 0.0, 0.5], [grid], sample_interval_ms=2000)
    samples = []
    while not walk.done:
        sample = walk.step()
        if sample is not None:
            samples.append(sample)

    assert walk.distance_m == 8.0
    assert walk.stopped_by == "arrived"
    assert samples[-1].terminal
    assert walk.crossings == ["middle", "old"]
    assert state.graph.traversed_edges == {("middle", "old")}
    assert state.live.openings["old"][0].walked
    assert state.live.openings["old"][0].leads_to == "middle"
    assert state.graph.steps == 0


class _CollisionScene(_Scene):
    """Each route collides after half a metre, until the routes in ``clear_after`` run out."""

    def __init__(self, clear_after: int) -> None:
        super().__init__()
        self.routes: list[dict] = []
        self.clear_after = clear_after

    def walk_route(self, position, _rotation, target, *_args, **kwargs):
        self.routes.append({"from": list(position), "points": kwargs.get("route_points")})
        blocked = len(self.routes) <= self.clear_after
        yield {
            "position": [position[0], 0.0, position[2] + 0.5],
            "rotation": [0.0, 0.0, 0.0, 1.0],
            "heading": 0.0,
            "floor_index": 0,
            "distance_m": 0.5,
            "remaining_m": 1.0 if blocked else 0.0,
            "elapsed_ms": 300,
            "stopped_by": "blocked" if blocked else "arrived",
            **({"contact": [position[0], 0.0, position[2] + 0.6]} if blocked else {}),
        }


def _collision_state() -> EpisodeState:
    return EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        graph=GraphState(location="region_1", visited_rooms={"region_1"}),
        live=LiveState(floor_index=0, position=[1.5, 0.0, 0.5], rotation=[0.0, 0.0, 0.0, 1.0]),
    )


_COLLISION_GRID = {
    "gw": 4, "gh": 4, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0,
    "blocked": [[False] * 4 for _ in range(4)],
}


def _run(walk: walker.Walk) -> None:
    while not walk.done:
        walk.step()


def test_a_blocked_walk_continues_along_a_fresh_route(monkeypatch) -> None:
    monkeypatch.setattr(walker.session, "record_contact", lambda *_args: 1)
    scene = _CollisionScene(clear_after=1)
    asked = []

    def replan():
        asked.append(True)
        return [[1.5, 0.0, 1.0], [2.5, 0.0, 1.0]], None

    walk = walker.Walk(_collision_state(), scene, [1.5, 0.0, 3.5], [_COLLISION_GRID],
                       replan=replan)
    _run(walk)

    assert asked == [True]
    assert walk.stopped_by == "arrived" and walk.reroutes == 1
    assert walk.distance_m == 1.0 and walk.elapsed_ms == 600
    assert walk.contacts_added == 0
    assert scene.routes[1] == {"from": [1.5, 0.0, 1.0],
                               "points": [[1.5, 0.0, 1.0], [2.5, 0.0, 1.0]]}


def test_a_walk_stops_at_a_collision_after_its_reroutes(monkeypatch) -> None:
    monkeypatch.setattr(walker.session, "record_contact", lambda *_args: 1)
    scene = _CollisionScene(clear_after=99)

    walk = walker.Walk(_collision_state(), scene, [1.5, 0.0, 3.5], [_COLLISION_GRID],
                       replan=lambda: ([[1.5, 0.0, 0.0], [1.5, 0.0, 3.5]], None))
    _run(walk)

    assert walk.stopped_by == "blocked"
    assert walk.reroutes == walker.MAX_REROUTES
    assert len(scene.routes) == walker.MAX_REROUTES + 1
    assert walk.contacts_added == 1


@pytest.mark.parametrize("contacts, fresh", [(0, True), (1, False)])
def test_a_collision_without_new_contact_or_route_ends_the_walk(
    monkeypatch, contacts: int, fresh: bool,
) -> None:
    monkeypatch.setattr(walker.session, "record_contact", lambda *_args: contacts)
    scene = _CollisionScene(clear_after=99)

    walk = walker.Walk(
        _collision_state(), scene, [1.5, 0.0, 3.5], [_COLLISION_GRID],
        replan=lambda: ([[1.5, 0.0, 0.0], [1.5, 0.0, 3.5]], None) if fresh else None,
    )
    _run(walk)

    assert walk.stopped_by == "blocked" and walk.reroutes == 0
    assert len(scene.routes) == 1


def test_a_surveyed_walk_admits_unseen_cells_on_a_route_over_surveyed_floor() -> None:
    class RecordingScene(_Scene):
        def walk_route(self, *_args, **_kwargs):
            self.allowed = _args[6]
            return iter(())

    grid = {
        "gw": 5, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0,
        "blocked": [[False] * 5],
    }
    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=1,
        graph=GraphState(location=""),
        live=LiveState(
            floor_index=0, position=[0.5, 0.0, 0.5], rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=SurveyEvidence(floor_cells={0: {0, 1, 2}}),
        ),
    )
    scene = RecordingScene()

    walker.Walk(state, scene, [2.5, 0.0, 0.5], [grid], surveyed_only=True,
                route_points=[[0.5, 0.0, 0.5], [1.5, 0.0, 0.5], [2.5, 0.0, 0.5]])

    assert {3, 4} <= scene.allowed


class _CaptureScene(_Scene):
    """Each route advances a metre a tick and collides on its third tick."""

    def __init__(self) -> None:
        super().__init__()
        self.routes: list[list[float]] = []

    def walk_route(self, position, _rotation, _target, *_args, **_kwargs):
        self.routes.append(list(position))
        for tick in (1, 2, 3):
            here = [position[0] + tick, 0.0, position[2]]
            yield {
                "position": here, "rotation": [0.0, 0.0, 0.0, 1.0], "heading": 0.0,
                "floor_index": 0, "distance_m": float(tick), "remaining_m": 10.0,
                "elapsed_ms": 40 * tick, "stopped_by": "blocked" if tick == 3 else "",
                **({"contact": [here[0] + 0.5, 0.0, here[2]]} if tick == 3 else {}),
            }


_CAPTURE_GRID = {
    "gw": 40, "gh": 2, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0, "floor_y": 0.0,
    "blocked": [[False] * 40 for _ in range(2)],
}


def _capture_walk(monkeypatch, row: int) -> tuple[walker.Walk, _CaptureScene]:
    """A walk whose every route capture shows a new wall three cells ahead in ``row``."""
    state = _collision_state()
    state.live.position = [0.5, 0.0, 0.5]

    def absorb(_episode_id, absorbing, capture, *_args, **_kwargs):
        cell = row * 40 + int(capture.position[0]) + 3
        absorbing.live.evidence.wall_cells.setdefault(0, set()).add(cell)

    monkeypatch.setattr(walker.session, "absorb", absorb)
    monkeypatch.setattr(walker.session, "record_contact", lambda *_args: 1)
    scene = _CaptureScene()
    walk = walker.Walk(
        state, scene, [39.5, 0.0, 0.5], [_CAPTURE_GRID],
        route_points=[[0.5, 0.0, 0.5], [39.5, 0.0, 0.5]],
        replan=lambda: ([list(state.live.position), [39.5, 0.0, 0.5]], None),
    )
    _run(walk)
    return walk, scene


def test_a_capture_showing_a_wall_on_the_route_replans_within_its_own_cap(monkeypatch) -> None:
    walk, scene = _capture_walk(monkeypatch, row=0)

    assert walk.capture_replans == walker.MAX_CAPTURE_REPLANS
    assert walk.reroutes == walker.MAX_REROUTES
    assert walk.stopped_by == "blocked"
    assert len(scene.routes) == 1 + walker.MAX_CAPTURE_REPLANS + walker.MAX_REROUTES
    assert scene.routes[1] == [1.5, 0.0, 0.5]


def test_a_capture_showing_a_wall_off_the_route_keeps_the_route(monkeypatch) -> None:
    walk, scene = _capture_walk(monkeypatch, row=1)

    assert walk.capture_replans == 0
    assert walk.reroutes == walker.MAX_REROUTES
    assert len(scene.routes) == 1 + walker.MAX_REROUTES


class _EarlyScene(_Scene):
    """A route advances a metre a tick for five ticks; a route to its own start only turns."""

    def __init__(self) -> None:
        super().__init__()
        self.turns: list[float] = []

    def walk_route(self, position, _rotation, target, *_args, final_heading=None, **_kwargs):
        if list(target) == list(position):
            self.turns.append(final_heading)
            yield {
                "position": list(position), "rotation": [0.0, 0.0, 0.0, 1.0],
                "heading": final_heading, "floor_index": 0, "distance_m": 0.0,
                "remaining_m": 0.0, "elapsed_ms": 40, "stopped_by": "arrived",
            }
            return
        for tick in range(1, 6):
            yield {
                "position": [position[0] + tick, 0.0, position[2]],
                "rotation": [0.0, 0.0, 0.0, 1.0], "heading": 0.0, "floor_index": 0,
                "distance_m": float(tick), "remaining_m": 5.0 - tick, "elapsed_ms": 40 * tick,
                "stopped_by": "arrived" if tick == 5 else "",
            }


def _early_walk(monkeypatch, outcome) -> tuple[walker.Walk, _EarlyScene, list[float]]:
    """A walk whose target check answers ``outcome`` from the second route capture on."""
    state = _collision_state()
    state.live.position = [0.5, 0.0, 0.5]
    monkeypatch.setattr(walker.session, "absorb", lambda *_args, **_kwargs: None)
    checked: list[float] = []

    def check():
        checked.append(state.live.position[0])
        return outcome if len(checked) >= 2 else None

    scene = _EarlyScene()
    walk = walker.Walk(
        state, scene, [5.5, 0.0, 0.5], [_CAPTURE_GRID],
        route_points=[[0.5, 0.0, 0.5], [5.5, 0.0, 0.5]], target_check=check,
    )
    _run(walk)
    return walk, scene, checked


def test_a_target_check_with_a_heading_turns_in_place_and_ends_the_walk(monkeypatch) -> None:
    walk, scene, checked = _early_walk(monkeypatch, ("target_reached", 1.0))

    assert walk.stopped_by == "target_reached"
    assert checked == [1.5, 2.5]
    assert scene.turns == [1.0]
    assert walk.distance_m == 2.0
    assert walk.pose["heading"] == 1.0


def test_a_target_check_without_a_heading_ends_the_walk_where_it_stands(monkeypatch) -> None:
    walk, scene, checked = _early_walk(monkeypatch, ("target_closed", None))

    assert walk.stopped_by == "target_closed"
    assert checked == [1.5, 2.5]
    assert scene.turns == []
    assert walk.pose["position"] == [2.5, 0.0, 0.5]


def test_reached_needs_the_success_radius_and_a_clear_line(monkeypatch) -> None:
    state = _collision_state()
    state.live.position = [0.5, 0.0, 0.5]
    near = LiveInstance(node_id="a", category="chair", pixels=1, position=[1.0, 0.0, 1.0])
    far = LiveInstance(node_id="b", category="chair", pixels=1, position=[3.5, 0.0, 0.5])
    state.live.instances = {"a": near, "b": far}
    sight = {"clear": True}
    monkeypatch.setattr(walker.queries, "in_sight", lambda *_args: sight["clear"])

    assert walker.reached(state, near)() == ("target_reached", pytest.approx(0.785, abs=0.01))
    assert walker.reached(state, far)() is None
    sight["clear"] = False
    assert walker.reached(state, near)() is None


def test_closed_waits_until_no_frontier_cell_borders_unsurveyed_space() -> None:
    state = _collision_state()
    state.live.evidence = SurveyEvidence(floor_cells={0: {0, 1, 4, 5}})
    check = walker.closed(state, _COLLISION_GRID, Frontier(id="region_1/1", cells=[1, 5]))

    assert check() is None
    state.live.evidence = SurveyEvidence(
        floor_cells={0: set(range(12))}, wall_cells={0: set(range(12, 16))},
    )
    assert check() == ("target_closed", None)


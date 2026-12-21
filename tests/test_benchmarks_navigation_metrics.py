"""Navigation metrics over a live episode's durable trajectory."""

from __future__ import annotations

import math

import pytest

from agent.benchmarks import metrics
from agent.actions import play_episode, stalls
from agent.state import (
    EpisodeState,
    GraphState,
    LiveInstance,
    LiveState,
    Mission,
    NodeRef,
    SearchGoal,
)


class StraightScene:
    """A pathfinder whose unobstructed ground route is one straight segment."""

    def path(self, start: list[float], goal: list[float]) -> dict:
        return {
            "found": True,
            "points": [list(start), list(goal)],
            "length_m": math.dist((start[0], start[2]), (goal[0], goal[2])),
        }

    def object_path(
        self,
        start: list[float],
        goal: list[float],
        _grids: list[dict],
        bounds: tuple[list[float], list[float]] | None = None,
    ) -> dict:
        low, high = bounds or (goal, goal)
        destination = [
            min(max(start[axis], low[axis]), high[axis])
            for axis in range(3)
        ]
        return self.path(start, destination)


def _target(position: list[float]) -> metrics.TargetGeometry:
    return position, (position, position)


@pytest.fixture(autouse=True)
def _live_grids(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(metrics.world, "live_map_grids", lambda *_args: [])


def _state(points: list[list[float]], metres: float) -> EpisodeState:
    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=LiveState(pose_history=points, position=points[-1]),
        graph=GraphState(location="area"),
    )
    state.graph.metres = metres
    return state


def _observe(
    state: EpisodeState,
    node_id: str,
    position: list[float],
    bounds: tuple[list[float], list[float]] = ([], []),
) -> None:
    state.live.instances[node_id] = LiveInstance(
        node_id=node_id, category="chair", position=position,
        aabb_min=bounds[0], aabb_max=bounds[1], pixels=1,
    )


def test_shortest_success_scores_one(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0], [10.0, 0.0, 0.0]], 10.0)
    _observe(state, "chair_1", [10.0, 0.0, 0.0])
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {"chair_1": _target([10.0, 0.0, 0.0])},
    )

    scored = metrics.score(state, StraightScene())

    assert scored.sr == scored.spl == scored.ndtw == 1.0
    assert scored.tl == scored.shortest_path_m == 10.0
    assert scored.goal_distance_m == 0.0


def test_spl_penalizes_a_long_successful_path(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 10.0],
            [10.0, 0.0, 10.0],
            [10.0, 0.0, 0.0],
        ],
        30.0,
    )
    _observe(state, "chair_1", [10.0, 0.0, 0.0])
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {"chair_1": _target([10.0, 0.0, 0.0])},
    )

    scored = metrics.score(state, StraightScene())

    assert scored.sr == 1.0
    assert scored.spl == pytest.approx(1 / 3, abs=1e-6)
    assert scored.ndtw == 0.0
    assert scored.tl == 30.0


def test_ndtw_scales_deviation_by_the_success_radius(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state([[0.0, 0.0, 0.0], [5.0, 0.0, 0.5], [10.0, 0.0, 0.0]], 10.05)
    _observe(state, "chair_1", [10.0, 0.0, 0.0])
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {"chair_1": _target([10.0, 0.0, 0.0])},
    )

    scored = metrics.score(state, StraightScene())

    assert scored.ndtw is not None and 0.5 < scored.ndtw < 1.0


def test_stopping_outside_three_metres_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], 5.0)
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {"chair_1": _target([10.0, 0.0, 0.0])},
    )

    scored = metrics.score(state, StraightScene())

    assert scored.sr == scored.spl == 0.0
    assert scored.goal_distance_m == 5.0
    assert scored.ndtw is not None and scored.ndtw < 1.0


def test_stopping_outside_one_metre_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state([[0.0, 0.0, 0.0], [8.0, 0.0, 0.0]], 8.0)
    _observe(state, "chair_1", [10.0, 0.0, 0.0])
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {"chair_1": _target([10.0, 0.0, 0.0])},
    )

    scored = metrics.score(state, StraightScene())

    assert scored.sr == scored.spl == 0.0
    assert scored.goal_distance_m == 2.0


def test_stop_near_an_unobserved_target_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state([[0.0, 0.0, 0.0], [9.5, 0.0, 0.0]], 9.5)
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {"chair_1": _target([10.0, 0.0, 0.0])},
    )

    assert metrics.score(state, StraightScene()).sr == 0.0

    _observe(state, "chair_1", [10.0, 0.0, 0.0])

    assert metrics.score(state, StraightScene()).sr == 1.0


def test_targetless_episode_keeps_only_trajectory_length(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], 2.0)
    monkeypatch.setattr(metrics, "target_geometries", lambda _state, _goal: {})

    scored = metrics.score(state, StraightScene())

    assert scored.tl == 2.0
    assert scored.sr is scored.spl is scored.ndtw is None


def test_object_target_uses_its_ground_truth_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state([[0.0, 0.0, 0.0]], 0.0)
    state.mission = Mission(
        instruction="find the chair",
        goal=SearchGoal(
            category="chair",
            targets=[
                NodeRef(
                    kind="object", node_id="chair_1", room="area", label="chair"
                )
            ],
        ),
    )
    monkeypatch.setattr(metrics.world, "room_ids", lambda *_args: ["region_1"])
    monkeypatch.setattr(
        metrics.world,
        "room_tree_nodes",
        lambda *_args: [
            {
                "id": "chair_1",
                "type": "object",
                "aabb_min": [2.0, 0.0, 4.0],
                "aabb_max": [4.0, 2.0, 8.0],
            }
        ],
    )

    assert metrics.target_geometries(state, state.mission.goal) == {
        "chair_1": ([3.0, 1.0, 6.0], ([2.0, 0.0, 4.0], [4.0, 2.0, 8.0]))
    }


def test_success_uses_nearest_point_on_observed_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state([[0.0, 0.0, 0.0], [7.5, 0.0, 0.0]], 7.5)
    _observe(state, "shelf_1", [12.0, 1.0, 0.0], ([8.0, 0.0, -1.0], [17.0, 2.0, 1.0]))
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {
            "shelf_1": (
                [12.0, 1.0, 0.0],
                ([7.0, 0.0, -1.0], [17.0, 2.0, 1.0]),
            )
        },
    )

    scored = metrics.score(state, StraightScene())

    assert scored.sr == 1.0
    assert scored.goal_distance_m == 0.0
    assert scored.shortest_path_m == 7.0


@pytest.mark.parametrize("answer_ids,mode,correct", [
    (["chair_1"], "any", True),
    (["chair_2"], "any", False),
    ([], "any", False),
    (["chair_1", "chair_2"], "any", False),
    (["chair_1"], "all", True),
    (["chair_1"], "closest", True),
])
def test_entity_answer_gates_all_three_scores(monkeypatch, answer_ids, mode, correct):
    state = _state([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], 10.0)
    _observe(state, "chair_1", [10.0, 0.0, 0.0])
    target = NodeRef(kind="object", node_id="chair_1", room="area", label="chair")
    state.mission = Mission(
        instruction="find the chair", goal=SearchGoal(mode=mode, category="chair", targets=[target]),
        answer=[target.model_copy(update={"node_id": node_id}) for node_id in answer_ids],
    )
    state = EpisodeState.from_json_text(state.to_json_text())
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {"chair_1": _target([10.0, 0.0, 0.0])},
    )
    scored = metrics.score(state, StraightScene())
    assert scored.sr == scored.spl == scored.ndtw == float(correct)
    assert scored.tl == scored.shortest_path_m == 10.0
    assert scored.goal_distance_m == 0.0


def test_any_goal_uses_the_closest_target_as_the_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], 10.0)
    near = NodeRef(kind="object", node_id="near", room="area", label="chair")
    answered = near.model_copy(update={"node_id": "answered"})
    state.mission = Mission(
        instruction="Could you find a chair?",
        goal=SearchGoal(category="chair", targets=[near, answered]),
        answer=[answered],
    )
    _observe(state, "answered", [10.0, 0.0, 0.0])
    monkeypatch.setattr(
        metrics,
        "target_geometries",
        lambda _state, _goal: {
            "near": _target([5.0, 0.0, 0.0]),
            "answered": _target([10.0, 0.0, 0.0]),
        },
    )

    scored = metrics.score(state, StraightScene())

    assert scored.sr == 1.0
    assert scored.spl == 0.5
    assert scored.ndtw is not None and scored.ndtw < 1.0
    assert scored.shortest_path_m == 5.0
    assert scored.goal_distance_m == 0.0



def test_any_one_target_answers_a_goal():
    one = NodeRef(kind="object", node_id="chair_1", room="area", label="chair")
    two = one.model_copy(update={"node_id": "chair_2"})
    mission = Mission(instruction="Could you find a chair?",
                      goal=SearchGoal(category="chair", targets=[one, two]))
    assert mission.answer_correct is False
    mission.answer.append(one)
    assert mission.answer_correct is True


@pytest.mark.parametrize(
    ("steps", "rounds", "success"),
    [(499, 200, 1.0), (500, 199, 0.0), (499, 201, 1.0)],
)
def test_finished_run_budget_gates_success(steps: int, rounds: int, success: float) -> None:
    state = _state([[0.0, 0.0, 0.0]], 0.0)
    state.graph.steps = steps
    state.model_tool_call_rounds = rounds
    assert metrics.budget_reached(state) is (success == 0.0)
    scored = metrics.within_budget(
        state, metrics.NavigationMetrics(sr=1.0, spl=1.0, ndtw=0.8, tl=2.0)
    )
    assert scored.sr == scored.spl == success
    assert scored.ndtw == 0.8
    assert scored.tl == 2.0


@pytest.mark.parametrize(("closed_by", "success"), [("model", 1.0), ("budget", 0.0), ("stall", 0.0)])
def test_only_the_players_own_stop_succeeds(closed_by: str, success: float) -> None:
    state = _state([[0.0, 0.0, 0.0]], 0.0)
    state.mission = Mission(instruction="find a chair", closed_by=closed_by)
    scored = metrics.within_budget(state, metrics.NavigationMetrics(sr=1.0, spl=1.0))
    assert scored.sr == scored.spl == success


def test_rounds_set_the_budget() -> None:
    state = _state([[0.0, 0.0, 0.0]], 0.0)
    state.max_tool_calls, state.model_tool_calls, state.model_tool_call_rounds = 40, 90, 12
    assert metrics.round_limit(state) == 40
    assert metrics.rounds_used(state) == 12
    assert not metrics.rounds_spent(state)
    state.model_tool_call_rounds = 40
    assert metrics.rounds_spent(state)
    state.max_tool_calls = None
    assert metrics.round_limit(state) == metrics.MAX_ROUNDS and not metrics.rounds_spent(state)
    state.model_tool_call_rounds = 10_000
    assert metrics.rounds_spent(state)
    state.max_tool_calls = 200
    assert metrics.round_limit(state) == 200 and metrics.rounds_spent(state)


def test_budget_stop_finishes_episode_without_an_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    state = _state([[0.0, 0.0, 0.0]], 0.0)
    state.graph.steps = metrics.MAX_STEPS
    finished: list[tuple[str, str, bool, str]] = []
    monkeypatch.setattr(
        stalls.engine, "finish",
        lambda episode_id, because, *, require_approach, closed_by: finished.append(
            (episode_id, because, require_approach, closed_by)
        ),
    )

    assert stalls.finish_on_budget("episode", state) is None
    assert finished == [("episode", "the episode budget", False, "budget")]


def test_an_unapproachable_instance_is_an_accepted_answer_but_not_a_target():
    reachable = NodeRef(kind="object", node_id="toilet_1", room="open", label="toilet")
    sealed = reachable.model_copy(update={"node_id": "toilet_2", "room": "sealed"})
    other = reachable.model_copy(update={"node_id": "sink_1"})

    def mission(*answer: NodeRef) -> Mission:
        return Mission(
            instruction="find a toilet",
            goal=SearchGoal(category="toilet", targets=[reachable], also_accepted=[sealed]),
            answer=list(answer),
        )

    assert mission(sealed).answer_correct is True
    assert mission(reachable).answer_correct is True
    assert mission(sealed, other).answer_correct is False

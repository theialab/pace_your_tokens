"""HM3D episodes: the reader, subtask scoring, and the subtask advance."""

from __future__ import annotations

import gzip
import json
import math
from pathlib import Path

import a11
import pytest
from a11 import status as a11_status
from a11.sdk import llm

from agent.episode import text_map
from agent.records import replay
from agent.records import store
from agent.actions import turn
from agent import types
from agent.runs import planning
from agent.episode import goals, steps
from agent.benchmarks import chains, hm3d, metrics
from agent.state import (
    BenchmarkEpisode, chain_instruction, EpisodeState, GraphState, LiveState, Mission, NavigationMetrics, SearchGoal, Subtask,
    SubtaskStart,
)

HOUSE = "00001-fakehouse"


class LineScene:
    """Geodesic distance as horizontal straight-line distance."""

    def snap(self, point: list[float]) -> list[float]:
        return list(point)

    def goal_distance(self, start: list[float], goals: list[list[float]]) -> float:
        return min(math.dist((start[0], start[2]), (goal[0], goal[2])) for goal in goals)


def _goal(object_id: str, view_point: list[float]) -> dict:
    return {
        "object_category": object_id.rsplit("_", 1)[0],
        "object_id": object_id,
        "view_points": [{"agent_state": {"position": view_point}}],
    }


def _episode(
    category: str, y: float = 0.0, children: list[str] | None = None, x: float = 0.0,
) -> dict:
    return {
        "start_position": [x, y, 0.0],
        "start_rotation": [0.0, 0.0, 0.0, 1.0],
        "object_category": category,
        "children_object_categories": children or [],
    }


@pytest.fixture()
def dataset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    content = tmp_path / "val_unseen" / "content"
    content.mkdir(parents=True)
    scene = HOUSE.split("-", 1)[1]
    episodes = [
        _episode("lamp table", children=["side table"]),
        _episode("armchair"),
        *(_episode(category) for category in ("bed", "sink", "lamp table", "armchair")),
        *(_episode("bed", y=3.0) for _ in range(6)),
        *(_episode("sink", x=20.0) for _ in range(6)),
    ]
    goals = {
        f"{scene}.basis.glb_lamp table": [_goal("lamp table_274", [4.0, 0.0, 0.0])],
        f"{scene}.basis.glb_side table": [_goal("side table_12", [0.0, 0.0, 6.0])],
        f"{scene}.basis.glb_armchair": [_goal("armchair_290", [8.0, 0.0, 0.0])],
        f"{scene}.basis.glb_bed": [_goal("bed_7", [0.0, 3.0, 2.0])],
    }
    with gzip.open(content / f"{scene}.json.gz", "wt", encoding="utf-8") as handle:
        json.dump({"episodes": episodes, "goals_by_category": goals}, handle)
    monkeypatch.setattr(hm3d, "ROOT", tmp_path)
    hm3d.scene_file.cache_clear()
    yield tmp_path
    hm3d.scene_file.cache_clear()


def _state(subtasks: list[Subtask], end: list[float], metres: float) -> EpisodeState:
    state = EpisodeState(
        dataset="HM3D-Live",
        house=HOUSE,
        seed=1,
        benchmark_episode=BenchmarkEpisode(split="val_unseen", index=0),
        subtasks=subtasks,
        mission=subtasks[0].mission.model_copy(deep=True),
        live=LiveState(
            pose_history=[[0.0, 0.0, 0.0], end], position=end, perception="no detector",
        ),
        graph=GraphState(location=""),
    )
    state.graph.metres = metres
    return state


def _subtasks() -> list[Subtask]:
    return [
        Subtask(episode=0, mission=Mission(instruction="find a lamp table"), start=SubtaskStart()),
        Subtask(episode=1, mission=Mission(instruction="find an armchair")),
    ]


def test_the_reader_keeps_an_episodes_child_categories(dataset: Path) -> None:
    raw = hm3d.episode("val_unseen", HOUSE, 0)

    assert hm3d.scene_hashes("val_unseen") == {"fakehouse"}
    assert [goal["object_id"] for goal in hm3d.goals("val_unseen", HOUSE, raw)] == [
        "lamp table_274", "side table_12",
    ]
    assert [goals.instruction(category) for category in ("lamp table", "armchair")] == [
        "Could you find a lamp table?", "Could you find an armchair?",
    ]


def test_an_episode_plays_its_own_position(dataset: Path) -> None:
    episodes = hm3d.scene_file("val_unseen", HOUSE)["episodes"]
    last = BenchmarkEpisode(split="val_unseen", index=len(episodes) - 1)

    assert chains.positions(last, HOUSE) == [last.index]
    assert chains.start_pose(last, HOUSE, [last.index])[0] == episodes[-1]["start_position"]
    assert "benchmark" not in last.model_dump()
    with pytest.raises(a11_status.StatusException):
        chains.positions(BenchmarkEpisode(split="val_unseen", index=len(episodes)), HOUSE)


def test_an_hm3d_split_plays_the_episodes_its_released_set_lists(
    dataset: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    scene = HOUSE.split("-", 1)[1]
    monkeypatch.setattr(hm3d, "mtu3d_episodes", lambda _split: {scene: [3, 1, 7], "other": [0]})
    monkeypatch.setattr(planning, "_houses", lambda: [("HM3D-Live", HOUSE)])
    planning._scene_size.cache_clear()

    assert planning._sweep_indices("hm3d_val_unseen", HOUSE) == [3, 1, 7]
    assert planning._scenes("hm3d_val_unseen", [("HM3D-Live", HOUSE)]) == {
        scene: ("HM3D-Live", HOUSE)
    }
    assert planning.houses_with_episodes("hm3d_val_unseen") == {}
    planning._scene_size.cache_clear()


def test_every_hm3d_split_lists_one_hundred_twenty_episodes() -> None:
    for split in ("val_seen", "val_seen_synonyms", "val_unseen"):
        listed = hm3d.mtu3d_episodes(split)

        assert sum(len(positions) for positions in listed.values()) == 120
    assert {types.BENCHMARK_SPLITS[name][1] for name in types.BENCHMARK_SPLITS
            if name.startswith("hm3d_")} == {"val_seen", "val_seen_synonyms", "val_unseen"}


def test_goal_ids_resolve_through_the_semantic_id_table() -> None:
    goals = [_goal("lamp table_274", [0.0, 0.0, 0.0]), _goal("side table_12", [0.0, 0.0, 0.0])]

    assert chains.goal_node_ids({274: "obj_3_274", 5: "obj_0_5"}, goals) == {"obj_3_274"}


def test_a_subtask_scores_from_its_own_start(dataset: Path) -> None:
    state = _state(_subtasks(), [8.0, 0.0, 0.0], metres=10.0)
    state.live.pose_history = [[0.0, 0.0, 0.0], [4.0, 0.0, 0.0], [8.0, 0.0, 0.0]]
    second = state.subtasks[1]
    second.start = SubtaskStart(trail=2, metres=4.0)
    second.end = SubtaskStart(trail=3, metres=10.0, actions=40)

    scored = chains.score(state, LineScene(), second, NavigationMetrics())

    assert scored.sr == 1.0
    assert scored.tl == 6.0
    assert scored.shortest_path_m == 4.0
    assert scored.spl == pytest.approx(4.0 / 6.0, abs=1e-6)


def test_both_scores_need_the_players_stop(dataset: Path) -> None:
    state = _state(_subtasks(), [3.86, 0.0, 0.0], metres=3.86)
    first = state.subtasks[0]
    first.end = SubtaskStart(trail=2, metres=3.86)

    for closed_by, sr in (("model", 1.0), ("budget", 0.0), ("stall", 0.0)):
        first.mission.closed_by = closed_by
        first.navigation_metrics = chains.score(state, LineScene(), first, NavigationMetrics())
        assert first.navigation_metrics.sr == sr
        assert store.subtask_score(state, first, []).sr_1m == sr


def test_a_stop_beyond_the_success_distance_fails(dataset: Path) -> None:
    state = _state(_subtasks(), [3.7, 0.0, 0.0], metres=3.7)
    state.subtasks[0].end = SubtaskStart(trail=2, metres=3.7)

    scored = chains.score(state, LineScene(), state.subtasks[0], NavigationMetrics())

    assert scored.sr == scored.spl == 0.0
    assert scored.goal_distance_m == pytest.approx(0.3)


def test_a_subtask_bills_every_reply_however_many_calls_it_carries(dataset: Path) -> None:
    def reply(calls: int, output: int) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.ASSISTANT, content=[a11.to_chunk("x")],
            action_calls=[a11.ActionMessage(id=f"c{i}", name="move") for i in range(calls)],
            usage_metadata=llm.UsageMetadata(input_tokens=100, output_tokens=output),
        )

    state = _state(_subtasks(), [3.7, 0.0, 0.0], metres=3.7)
    first = state.subtasks[0]
    first.start = SubtaskStart(interactions=0)
    first.end = SubtaskStart(trail=2, metres=3.7, interactions=3)

    scored = store.subtask_score(state, first, [reply(2, 300), reply(150, 131072), reply(1, 200)])

    assert scored.tool_calls == 153
    assert scored.usage is not None and scored.usage.output_tokens == 131572


def test_a_stop_rescores_at_the_reported_distance(dataset: Path) -> None:
    state = _state(_subtasks(), [3.7, 0.0, 0.0], metres=3.7)
    first = state.subtasks[0]
    first.end = SubtaskStart(trail=2, metres=3.7)
    first.navigation_metrics = chains.score(state, LineScene(), first, NavigationMetrics())

    scored = store.subtask_score(state, first, [])

    assert scored.sr == 0.0
    assert scored.sr_1m == 1.0
    shortest = first.navigation_metrics.shortest_path_m
    assert scored.spl_1m == pytest.approx(shortest / max(shortest, 3.7), abs=1e-6)


def test_a_stop_within_the_success_distance_succeeds(dataset: Path) -> None:
    state = _state(_subtasks(), [3.86, 0.0, 0.0], metres=3.86)
    state.subtasks[0].end = SubtaskStart(trail=2, metres=3.86)

    scored = chains.score(state, LineScene(), state.subtasks[0], NavigationMetrics())

    assert scored.goal_distance_m == pytest.approx(0.14)
    assert scored.sr == 1.0


def _no_ground_truth(*_args, **_kwargs):
    raise AssertionError("a subtask closed by finish read ground truth")


def test_finish_closes_a_subtask_on_counters_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    for module, name in ((hm3d, "episode"), (hm3d, "goals"), (metrics, "score"),
                         (metrics, "target_geometries")):
        monkeypatch.setattr(module, name, _no_ground_truth)
    state = _state(_subtasks(), [4.0, 0.0, 0.0], metres=4.0)
    state.graph.spend("walk", "walked", steps=1)

    following = steps._close_subtask(state)
    assert following == 1
    steps._open_subtask(state, following)

    assert state.subtasks[0].navigation_metrics is None
    assert state.navigation_metrics is None
    assert state.subtasks[0].end == SubtaskStart(
        log=1, trail=2, steps=1, metres=4.0, actions=metrics.actions_taken(state),
    )
    assert state.subtasks[1].start == SubtaskStart(
        log=1, trail=2, steps=1, metres=4.0, actions=metrics.actions_taken(state) + 1,
    )
    assert state.active_subtask == 1
    assert state.mission.instruction == "find an armchair"
    assert EpisodeState.from_json_text(state.to_json_text()).to_dict() == state.to_dict()


def test_a_finished_episode_scores_every_closed_subtask(
    dataset: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(metrics, "score", lambda *_args: NavigationMetrics())
    state = _state(_subtasks(), [4.0, 0.0, 0.0], metres=4.0)
    steps._open_subtask(state, steps._close_subtask(state))
    assert steps._close_subtask(state) is None

    chains.score_episode(state, LineScene())

    assert [one.navigation_metrics.sr for one in state.subtasks] == [1.0, 0.0]
    assert state.subtasks[1].navigation_metrics.robot_actions == 1
    assert state.navigation_metrics.sr == 0.5


def test_the_action_limit_runs_from_the_active_subtask(monkeypatch) -> None:
    state = _state(_subtasks(), [4.0, 0.0, 0.0], metres=4.0)
    # 4 m is 16 forward actions, spent by the first subtask.
    monkeypatch.setattr(metrics, "MAX_ACTIONS", 16)
    with pytest.raises(a11_status.StatusException, match="the task's robot actions are spent"):
        metrics.require_actions_left(state)

    steps._open_subtask(state, steps._close_subtask(state))

    assert metrics.actions_in_task(state) == 0
    metrics.require_actions_left(state)


def test_a_subtask_over_its_own_action_limit_fails(dataset: Path, monkeypatch) -> None:
    state = _state(_subtasks(), [4.0, 0.0, 0.0], metres=4.0)
    monkeypatch.setattr(metrics, "MAX_ACTIONS", 16)
    state.subtasks[0].end = SubtaskStart(trail=2, metres=4.0, actions=16)

    scored = chains.score(state, LineScene(), state.subtasks[0], NavigationMetrics())

    assert scored.robot_actions == 17
    assert scored.sr == scored.spl == 0.0


def test_a_subtask_over_its_step_limit_fails(
    dataset: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _state(_subtasks(), [4.0, 0.0, 0.0], metres=4.0)
    state.subtasks[0].end = SubtaskStart(trail=2, metres=4.0, steps=metrics.MAX_STEPS)

    scored = chains.score(state, LineScene(), state.subtasks[0], NavigationMetrics())

    assert scored.sr == scored.spl == 0.0
    assert metrics.within_budget(state, NavigationMetrics(sr=1.0)).sr == 1.0


def test_the_task_line_numbers_tasks_on_the_start_floor() -> None:
    subtasks = [
        Subtask(episode=2, mission=Mission(instruction="find a bed"), skipped="other_floor"),
        *_subtasks(),
    ]
    state = _state(subtasks, [0.0, 0.0, 0.0], metres=0.0)
    state.active_subtask = 2
    state.mission = subtasks[2].mission.model_copy(deep=True)

    assert text_map.task_line(state) == "find an armchair (task 2)"


def test_steps_and_rounds_run_from_the_active_subtask() -> None:
    state = _state(_subtasks(), [0.0, 0.0, 0.0], metres=0.0)
    state.graph.steps, state.model_tool_call_rounds = metrics.MAX_STEPS + 3, 12
    assert metrics.budget_reached(state)
    assert metrics.rounds_used(state) == 12

    state.subtasks[0].start = SubtaskStart(steps=4, rounds=10)
    state.max_tool_calls = 12
    assert not metrics.budget_reached(state)
    assert metrics.rounds_used(state) == 12 and metrics.rounds_in_task(state) == 2
    assert not metrics.rounds_spent(state)
    state.model_tool_call_rounds = 22
    assert metrics.rounds_spent(state)


def test_the_replay_video_plays_the_chain_as_one_run(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("imageio_ffmpeg")
    from agent.mapping import replay_video

    monkeypatch.setattr(replay_video.visual_memory, "deltas", lambda _where: [])
    subtasks = [
        Subtask(episode=2, mission=Mission(instruction="find a bed"), skipped="other_floor"),
        *_subtasks(),
    ]
    subtasks[1].navigation_metrics = NavigationMetrics(sr=1.0, spl=1.0)
    subtasks[2].navigation_metrics = NavigationMetrics(sr=0.0, spl=0.0)
    state = _state(subtasks, [8.0, 0.0, 0.0], metres=8.0)
    tape = replay.Replay(episode_id="episode", dataset="HM3D-Live", house=HOUSE, seed=1, steps=[
        replay.ReplayStep(step=0, location="", pose=[0.0, 0.0, 0.0], poses=[[0.0, 0.0, 0.0]],
                          subtask=1),
        replay.ReplayStep(step=1, location="", action="walk", pose=[4.0, 0.0, 0.0],
                          poses=[[4.0, 0.0, 0.0]], subtask=1),
        replay.ReplayStep(step=2, location="", action="finish", pose=[4.0, 0.0, 0.0], subtask=1),
        replay.ReplayStep(step=3, location="", action="walk", pose=[8.0, 0.0, 0.0],
                          poses=[[8.0, 0.0, 0.0]], subtask=2),
    ])

    shots = replay_video.shots(state, tape, frame_ms=None)
    captions = [shot.caption for shot in shots]

    assert captions[:2] == [
        "- · find a bed  skipped: goal on another floor", "1/2 · find a lamp table  begins",
    ]
    assert "2/2 · find an armchair  begins" in captions
    assert captions[-1] == "2/2 · find an armchair  step 3/3  walk"
    assert shots[-1].colours == ["#ff6a5233"] * 2 + ["#ff6a52d9"]
    assert shots[-1].stops == (((4.0, 0.0, 0.0), 1, True),)



def test_a_replay_step_belongs_to_the_subtask_its_log_position_falls_in() -> None:
    subtasks = _subtasks()
    subtasks[1].start = SubtaskStart(log=3)
    state = _state(subtasks, [0.0, 0.0, 0.0], metres=0.0)

    # Log entry 2 is the finish closing subtask 0; entry 3 opens subtask 1.
    assert [replay._subtask_at(state, position) for position in range(5)] == [0, 0, 0, 1, 1]


def test_a_chain_reads_as_its_start_floor_tasks_in_order() -> None:
    subtasks = [
        *_subtasks(),
        Subtask(episode=2, mission=Mission(instruction="find a bed"), skipped="other_floor"),
        Subtask(episode=3, mission=Mission(instruction="find a sink")),
    ]

    assert chain_instruction(subtasks) == (
        "find a lamp table → find an armchair → find a sink"
    )


def test_each_subtask_scores_ndtw_against_its_own_goal(
    dataset: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    ndtw_by_goal = {"lamp table": 0.8, "armchair": 0.4}

    def score(_state, _scene, _start, _end, goal):
        return NavigationMetrics(ndtw=ndtw_by_goal[goal.category])

    monkeypatch.setattr(metrics, "score", score)
    subtasks = _subtasks()
    for subtask, category in zip(subtasks, ndtw_by_goal, strict=True):
        subtask.mission.goal = SearchGoal(category=category, targets=[])
    state = _state(subtasks, [4.0, 0.0, 0.0], metres=4.0)
    steps._open_subtask(state, steps._close_subtask(state))
    steps._close_subtask(state)

    chains.score_episode(state, LineScene())

    assert [one.navigation_metrics.ndtw for one in state.subtasks] == [0.8, 0.4]
    assert state.navigation_metrics.ndtw == pytest.approx(0.6)


def test_each_subtask_spends_its_own_conversation_and_rounds() -> None:
    def reply(calls: int, output_tokens: int) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.ASSISTANT,
            action_calls=[a11.ActionMessage(id=f"c{index}", name="look") for index in range(calls)],
            usage_metadata=llm.UsageMetadata(input_tokens=10, output_tokens=output_tokens),
        )

    state = _state(_subtasks(), [0.0, 0.0, 0.0], metres=0.0)
    state.model_tool_call_rounds = 9
    state.active_subtask = 1
    state.subtasks[0].start = SubtaskStart(interactions=0)
    state.subtasks[0].end = SubtaskStart(rounds=3, actions=4, interactions=2)
    state.subtasks[1].start = SubtaskStart(rounds=3, actions=5, interactions=2)
    interactions = [llm.Interaction(role=llm.Role.USER), reply(2, 5), reply(1, 7)]

    first, second = (
        store.subtask_score(state, subtask, interactions) for subtask in state.subtasks
    )

    assert (first.actions, first.rounds, first.tool_calls) == (5, 3, 2)
    assert first.usage == store.TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15)
    assert (second.actions, second.rounds, second.tool_calls) == (None, 6, 1)
    assert second.usage == store.TokenUsage(input_tokens=10, output_tokens=7, total_tokens=17)


def test_a_summary_counts_toward_its_subtask_and_the_parts_sum_to_the_episode() -> None:
    def reply(output_tokens: int, summary: bool = False) -> llm.Interaction:
        interaction = llm.Interaction(
            role=llm.Role.ASSISTANT,
            action_calls=[] if summary else [a11.ActionMessage(id="c", name="move")],
            usage_metadata=llm.UsageMetadata(input_tokens=100, output_tokens=output_tokens),
        )
        return turn.tagged(interaction, turn.SUMMARY_EXCHANGE) if summary else interaction

    state = _state(_subtasks(), [0.0, 0.0, 0.0], metres=0.0)
    state.active_subtask = 1
    state.subtasks[0].start = SubtaskStart(interactions=0)
    state.subtasks[0].end = SubtaskStart(rounds=2, actions=4, interactions=5)
    state.subtasks[1].start = SubtaskStart(rounds=2, actions=5, interactions=5)
    interactions = [
        llm.Interaction(role=llm.Role.USER), reply(5),
        turn.summary_request(), reply(40, summary=True), turn.summary_turn("searched", 1),
        llm.Interaction(role=llm.Role.USER), reply(7),
    ]

    first, second = (
        store.subtask_score(state, subtask, interactions) for subtask in state.subtasks
    )

    assert first.usage.output_tokens == 45 and first.tool_calls == 1
    assert second.usage.output_tokens == 7
    assert store.sum_usage([first.usage, second.usage]) == store.total_usage_of(interactions)

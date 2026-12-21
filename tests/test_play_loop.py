"""The controller loop: a conversation per subtask opened by a task note, one
conversation per episode, per-task budgets, and summaries."""

from __future__ import annotations

from types import SimpleNamespace

import a11
import pytest
from a11.sdk import llm

from agent import engine, types
from agent.episode import text_map
from agent.mapping import nav
from agent.records import repository
from agent.records import store
from agent.sim import world
from agent import state as models
from agent.actions import play_episode, play_episode_schema, turn
from agent.benchmarks import metrics
from agent.episode import points, steps
from agent.mapping import visual_memory
from agent.records.repository import EpisodeRepository


class Node:
    """An output port that keeps what it is given."""

    def __init__(self) -> None:
        self.values: list[object] = []

    async def put(self, value: object) -> None:
        self.values.append(value)

    async def finalize(self, value: object = None) -> None:
        if value is not None:
            self.values.append(value)


class Action:
    """The parts of an `a11.Action` the loop reads."""

    def __init__(self) -> None:
        self.ports = {name: Node() for name in ("text", "thoughts", "summary")}

    def __getitem__(self, name: str) -> Node:
        return self.ports[name]

    async def logf(self, *_args: object, **_kwargs: object) -> None:
        return None

    async def log(self, *_args: object, **_kwargs: object) -> None:
        return None


#: What the faked model writes when a subtask closes.
NOTE = "searched the room; the north corner is a dead end"


def _reply(text: str, tags: dict[str, bytes] | None = None) -> llm.Interaction:
    """An assistant reply saying ``text`` and reporting 100 input and 10 output tokens."""
    return llm.Interaction(
        role=llm.Role.ASSISTANT,
        content=[a11.to_chunk({"role": "assistant", "content": [{"type": "text", "text": text}]})],
        usage_metadata=llm.UsageMetadata(input_tokens=100, output_tokens=10),
        backend_specific_metadata=dict(tags or {}),
    )


async def _tool_free(_action, _session, _provider, history, request) -> turn.TurnResult:
    """`play_episode._tool_free` with the faked model: chains ``request`` and one reply
    carrying its tags."""
    turn.chain(history, request)
    tags = {key: value for key, value in request.backend_specific_metadata.items()
            if key in (turn.SUMMARY_EXCHANGE, turn.TASK_NOTE)}
    reply = _reply(NOTE, tags)
    turn.chain(history, reply)
    return turn.TurnResult(text=NOTE, interactions=[reply])


def _instance(node_id: str, category: str, cells: list[int]) -> models.LiveInstance:
    return models.LiveInstance(
        node_id=node_id, category=category, room="room", pixels=1, evidence_cells={0: cells},
        aabb_min=[0.0, 0.0, 0.0], aabb_max=[1.0, 1.0, 1.0],
    )


@pytest.fixture
def chain(monkeypatch, tmp_path):
    """A two-task chain on a 7 by 5 m floor holding two chairs and a sofa, the second task an
    image task."""
    grid = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)
    cells = sorted(range(35))
    first = models.Mission(instruction="Can you find the chair?")
    second = models.Mission(instruction="Can you find the bed?")
    state = models.EpisodeState(
        dataset="HM3D-Live", house="chain", seed=1, mission=first.model_copy(deep=True),
        graph=models.GraphState(location="room", visited_rooms={"room"}, visit_order=["room"]),
        subtasks=[
            models.Subtask(episode=0, mission=first, start=models.SubtaskStart()),
            models.Subtask(episode=1, task="image", mission=second),
        ],
        live=models.LiveState(
            floor_index=0, position=[1.5, 0.0, 2.5], rotation=[0.0, 0.0, 0.0, 1.0],
            perception="detector",
            evidence=models.SurveyEvidence(floor_cells={0: set(cells)}),
            areas={0: [models.LiveArea(id="room", core=[15], cells=cells)]},
            instances={
                "chair_a": _instance("chair_a", "chair", [8]),
                "chair_b": _instance("chair_b", "chair", [26]),
                "sofa": _instance("sofa", "sofa", [17, 18]),
            },
        ),
    )
    monkeypatch.setattr(world, "house_index", lambda *_: {
        "live": True, "rooms": {}, "nodes": {}, "edges": [], "live_map_grids": [grid],
    })
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create("chain", state)
    state.subtasks[1].goal_image = visual_memory.keep_goal_image(
        engine.episode_dir("chain"), 1, b"\xff\xd8bed",
    )
    episodes.update("chain", lambda saved: setattr(saved, "subtasks", state.subtasks))
    monkeypatch.setattr(steps.chains, "score_episode", lambda *_: None)
    monkeypatch.setattr("agent.sim.session.scene_for", lambda *_args: None)
    monkeypatch.setattr(play_episode.provider_headers, "header", lambda *_: "fake")
    monkeypatch.setattr(play_episode.llm_router, "load_provider", lambda _name: None)
    monkeypatch.setattr(play_episode, "_tool_free", _tool_free)
    return state


def _session(episode_id: str, recorded: list[llm.Interaction] | None = None) -> SimpleNamespace:
    async def record(history: list[llm.Interaction]) -> None:
        if recorded is not None:
            recorded[:] = history

    async def conversation(_episode_id: str) -> list[llm.Interaction]:
        return []

    return SimpleNamespace(
        episode_id=episode_id, offered=[], taking=None, tool_definitions=lambda _names: [],
        allowed_actions=lambda _names: "", record=record,
        store=SimpleNamespace(conversation=conversation),
    )


def _opening(report: str):
    """An opening-turn move that reports ``report``."""
    async def opening() -> str:
        return report

    return opening


def _player(script, fed: list[list[llm.Interaction]] | None = None):
    """A `play_episode._round` that chains the question, replies once, and runs
    ``script(round number, question)``; ``fed`` collects what each pass feeds the provider."""
    asked: list[llm.Interaction] = []

    async def fake_round(_action, session, _provider, _definitions, history, question,
                         *_rest, **_options) -> turn.TurnResult:
        if fed is not None:
            fed.append(turn.provider_context([*history, question]))
        turn.chain(history, question)
        asked.append(question)
        reply = _reply("x" * 200)
        turn.chain(history, reply)
        called = script(len(asked), question, session.episode_id)
        return turn.TurnResult(interactions=[reply], called=called)

    return fake_round, asked


def _text(interaction: llm.Interaction) -> str:
    return a11.from_chunk(interaction.content[0])["content"][0]["text"]


def _images(fed: llm.Interaction) -> list[str]:
    return [block["mime_type"] for block in a11.from_chunk(fed.content[0])["content"]
            if block.get("type") == "image"]


async def test_an_episode_conversation_plays_a_chain_in_one_conversation(
    chain, monkeypatch,
) -> None:
    async def no_task_note(*_args) -> None:
        raise AssertionError("one conversation asks for no task note")

    def script(number: int, _question, episode_id: str) -> list[str]:
        if number == 4:
            engine.finish(episode_id, "the bed", require_approach=False)
            return ["finish"]
        return ["recall"]

    fake_round, asked = _player(script)
    monkeypatch.setattr(play_episode, "_round", fake_round)
    monkeypatch.setattr(play_episode, "_tool_free", no_task_note)
    engine.set_round_limit("chain", 2)
    engine.set_settings("chain", types.AgentSettings(conversation="episode"))

    await play_episode._play(
        Action(), _session("chain"), _opening(""), play_episode_schema.PlayRequest(episode_id="chain"),
    )

    state = engine.load_state("chain")
    assert state.finished
    first, second = state.subtasks
    # Two rounds spent the first task's limit; the controller closed it where the body stood.
    assert first.mission.closed_by == "budget" and second.mission.closed_by == "model"
    assert (first.end.rounds, second.start.rounds, second.end.rounds) == (2, 2, 4)
    texts = [_text(question) for question in asked]
    assert texts[0].startswith("task: Can you find the chair? (task 1)\n\n@")
    assert "task:" not in texts[1]
    assert texts[2].startswith("task: Can you find the bed? (task 2)\n\n@")
    assert "budget" not in texts[2]
    assert asked[0].system_instructions and not asked[2].system_instructions
    # One conversation: the second task's turn follows the first task's rounds.
    assert asked[2].previous_interaction_id not in ("", asked[1].id)
    assert first.end.interactions == second.start.interactions == 4
    assert first.task_note is None

    history = [*asked[:3]]
    fed = turn.provider_context(history)
    # The map stands still from the first turn on, so the feed keeps that turn's map, and
    # the later turns, the second task's included, send none again.
    assert len(fed) == 3 and _images(fed[0]) == ["image/png"]
    assert _images(fed[1]) == [] and _images(fed[2]) == ["image/jpeg"]
    assert play_episode.MAP_UNCHANGED_LINE in texts[1] and play_episode.MAP_UNCHANGED_LINE in texts[2]


async def test_spent_actions_ask_for_finish_then_close_the_task(chain, monkeypatch) -> None:
    def script(number: int, question, episode_id: str) -> list[str]:
        if number == 1:
            monkeypatch.setattr(metrics, "MAX_ACTIONS", 1)
            repository.episodes.update(
                episode_id, lambda saved: setattr(saved.graph, "metres", 1.0),
            )
        return ["move"]

    fake_round, asked = _player(script)
    monkeypatch.setattr(play_episode, "_round", fake_round)

    await play_episode._play(
        Action(), _session("chain"), _opening(""), play_episode_schema.PlayRequest(episode_id="chain"),
    )

    state = engine.load_state("chain")
    first = state.subtasks[0]
    assert first.mission.closed_by == "budget" and first.end.rounds == 2
    assert "request: The task's robot actions are spent: call `finish`" in _text(asked[1])


async def test_finish_is_asked_once_only_the_stop_is_left(chain, monkeypatch) -> None:
    def script(number: int, question, episode_id: str) -> list[str]:
        if number == 1:
            repository.episodes.update(
                episode_id, lambda saved: setattr(saved.graph, "metres", 1.0),
            )
            taken = metrics.actions_in_task(engine.load_state(episode_id))
            monkeypatch.setattr(metrics, "MAX_ACTIONS", taken + 1)
        return ["move"]

    fake_round, asked = _player(script)
    monkeypatch.setattr(play_episode, "_round", fake_round)

    await play_episode._play(
        Action(), _session("chain"), _opening(""), play_episode_schema.PlayRequest(episode_id="chain"),
    )

    assert "request: The task's robot actions are spent: call `finish`" in _text(asked[1])
    assert engine.load_state("chain").subtasks[0].mission.closed_by == "budget"


async def test_a_long_conversation_compacts_between_rounds(chain, monkeypatch) -> None:
    compacted: list[int] = []

    def script(number: int, _question, episode_id: str) -> list[str]:
        if number == 8:
            engine.finish(episode_id, "giving up", require_approach=False)
            engine.finish(episode_id, "giving up", require_approach=False)
            return ["finish"]
        return ["recall"]

    async def fake_write_summary(
        _action, _session, _provider, _model, history, point,
    ) -> tuple[int, int]:
        compacted.append(point)
        turn.chain(history, turn.summary_turn("searched the room", point))
        return 4, 100

    fake_round, asked = _player(script)
    monkeypatch.setattr(play_episode, "_round", fake_round)
    monkeypatch.setattr(play_episode, "_write_summary", fake_write_summary)
    monkeypatch.setattr(turn, "summary_at", lambda _model: 1)

    await play_episode._play(
        Action(), _session("chain"), _opening(""), play_episode_schema.PlayRequest(episode_id="chain"),
    )

    # The first summary waits for more round turns than are kept, and each later one
    # keeps from a later round turn.
    assert compacted and compacted == sorted(set(compacted))
    assert len(asked) == 8
    contexts = models.EpisodeState.from_json_text(
        engine.load_state("chain").to_json_text()).contexts
    assert [context.round for context in contexts] == list(range(1, 9))
    assert all(context.tokens > 0 and not context.reported for context in contexts)
    assert sum(context.compacted for context in contexts) == len(compacted)
    assert {(context.summary_tokens, context.after) for context in contexts
            if context.compacted} == {(4, 100)}


async def test_agent_graph_plays_through_the_shared_loop(chain, monkeypatch) -> None:
    method, images = "agent-graph", ["image/png"]
    def script(number: int, _question, episode_id: str) -> list[str]:
        if number == 2:
            engine.finish(episode_id, "the chair", require_approach=False)
            engine.finish(episode_id, "the bed", require_approach=False)
            return ["finish"]
        return ["move"]

    fake_round, asked = _player(script)
    monkeypatch.setattr(play_episode, "_round", fake_round)
    monkeypatch.setattr(play_episode.visual_memory, "latest_frame", lambda *_: b"\xff\xd8frame")
    monkeypatch.setattr(play_episode.mapshot, "fit_frame", lambda frame: frame)
    engine.set_settings("chain", types.AgentSettings.of(method))

    await play_episode._play(
        Action(), _session("chain"), _opening("move @(0.0,0.0) facing=0\nnew none\nstop none"),
        play_episode_schema.PlayRequest(episode_id="chain"),
    )

    state = engine.load_state("chain")
    assert state.finished and state.settings.method == method
    first, second = (_text(question) for question in asked[:2])
    assert first.startswith("move @(0.0,0.0) facing=0\nnew none\nstop none\n\ntask: Can you find")
    # The player never moves, so a map stands unchanged.
    assert _images(asked[0]) == images and _images(asked[1]) == []
    assert play_episode.MAP_UNCHANGED_LINE in second
    # Every turn of a setting showing areas names each area by its id.
    areas = state.settings.view.areas
    assert ("A0" in first) == areas and ("A0" in second) == areas
    assert "budget" not in second
    instructions = a11.from_chunk(asked[0].system_instructions[0])
    assert "## Camera frame" not in instructions and "`recall`" in instructions


async def test_the_first_task_opens_on_a_detect_pass_and_a_later_one_on_a_round_turn(
    chain, monkeypatch,
) -> None:
    def script(number: int, _question, episode_id: str) -> list[str]:
        if number in (2, 4):
            engine.finish(episode_id, "giving up", require_approach=False)
            return ["finish"]
        return ["detect"] if number in (1, 3) else ["move"]

    offered: list[list[str]] = []
    moves: list[int] = []

    async def opening() -> str:
        moves.append(len(asked))
        return "move face=around @(0.0,0.0) facing=0\nnew none\nstop none"

    fake_round, asked = _player(script)
    monkeypatch.setattr(play_episode, "_round", fake_round)
    session = _session("chain")
    session.offered = ["detect", "recall", "move", "finish"]
    session.tool_definitions = lambda names: offered.append((list(names), session.taking)) or []

    await play_episode._play(
        Action(), session, opening, play_episode_schema.PlayRequest(episode_id="chain"),
    )

    state = engine.load_state("chain")
    first, second = state.subtasks
    texts = [_text(question) for question in asked]
    # Every pass offers the same tools, so the provider resumes the task's thread; the first
    # task's detect pass takes detect alone, and a later task's turn takes every call.
    assert offered == [
        (session.offered, ["detect"]), (session.offered, None),
        (session.offered, None), (session.offered, None),
    ]
    assert moves == [1]
    assert texts[0].startswith("task: Can you find the chair? (task 1)")
    assert texts[0].endswith("request: " + text_map.DETECT) and "@" not in texts[0]
    assert texts[1].startswith("move face=around") and "task:" not in texts[1]
    assert texts[2].startswith("task: Can you find the bed? (task 2)")
    assert "request:" not in texts[2] and "@" in texts[2]
    assert asked[0].system_instructions and _images(asked[2]) == ["image/png", "image/jpeg"]
    assert first.end.rounds == 2 and second.end.rounds == 4


async def test_each_subtask_plays_in_a_conversation_of_its_own_opened_by_a_task_note(
    chain, monkeypatch,
) -> None:
    def script(number: int, _question, episode_id: str) -> list[str]:
        if number in (2, 4):
            engine.finish(episode_id, "giving up", require_approach=False)
            return ["finish"]
        return ["recall"]

    fed: list[list[llm.Interaction]] = []
    recorded: list[llm.Interaction] = []
    fake_round, asked = _player(script, fed)
    monkeypatch.setattr(play_episode, "_round", fake_round)

    await play_episode._play(
        Action(), _session("chain", recorded), _opening(""),
        play_episode_schema.PlayRequest(episode_id="chain"),
    )

    state = engine.load_state("chain")
    assert state.finished and state.settings is None
    first, second = state.subtasks
    grid = nav.floor_grid(state)
    objects = ["objects seen:", "chair x2",
               points.token(state, grid, state.live.instances["sofa"])]
    assert first.task_note == "\n".join([NOTE, "", *objects]) and second.task_note is None
    assert text_map.object_lines(state) == objects[1:]

    # The second task's first pass feeds its opening turn alone: the task, the task note
    # with every observed object, the map and the goal image, under the system prompt.
    assert [len(one) for one in fed] == [1, 3, 1, 3]
    opening = fed[2][0]
    assert _text(opening).startswith(
        "task: Can you find the bed? (task 2)\n\nnotes from the previous task:\n"
        + first.task_note + "\n\n@"
    )
    assert _images(opening) == ["image/png", "image/jpeg"]
    assert opening.system_instructions and opening.previous_interaction_id == ""
    assert turn._tag(asked[2], turn.OPENS) and not turn._tag(asked[0], turn.OPENS)
    assert all(turn.TASK_NOTE_REQUEST not in _text(item) for one in fed for item in one)

    # The record keeps one conversation; the task note exchange closes the first slice.
    assert len(recorded) == 10 and recorded[4].id == recorded[5].previous_interaction_id
    assert first.end.interactions == second.start.interactions == 6
    assert [turn.marks(recorded).get(item.id) for item in recorded[4:6]] == ["task_note"] * 2
    scores = [store.subtask_score(state, subtask, recorded) for subtask in state.subtasks]
    assert [score.usage.output_tokens for score in scores] == [30, 20]
    assert store.sum_usage([score.usage for score in scores]) == store.total_usage_of(recorded)


async def test_a_summary_closes_with_every_observed_object(chain) -> None:
    history: list[llm.Interaction] = []
    for number in range(6):
        turn.chain(history, turn.tagged(play_episode._turn_text(f"round {number}"), turn.ROUND))
        turn.chain(history, _reply(f"reply {number}"))
    point = turn.summary_point(history)

    await play_episode._write_summary(Action(), _session("chain"), "fake", "", history, point)

    summary = _text(history[-1])
    state = engine.load_state("chain")
    assert summary.startswith(f"summary of earlier rounds:\n{NOTE}\n\nobjects seen:\n")
    assert "\n".join(text_map.object_lines(state)) in summary
    fed = turn.provider_context(history)
    assert _text(fed[0]).startswith(summary) and len(fed) == 2 * turn.KEEP_ROUNDS


def test_a_summary_point_counts_the_rounds_of_the_conversation_in_play() -> None:
    history: list[llm.Interaction] = []
    for number in range(6):
        question = turn.tagged(play_episode._turn_text(f"round {number}"), turn.ROUND)
        if number == 3:
            turn.tagged(question, turn.OPENS)
        turn.chain(history, question)
        turn.chain(history, _reply(f"reply {number}"))
    assert turn.summary_point(history) is None
    assert turn.opening_index(history) == 6 and len(turn.provider_context(history)) == 6


def test_an_exchange_in_progress_is_fed_and_a_closed_one_is_not() -> None:
    history = [turn.tagged(play_episode._turn_text("round"), turn.ROUND), _reply("moved")]
    asked = turn.provider_context([*history, turn.task_note_request()])
    assert _text(asked[-1]) == turn.TASK_NOTE_REQUEST
    history += [turn.task_note_request(), _reply(NOTE, {turn.SUMMARY_EXCHANGE: b"1"})]
    later = turn.provider_context([*history, play_episode._turn_text("next")])
    assert [_text(item) for item in later] == ["round", "moved", "next"]


async def test_agent_graph_hands_over_its_note_and_every_object(chain) -> None:
    engine.set_settings("chain", types.AgentSettings.of("agent-graph"))
    history: list[llm.Interaction] = []

    note = await play_episode._write_task_note(Action(), _session("chain"), "fake", history, 0)

    objects = "\n".join(["objects seen:", *text_map.object_lines(engine.load_state("chain"))])
    assert note == f"{NOTE}\n\n{objects}"
    assert engine.load_state("chain").subtasks[0].task_note == note
    assert len(history) == 2


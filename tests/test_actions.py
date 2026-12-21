"""Drive the actions the way a caller does, over a session and over the served document."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import a11
import pydantic
import pytest
from a11.sdk import llm
from a11.sdk import usage as a11_usage
from a11.sdk.mcp import calls as mcp_calls, tools as mcp_tools
from a11.sdk.openai import interact_with_gpt

from agent.records.store import EpisodeStore
from agent import actions, engine, types
from agent.episode import session as episode_session
from agent.records import store
from agent.actions import play_episode, turn, provider
from agent.actions.dashboard import sync_state as sync_state_action
from agent.actions.skills import move as move_action
from agent.episode import outcomes
from agent.state import EpisodeState, GraphState, Mission, Subtask
from agent.sim import session as live_session
from test_hypotheses import four_frontiers

FIXTURE = Path(__file__).with_name("actions.json")


async def test_play_reports_tool_lifecycle_from_interactions() -> None:
    class Parent:
        def __init__(self) -> None:
            self.logs: list[tuple[str, str | None, dict[str, str]]] = []

        async def log(
            self,
            value: str,
            *,
            channel: str | None = None,
            metadata: dict[str, str] | None = None,
        ) -> None:
            self.logs.append((value, channel, metadata or {}))

    class Store:
        async def record(self, history: list[llm.Interaction]) -> None:
            pass

    async def interactions():
        yield llm.Interaction(
            action_calls=[a11.ActionMessage(id="call-1", name="look")]
        )
        yield llm.Interaction(action_outputs={"call-1": []})

    parent = Parent()
    pending: dict[str, str] = {}
    async for interaction in interactions():
        await play_episode._observe(interaction, pending, parent)  # type: ignore[arg-type]

    assert parent.logs == [
        (
            "completed",
            "lifecycle",
            {"a11-child-action": "look", "a11-child-call-id": "call-1"},
        ),
    ]


async def test_play_reports_claude_code_tool_lifecycle_from_content() -> None:
    class Parent:
        def __init__(self) -> None:
            self.logs: list[tuple[str, dict[str, str]]] = []

        async def log(
            self,
            value: str,
            *,
            channel: str | None = None,
            metadata: dict[str, str] | None = None,
        ) -> None:
            assert channel == "lifecycle"
            self.logs.append((value, metadata or {}))

    class Store:
        async def record(self, history: list[llm.Interaction]) -> None:
            pass

    async def interactions():
        yield llm.Interaction(
            backend_specific_metadata={
                llm.BACKEND_METADATA_KEY: str(llm.Backend.CLAUDE_CODE).encode()
            },
            content=[
                a11.to_chunk(
                    {
                        "role": "assistant",
                        "content": [
                            {"type": "tool_use", "id": "call-1", "name": "look", "input": {}},
                        ],
                    }
                )
            ]
        )
        yield llm.Interaction(
            backend_specific_metadata={
                llm.BACKEND_METADATA_KEY: str(llm.Backend.CLAUDE_CODE).encode()
            },
            content=[
                a11.to_chunk(
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "call-1", "content": "seen"},
                        ],
                    }
                )
            ]
        )

    parent = Parent()
    pending: dict[str, str] = {}
    async for interaction in interactions():
        await play_episode._observe(interaction, pending, parent)  # type: ignore[arg-type]

    assert parent.logs == [
        ("completed", {"a11-child-action": "look", "a11-child-call-id": "call-1"}),
    ]


async def test_play_reports_query_input_for_its_action_card() -> None:
    class Parent:
        def __init__(self) -> None:
            self.logs: list[tuple[object, str | None, dict[str, str]]] = []

        async def log(
            self,
            value: object,
            *,
            channel: str | None = None,
            metadata: dict[str, str] | None = None,
        ) -> None:
            self.logs.append((value, channel, metadata or {}))

    interaction = llm.Interaction(
        backend_specific_metadata={
            llm.BACKEND_METADATA_KEY: str(llm.Backend.CLAUDE_CODE).encode()
        },
        content=[a11.to_chunk({
            "role": "assistant",
            "content": [{
                "type": "tool_use",
                "id": "query-1",
                "name": "query",
                "input": {"request": {"category": "trash can", "area": "area_0"}},
            }],
        })],
    )
    parent = Parent()

    await play_episode._observe(interaction, {}, parent)  # type: ignore[arg-type]

    assert parent.logs == [(
        {"request": {"category": "trash can", "area": "area_0"}},
        "action-input",
        {"a11-child-action": "query", "a11-child-call-id": "query-1"},
    )]


def test_play_uses_low_cost_reasoning_where_supported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "missing"))
    codex = provider.thinking_config("codex")
    assert codex["reasoning_effort"] == "medium"
    assert codex["cwd"] == str(provider.CODEX_CWD.resolve())
    overrides = codex["config_overrides"]
    assert overrides["features.shell_tool"] is False and "features.code_mode_host" not in overrides
    assert overrides["web_search"] == "disabled" and overrides["project_doc_max_bytes"] == 0
    assert overrides["skills.include_instructions"] is False
    assert "model_catalog_json" not in overrides
    assert provider.thinking_config("claude_code") == {
        "thinking": True,
        "thinking_summaries": False,
        "effort": "medium",
        "max_turns": 1,
        "env": {
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
            "CLAUDE_AGENT_SDK_MCP_NO_PREFIX": "1",
        },
        "permission_mode": "bypassPermissions",
    }
    assert provider.thinking_config("gemini") == {
        "thinking_level": "low",
        "thinking_summaries": False,
    }
    assert provider.thinking_config("ollama") == {"think": "medium"}
    assert provider.thinking_config("gpt") == {
        "reasoning_effort": "medium",
        "extra_body": {"text": {"verbosity": "low"}, "parallel_tool_calls": True},
    }
    assert provider.thinking_config("openrouter") == {
        "reasoning": {"effort": "medium"}, **provider.OPENROUTER_PLAY,
    }
    assert provider.OPENROUTER_PLAY["max_completion_tokens"] == 16384


def test_codex_reads_its_cached_catalog_trimmed_of_its_own_tools(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "models_cache.json").write_text(json.dumps({"models": [
        {"slug": "m", "tool_mode": "code_mode_only", "multi_agent_version": "v2",
         "experimental_supported_tools": ["clock"], "shell_type": "unified_exec",
         "apply_patch_tool_type": "freeform"},
    ]}))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(provider, "CODEX_CATALOG_PATH", tmp_path / "out" / "catalog.json")
    overrides = provider.codex_config()["config_overrides"]
    assert overrides["model_catalog_json"] == str(tmp_path / "out" / "catalog.json")
    written = json.loads((tmp_path / "out" / "catalog.json").read_text())
    assert written == {"models": [{"slug": "m", **provider.CODEX_CATALOG_TRIM}]}
    assert written["models"][0]["supports_parallel_tool_calls"] is True
    assert written["models"][0]["apply_patch_tool_type"] is None


def test_codex_runs_under_its_own_base_instructions(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "missing"))
    monkeypatch.setattr(provider, "CODEX_INSTRUCTIONS_PATH", tmp_path / "out" / "base.md")
    overrides = provider.codex_config()["config_overrides"]
    assert overrides["model_instructions_file"] == str(tmp_path / "out" / "base.md")
    assert (tmp_path / "out" / "base.md").read_text() == provider.CODEX_BASE_INSTRUCTIONS


def test_codex_carries_no_memory_between_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "missing"))
    monkeypatch.setattr(provider, "CODEX_INSTRUCTIONS_PATH", tmp_path / "out" / "base.md")
    assert provider.codex_config()["config_overrides"]["features.memories"] is False


def test_system_prompt_contains_no_episode_cache_key() -> None:
    assert "episode-1" not in play_episode.system_instructions(_prompt_state())


def test_a_call_naming_no_provider_plays_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("A11_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("A11_LLM_MODEL", raising=False)
    action = a11.Action(a11.ActionSchema(name="parent"))

    assert provider.header(action, llm.LlmHeaders.PROVIDER.value) == "claude_code"
    assert provider.header(action, llm.LlmHeaders.MODEL.value) == "claude-opus-5-5"
    monkeypatch.setenv("A11_LLM_PROVIDER", "ollama")
    assert provider.header(action, llm.LlmHeaders.PROVIDER.value) == "ollama"
    with pytest.raises(a11.status.StatusException) as error:
        provider.header(action, llm.LlmHeaders.MODEL.value)
    assert error.value.status.code == a11.StatusCode.INVALID_ARGUMENT
    assert provider.header(action, llm.LlmHeaders.BASE_URL.value) == ""
    assert provider.api_key(action, "codex") == ""


def test_short_reasoning_caps_output_at_medium_effort() -> None:
    assert provider.reasoning_config("codex", 180) == provider.codex_config()
    assert provider.reasoning_config("claude", 180) == {"max_tokens": 180, "effort": "medium"}
    assert provider.reasoning_config("claude_code", 180) == {
        "max_turns": 1,
        "effort": "medium",
        "env": provider.CLAUDE_CODE_ENV,
        "permission_mode": "bypassPermissions",
    }
    assert provider.reasoning_config("gemini", 180) == {"max_output_tokens": 180}
    assert provider.reasoning_config("ollama", 180) == {"think": "medium"}
    assert provider.reasoning_config("openrouter", 180) == {
        "max_completion_tokens": 180, "reasoning": {"effort": "medium"},
    }


def _prompt_state(tasks: int = 0) -> EpisodeState:
    return EpisodeState(
        dataset="HM3D-Live", house="h", seed=0, graph=GraphState(location=""),
        subtasks=[Subtask(episode=0, mission=Mission(instruction="bed")) for _ in range(tasks)],
    )


def test_live_instructions_describe_the_round_turn_and_tools() -> None:
    prompt = play_episode.system_instructions(_prompt_state(1))

    assert "within 0.25 m of a spot from which the goal is in view" in prompt
    assert "within 1 m of the goal" in play_episode.system_instructions(_prompt_state())
    assert "Each task has a limit on rounds and a limit on robot actions" in prompt
    assert "budget" not in prompt
    assert "Cyan #00e6ff with a black outline marks objects the detector named" in prompt
    assert "Magenta #e10096" in prompt
    assert "The black arrow edged in white is the robot" in prompt
    assert "blue, orange" not in prompt and "a white tag in it names its id" in prompt
    assert "seating #825526" in prompt
    assert "Every turn lists every frontier." in prompt and "`object@(1.8,-2.6)`" in prompt
    assert "\nA0:A2@(0.6,-2.9)\nA2:A9@(3.3,1.7)\nA0 \"<purpose>?\"\n  F4@(-3.4,4.1)" in prompt
    assert "A0:F" not in prompt
    for tool in ("`move`", "`reveal`", "`recall`", "`path`", "`notes`", "`finish`"):
        assert tool in prompt
    assert "several tasks in turn, each in a conversation of its own" in prompt
    assert "short note to the next task" in prompt
    for retired in ("`look`", "`walk`", "`verify`", "memory rev", "@<bearing>"):
        assert retired not in prompt


def test_instructions_write_every_example_as_flat_fields() -> None:
    prompt = play_episode.system_instructions(_prompt_state())

    assert '"request"' not in prompt and "`request`" not in prompt
    assert prompt.count('`{"to": "F1", "reason": "unseen floor north"}`') == 1
    assert '`{"to": "F1"}`' in prompt and '`{"answer": ["object@(-1.6,3.2)"]}`' in prompt
    for flat in ("move to=", "move face=", "move notes=", "finish answer="):
        assert flat not in prompt


def test_move_exposes_progress_and_standard_control_ports() -> None:
    schema = actions.build_full_registry().get_schema("move")

    assert schema.inputs["control_events"].type.endswith(".WalkCommand")
    assert not schema.inputs["control_events"].unary
    assert schema.outputs["progress"].type.endswith(".WalkSample")
    assert not schema.outputs["progress"].unary


async def test_a_play_archives_each_codex_thread_once(monkeypatch) -> None:
    archived: list[tuple[str, ...]] = []

    async def spawn(*command: str, **_: object) -> SimpleNamespace:
        archived.append(command)
        return SimpleNamespace(wait=AsyncMock(return_value=0))

    monkeypatch.setattr(play_episode.asyncio, "create_subprocess_exec", spawn)
    codex = {llm.BACKEND_METADATA_KEY: b"codex", "thread_id": b"thread-1"}
    other = {llm.BACKEND_METADATA_KEY: b"claude_code", "thread_id": b"thread-2"}
    await play_episode._archive_codex_threads([
        llm.Interaction(role=llm.Role.ASSISTANT, backend_specific_metadata=metadata)
        for metadata in (codex, codex, other)
    ])
    assert archived == [("codex", "archive", "thread-1")]


def test_a_split_reply_counts_once_and_a_usage_record_not_at_all() -> None:
    def said(role: llm.Role, content: bool = True) -> llm.Interaction:
        return llm.Interaction(
            role=role, content=[a11.to_chunk({"text": "x"})] if content else [],
        )

    assert turn.replies([
        said(llm.Role.USER), said(llm.Role.ASSISTANT), said(llm.Role.USER),
        said(llm.Role.ASSISTANT, content=False), said(llm.Role.ASSISTANT),
        said(llm.Role.ASSISTANT),
    ]) == 2


def test_a_reply_keeps_its_later_calls_pending_past_its_first_result() -> None:
    reply = llm.Interaction(
        role=llm.Role.ASSISTANT, content=[a11.to_chunk("x")],
        action_calls=[
            a11.ActionMessage(id="walk-1", name="walk"),
            a11.ActionMessage(id="verify-1", name="verify"),
        ],
    )

    def result(call_id: str) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.USER, content=[a11.to_chunk("x")], action_outputs={call_id: []},
        )

    assert turn.pending_calls([reply]) == {"walk-1", "verify-1"}
    assert turn.pending_calls([reply, result("walk-1")]) == {"verify-1"}
    assert turn.pending_calls([reply, result("walk-1"), result("verify-1")]) == set()


def test_a_runner_call_spends_no_model_tool_call(four_frontiers) -> None:
    with engine.runner_call():
        engine.count_tool_call("reserve-test")
    assert engine.load_state("reserve-test").model_tool_calls == 0
    engine.count_tool_call("reserve-test")
    assert engine.load_state("reserve-test").model_tool_calls == 1


def test_a_tool_call_after_the_episode_finished_is_refused_and_not_counted(four_frontiers) -> None:
    def close(state) -> None:
        state.finished = True

    engine.repository.episodes.update("reserve-test", close, revise=False)

    with pytest.raises(a11.status.StatusException) as refused:
        engine.count_tool_call("reserve-test")

    assert refused.value.status.code == a11.StatusCode.FAILED_PRECONDITION
    assert engine.load_state("reserve-test").model_tool_calls == 0


def test_a_call_repeating_an_earlier_call_of_the_reply_closes_the_reply(four_frontiers) -> None:
    def calls() -> int:
        return engine.load_state("reserve-test").model_tool_calls

    def played(state) -> None:
        state.model_tool_call_rounds = 1

    def captured(state) -> None:
        state.live.captures += 1

    engine.repository.episodes.update("reserve-test", played, revise=False)
    engine.count_tool_call("reserve-test", "move{}")
    engine.count_tool_call("reserve-test", "path{}")
    engine.repository.episodes.update("reserve-test", captured)
    with pytest.raises(a11.status.StatusException) as repeated:
        engine.count_tool_call("reserve-test", "move{}")
    assert repeated.value.status.code == a11.StatusCode.FAILED_PRECONDITION
    with pytest.raises(a11.status.StatusException):
        engine.count_tool_call("reserve-test", "recall{}")
    assert calls() == 2

    def next_reply(state) -> None:
        state.model_tool_call_rounds = (state.model_tool_call_rounds or 0) + 1

    engine.repository.episodes.update("reserve-test", next_reply, revise=False)
    engine.count_tool_call("reserve-test", "move{}")
    engine.count_tool_call("reserve-test", "recall{}")
    assert calls() == 4


def test_each_further_reply_spends_a_round_until_none_is_left(four_frontiers) -> None:
    def reply(*ids: str) -> list[llm.Interaction]:
        return [llm.Interaction(
            role=llm.Role.ASSISTANT, content=[a11.to_chunk("x")],
            action_calls=[a11.ActionMessage(id=name, name="path") for name in ids],
        )]

    def result(name: str) -> list[llm.Interaction]:
        return [llm.Interaction(
            role=llm.Role.USER, content=[a11.to_chunk("x")], action_outputs={name: []},
        )]

    engine.set_round_limit("reserve-test", 3)
    opened = engine.load_state("reserve-test").revision
    engine.record_model_tool_call_rounds("reserve-test", 2)
    first = reply("a", "b")

    assert turn.charge_next_reply("reserve-test", 1, first)
    assert engine.load_state("reserve-test").model_tool_call_rounds == 2
    first += result("a")
    assert turn.charge_next_reply("reserve-test", 1, first)
    assert engine.load_state("reserve-test").model_tool_call_rounds == 2
    first += result("b")
    assert turn.charge_next_reply("reserve-test", 1, first)
    assert turn.charge_next_reply("reserve-test", 1, first)
    assert engine.load_state("reserve-test").model_tool_call_rounds == 3
    assert not turn.charge_next_reply("reserve-test", 1, first + reply("c") + result("c"))
    state = engine.load_state("reserve-test")
    assert state.model_tool_call_rounds == 3
    assert state.revision == opened

    # With no run limit, each task may spend `metrics.MAX_ROUNDS`.
    engine.set_round_limit("reserve-test", None)
    many = reply("a") + result("a")
    for _ in range(40):
        many += reply("c") + result("c")
    assert turn.charge_next_reply("reserve-test", 1, many)
    assert engine.load_state("reserve-test").model_tool_call_rounds == 1 + 41 + 1
    for _ in range(70):
        many += reply("c") + result("c")
    assert not turn.charge_next_reply("reserve-test", 1, many)


def test_an_episode_offers_recall_path_the_verbs_and_reveal_where_it_reveals() -> None:
    core = {"move", "finish", "recall", "path"}

    assert set(actions.PLAYABLE) == core | {"reveal", "detect", "note", "step"}
    assert set(actions.REVEAL_ONLY) == {"reveal"}
    assert set(actions.DETECTOR_ONLY) == {"detect"}
    assert set(actions.NOTES_ONLY) == {"note"}


def test_a_live_session_offers_step_directional_look_and_finish(monkeypatch) -> None:
    from agent.state import EpisodeState, GraphState, LiveState

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=0, graph=GraphState(location=""),
        live=LiveState(),
    )
    monkeypatch.setattr(episode_session.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(episode_session.engine, "count_tool_call", lambda *_args: None)
    monkeypatch.setattr(episode_session.engine, "episode_dir", lambda _episode_id: Path("."))

    live = episode_session.EpisodeSession("live-episode")

    assert live.offered == ["detect", "recall", "path", "move", "finish", "note"]
    assert live.action_names == live.offered
    assert "turn" not in live.registry.list_registered_actions()

    move = next(item for item in live.tool_definitions() if item["name"] == "move")
    schema = move["input_schema"]
    assert sorted(schema["properties"]) == ["face", "reason", "to"]
    assert "$defs" not in schema
    assert '"title"' not in json.dumps(move)
    assert schema["required"] == ["reason"]
    assert all("episode_id" not in json.dumps(item) for item in live.tool_definitions())


def test_an_unpaced_session_offers_step_and_finish_alone(monkeypatch) -> None:
    from agent.state import AgentSettings, EpisodeState, GraphState, LiveState

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=0, graph=GraphState(location=""),
        live=LiveState(perception="no detector"),
        settings=AgentSettings.of("agent-unpaced"),
    )
    monkeypatch.setattr(episode_session.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(episode_session.engine, "count_tool_call", lambda *_args: None)
    monkeypatch.setattr(episode_session.engine, "episode_dir", lambda _episode_id: Path("."))

    live = episode_session.EpisodeSession("unpaced-episode")

    assert sorted(live.action_names) == ["finish", "step"]
    finish = next(item for item in live.tool_definitions() if item["name"] == "finish")
    assert sorted(finish["input_schema"]["properties"]) == ["reason"]
    step = next(item for item in live.tool_definitions() if item["name"] == "step")
    assert sorted(step["input_schema"]["properties"]) == ["angle", "distance", "reason"]


def test_every_playable_tool_reads_its_request_fields_flat(monkeypatch) -> None:
    from agent.state import EpisodeState, GraphState, LiveState

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=0, graph=GraphState(location=""),
        live=LiveState(perception="detector"),
    )
    monkeypatch.setattr(episode_session.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(episode_session.engine, "episode_dir", lambda _episode_id: Path("."))
    monkeypatch.setattr(episode_session.queries, "verifies", lambda _state: True)

    live = episode_session.EpisodeSession("live-episode")
    definitions = live.tool_definitions()

    assert sorted(item["name"] for item in definitions) == sorted(
        name for name in actions.PLAYABLE if name != "step")
    for item in definitions:
        schema = item["input_schema"]
        assert schema["type"] == "object" and "reason" in schema["properties"]
        assert "request" not in schema["properties"] and "episode_id" not in schema["properties"]


async def test_a_flat_and_a_wrapped_call_reach_the_handler_with_one_request() -> None:
    seen: list[move_action.MoveRequest] = []

    async def handler(action: a11.Action) -> None:
        seen.append(await action["request"].consume(move_action.MoveRequest))

    registry = actions._registry(
        {"move": (move_action.MOVE_SCHEMA, handler)}, None, "pinned-episode",
    )
    tool = next(item for item in mcp_tools.tools_from_registry(registry)
                if item.action_name == "move")
    fields = {"to": "F1", "reason": "unseen floor north"}
    for arguments in (fields, {"request": fields}):
        await mcp_calls.call_action(registry, tool, arguments)

    assert len(seen) == 2 and seen[0] == seen[1]
    assert seen[0].to == "F1" and seen[0].episode_id == "pinned-episode"


def test_flat_params_nest_only_what_names_no_port() -> None:
    move = actions.build_full_registry().get_schema("move")
    wrapped = {"request": {"to": "F1", "reason": "r"}}
    mixed = {"face": "left", "to": "F2", "request": {"to": "F1", "reason": "r"}}

    assert episode_session.model_port(move).name == "request"
    assert episode_session.flat_params(wrapped, move) is wrapped
    assert episode_session.flat_params(mixed, move) == {
        "request": {"face": "left", "to": "F1", "reason": "r"},
    }
    as_text = {"to": "F2", "request": '{"to": "F1"}'}
    assert episode_session.flat_params(as_text, move) is as_text
    assert episode_session.flat_params({"to": "F1", "control_events": []}, move) == {
        "control_events": [], "request": {"to": "F1"},
    }
    play = actions.build_full_registry().get_schema("play_episode")
    flat = {"house": {}, "provider": "codex"}
    assert episode_session.model_port(play) is None
    assert episode_session.flat_params(flat, play) is flat


async def test_directional_look_rotates_the_body_before_it_captures(monkeypatch) -> None:
    from agent import sim
    from agent.state import EpisodeState, GraphState, LiveState, NavStateDoc

    state = EpisodeState(
        dataset="HM3D-Live", house="house", seed=0, graph=GraphState(location="area"),
        live=LiveState(),
    )
    view = NavStateDoc(dataset="HM3D-Live", house="house", location="area")
    events: list[object] = []

    monkeypatch.setattr(episode_session.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(episode_session.engine, "count_tool_call", lambda *_args: None)
    monkeypatch.setattr(episode_session.engine, "call", lambda *_args: contextlib.nullcontext())
    monkeypatch.setattr(episode_session.engine, "episode_dir", lambda _episode_id: Path("."))
    monkeypatch.setattr(episode_session.engine, "record_report", lambda *_args: None)
    monkeypatch.setattr(episode_session.engine, "view", lambda _episode_id: view)
    monkeypatch.setattr(
        episode_session.engine,
        "sweep_look",
        lambda _episode_id, turns, direction, reason="", cost=1: (
            events.append(("sweep", turns, direction, cost))
            or outcomes.LookOutcome(room="area_0"),
            view,
            outcomes.Rotated(degrees=turns[-1], heading=1.0),
        ),
    )
    monkeypatch.setattr(
        episode_session.engine,
        "look",
        lambda _episode_id, *, record=True, pitch_degrees=0.0, direction="ahead", reason="",
        cost=1: (
            events.append(("capture", record, pitch_degrees, direction))
            or outcomes.LookOutcome(room="area_0"),
            view,
        ),
    )

    live = episode_session.EpisodeSession("live-episode")
    ports = await live.call_ports("move", request={"face": "left", "reason": "inspect the left view"})

    assert events == [("sweep", [30.0] * 3, "left", 1)]
    assert ports["result"].face == "left" and ports["result"].status == ""
    assert ports["report"].startswith("move face=left @(0.0,0.0) facing=")

    events.clear()
    await live.call_ports("move", request={"face": "down", "reason": "complete the opening floor view"})
    assert events == [("capture", True, -sim.LOOK_PITCH_DEGREES, "down")]


async def test_a_bound_call_naming_no_episode_plays_the_pinned_one() -> None:
    """A model's request carries no ``episode_id``; the bound registry's pin supplies it."""
    seen: list[str] = []

    async def handler(action: a11.Action) -> None:
        seen.append((await action["request"].consume(move_action.MoveRequest)).episode_id)

    registry = actions._registry(
        {"move": (move_action.MOVE_SCHEMA, handler)}, None, "pinned-episode",
    )
    action = registry.make_action("move")
    action.run()
    await action["request"].finalize({"face": "left", "reason": "inspect"})
    await action.wait()
    assert seen == ["pinned-episode"]


async def test_a_bound_registry_refuses_a_call_the_turn_does_not_take() -> None:
    """The registry keeps offering every tool; a turn narrows what it runs, so a provider
    resumes its thread under one tool list."""
    seen: list[str] = []
    taking: list[str] | None = ["detect"]

    async def handler(action: a11.Action) -> None:
        seen.append((await action["request"].consume(move_action.MoveRequest)).episode_id)

    registry = actions._registry(
        {"move": (move_action.MOVE_SCHEMA, handler)}, None, "pinned-episode",
        taking=lambda: taking,
    )
    action = registry.make_action("move")
    action.run()
    await action["request"].finalize({"face": "left", "reason": "inspect"})
    with pytest.raises(a11.status.StatusException) as refused:
        await action.wait()
    assert refused.value.status.code.name == "FAILED_PRECONDITION"
    assert refused.value.status.message == "this turn takes detect alone" and seen == []

    taking = None
    action = registry.make_action("move")
    action.run()
    await action["request"].finalize({"face": "left", "reason": "inspect"})
    await action.wait()
    assert seen == ["pinned-episode"]


def test_an_unbound_request_names_its_episode() -> None:
    """Without a pin the default is empty and fails, so an unbound caller names the episode."""
    with pytest.raises(pydantic.ValidationError):
        move_action.MoveRequest(face="left", reason="inspect")
    with engine.pinned("pytest-navigating"):
        assert move_action.MoveRequest(face="left", reason="inspect").episode_id == "pytest-navigating"


async def test_the_engine_refuses_an_episode_a_bound_registry_does_not_hold() -> None:
    """The binding a session rewrites is also checked below it, for a caller that is not one."""
    from a11.status import StatusException

    with engine.pinned("pytest-navigating"):
        with pytest.raises(StatusException) as refused:
            engine.episode_dir("a11-not-this-one")
    assert refused.value.status.code.name == "PERMISSION_DENIED"


def test_neither_ground_truth_read_is_playable() -> None:
    assert "get_scene_graph" not in actions.PLAYABLE
    assert "get_replay" not in actions.PLAYABLE


def test_every_action_name_is_registered() -> None:
    registry = actions.build_full_registry()
    for name in actions.PLAY:
        assert registry.get_schema(name).name == name


def test_token_usage_keeps_the_two_sides_apart() -> None:
    """Input and output are priced apart, so they are summed apart."""
    from a11.sdk import llm

    from agent.records import store as episode_store

    interactions = [
        llm.Interaction(
            role=llm.Role.ASSISTANT,
            usage_metadata=llm.UsageMetadata(input_tokens=1200, output_tokens=80),
        ),
        llm.Interaction(
            role=llm.Role.ASSISTANT,
            usage_metadata=llm.UsageMetadata(
                input_tokens=1400, output_tokens=95, total_tokens=1600
            ),
        ),
        llm.Interaction(role=llm.Role.USER),
    ]
    usage = episode_store.total_usage_of(interactions)
    assert usage.input_tokens == 2600
    assert usage.output_tokens == 175
    # Every interaction contributes its reported total or its own two-side fallback.
    assert usage.total_tokens == 2880
    assert usage.reported


def test_total_usage_of_sums_every_call() -> None:
    """A provider bills each call in full, so every reading is summed."""
    interactions = [
        llm.Interaction(
            role=llm.Role.ASSISTANT,
            usage_metadata=llm.UsageMetadata(
                input_tokens=input_tokens, output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )
        for input_tokens, output_tokens in [(100, 10), (250, 25), (400, 40)]
    ]
    interactions.append(llm.Interaction(role=llm.Role.USER))

    assert store.total_usage_of(interactions) == store.TokenUsage(
        input_tokens=750, output_tokens=75, total_tokens=825,
    )


async def test_play_summary_counts_every_provider_round(monkeypatch) -> None:
    interactions = [
        llm.Interaction(
            role=llm.Role.ASSISTANT,
            backend_specific_metadata={
                llm.BACKEND_METADATA_KEY: b"codex",
                "thread_id": b"rank-selection",
            },
            usage_metadata=llm.UsageMetadata(
                input_tokens=input_tokens,
                output_tokens=output_tokens,
                total_tokens=input_tokens + output_tokens,
            ),
        )
        for input_tokens, output_tokens in [(100, 10), (250, 25), (400, 40)]
    ]

    class ConversationStore:
        async def conversation(self, _episode_id):
            return interactions

    state = SimpleNamespace(
        mission=None, graph=SimpleNamespace(visited_rooms={"area_0"}),
        live=SimpleNamespace(revelations=[]),
    )
    monkeypatch.setattr(
        play_episode.episode_state,
        "load_episode",
        lambda _episode_id: SimpleNamespace(state=state, steps=2),
    )
    session = SimpleNamespace(
        episode_id="rank-selection", store=ConversationStore(),
    )

    summary = await play_episode._summarise(session, "done")

    assert summary.input_tokens == 750
    assert summary.output_tokens == 75
    assert summary.total_tokens == 825


def test_claude_code_usage_reads_message_usage_and_dedupes_by_message() -> None:
    """Claude Code leaves usage_metadata unset and repeats one message's counters across
    the interactions its content was split into. A message reading is taken as the message
    starts, so a call with no roll-up reads its input alone and counts as missing its output."""
    def interaction(message_id: bytes, message_usage: bytes) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.ASSISTANT,
            backend_specific_metadata={
                llm.BACKEND_METADATA_KEY: b"claude_code",
                "message_id": message_id,
                "message_usage": message_usage,
            },
        )

    first = (
        b'{"input_tokens":2,"output_tokens":4,'
        b'"cache_creation_input_tokens":894,"cache_read_input_tokens":32053}'
    )
    second = (
        b'{"input_tokens":2,"output_tokens":1,'
        b'"cache_creation_input_tokens":1044,"cache_read_input_tokens":32947}'
    )
    interactions = [
        interaction(b"msg-1", first),
        interaction(b"msg-1", first),
        interaction(b"msg-2", second),
        llm.Interaction(
            role=llm.Role.ASSISTANT,
            backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code"},
        ),
    ]

    assert store.total_usage_of(interactions) == store.TokenUsage(
        input_tokens=66942, total_tokens=66942,
        cached_input_tokens=65000, cache_write_tokens=1938, output_missing_calls=1,
    )
    # Claude Code's per-call counters are independent, not thread-cumulative like Codex's,
    # so both aggregations agree.
    assert store.total_usage_of(interactions) == store.total_usage_of(interactions)


def test_a_finished_claude_code_run_is_billed_from_its_roll_up_alone() -> None:
    """A finished run carries per-message counters and a closing roll-up of the same calls.
    `total_usage_of` reads the roll-up, with its cache counters folded into the input side."""
    from a11.sdk import llm

    from agent.records import store

    per_message = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={
            llm.BACKEND_METADATA_KEY: b"claude_code",
            "message_id": b"msg-1",
            "message_usage": (
                b'{"input_tokens":2,"output_tokens":4,'
                b'"cache_creation_input_tokens":894,"cache_read_input_tokens":32053}'
            ),
        },
    )
    roll_up = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={
            llm.BACKEND_METADATA_KEY: b"claude_code",
        },
        usage_metadata=llm.UsageMetadata(
            input_tokens=42,
            output_tokens=4888,
            total_tokens=316119,
            cached_input_tokens=286984,
            cache_write_tokens=24205,
            reasoning_tokens=3100,
        ),
    )

    assert store.total_usage_of([per_message, roll_up]) == store.TokenUsage(
        input_tokens=311231, output_tokens=4888, total_tokens=316119,
        cached_input_tokens=286984, cache_write_tokens=24205, reasoning_tokens=3100,
    )
    # A run that never reached its roll-up reads its input from the message readings, leaves
    # the output unset rather than the snapshot's 4, and counts the call as missing it.
    assert store.total_usage_of([per_message]) == store.TokenUsage(
        input_tokens=32949, total_tokens=32949,
        cached_input_tokens=32053, cache_write_tokens=894, output_missing_calls=1,
    )


def test_reasoning_and_calls_missing_output_sum_across_providers() -> None:
    """A Codex reading's reasoning output, a Claude Code roll-up's thinking and a Claude Code
    call with no roll-up add up in one total; reasoning stays a part of output."""
    codex = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"codex", store.PROVIDER_USAGE: b"{}"},
        usage_metadata=llm.UsageMetadata(input_tokens=100, output_tokens=50, reasoning_tokens=30),
    )
    roll_up = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code", "session_id": b"a"},
        usage_metadata=llm.UsageMetadata(input_tokens=10, output_tokens=900, reasoning_tokens=700),
    )
    unrolled = llm.Interaction(role=llm.Role.ASSISTANT, backend_specific_metadata={
        llm.BACKEND_METADATA_KEY: b"claude_code", "session_id": b"b", "message_id": b"m",
        "message_usage": b'{"input_tokens":5,"output_tokens":3}',
    })

    usage = store.total_usage_of([codex, roll_up, unrolled])

    assert (usage.output_tokens, usage.reasoning_tokens, usage.output_missing_calls) == (
        950, 730, 1,
    )
    assert usage.input_tokens == 115
    halves = store.sum_usage([
        store.total_usage_of([codex, roll_up]), store.total_usage_of([unrolled]),
    ])
    assert halves == usage


def test_claude_code_roll_up_replaces_only_its_own_session_messages() -> None:
    """A completed action's roll-up does not hide usage from interrupted actions."""
    interrupted = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={
            llm.BACKEND_METADATA_KEY: b"claude_code",
            "session_id": b"interrupted",
            "message_id": b"message-1",
            "message_usage": (
                b'{"input_tokens":2,"output_tokens":4,'
                b'"cache_creation_input_tokens":10,"cache_read_input_tokens":20}'
            ),
        },
    )
    completed_message = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={
            llm.BACKEND_METADATA_KEY: b"claude_code",
            "session_id": b"completed",
            "message_id": b"message-2",
            "message_usage": (
                b'{"input_tokens":2,"output_tokens":8,'
                b'"cache_creation_input_tokens":30,"cache_read_input_tokens":40}'
            ),
        },
    )
    completed_roll_up = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={
            llm.BACKEND_METADATA_KEY: b"claude_code",
            "session_id": b"completed",
        },
        usage_metadata=llm.UsageMetadata(
            input_tokens=2,
            output_tokens=8,
            total_tokens=80,
            cached_input_tokens=40,
            cache_write_tokens=30,
        ),
    )
    expected = store.TokenUsage(
        input_tokens=104,
        output_tokens=8,
        total_tokens=112,
        cached_input_tokens=60,
        cache_write_tokens=40,
        output_missing_calls=1,
    )

    interactions = [interrupted, completed_message, completed_roll_up]
    assert store.total_usage_of(interactions) == expected
    assert store.total_usage_of(interactions) == expected


def test_a_roll_up_alone_folds_its_cache_counters_into_the_input_side() -> None:
    """A turn that reported only its closing roll-up carries Anthropic's fresh-only
    ``input_tokens``. Both aggregations fold the cache counters in, so the cached share
    stays a fraction of the input side."""
    from a11.sdk import llm

    from agent.records import store

    roll_up = llm.Interaction(
        role=llm.Role.ASSISTANT,
        usage_metadata=llm.UsageMetadata(
            input_tokens=2,
            output_tokens=29,
            total_tokens=1732,
            cached_input_tokens=1701,
            cache_write_tokens=0,
        ),
    )
    folded = store.TokenUsage(
        input_tokens=1703, output_tokens=29, total_tokens=1732,
        cached_input_tokens=1701, cache_write_tokens=0,
    )

    assert store.total_usage_of([roll_up]) == folded
    assert store.total_usage_of([roll_up]) == folded


def test_each_claude_code_call_of_one_session_keeps_its_own_roll_up() -> None:
    """Every round resumes the session in a call of its own, each with its own roll-up."""
    def roll_up(output_tokens: int) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.ASSISTANT,
            backend_specific_metadata={
                llm.BACKEND_METADATA_KEY: b"claude_code", "session_id": b"session",
            },
            usage_metadata=llm.UsageMetadata(
                input_tokens=2, output_tokens=output_tokens, cached_input_tokens=40,
                cache_write_tokens=10,
            ),
        )

    assert store.total_usage_of([roll_up(5), roll_up(7)]) == store.TokenUsage(
        input_tokens=104, output_tokens=12, total_tokens=116,
        cached_input_tokens=80, cache_write_tokens=20,
    )


def test_a_run_with_no_reported_usage_reports_nothing_rather_than_zero() -> None:
    from a11.sdk import llm

    from agent.records import store as episode_store

    usage = episode_store.total_usage_of([llm.Interaction(role=llm.Role.USER)])
    assert not usage.reported
    assert usage.model_dump(exclude_none=True) == {}


def _usage_event(provider: str, revision: int, usage: llm.UsageMetadata, source=None) -> dict:
    return a11_usage.UsageUpdate(
        id=provider, provider=provider, revision=revision, source_usage=source,
        usage=usage.model_copy(update={"usage_id": provider, "usage_revision": revision}),
    ).model_dump(mode="json")


async def test_a_round_keeps_the_latest_usage_its_event_stream_reports() -> None:
    """A Codex round cut on its tool results records A11's latest revision, with the thread
    snapshot the next turn counts from."""
    def snapshot(total: int) -> dict:
        return {"thread_snapshot": {"total": {"inputTokens": total}}}

    async def events():
        yield {"method": "thread/tokenUsage/updated"}
        yield _usage_event("codex", 1, llm.UsageMetadata(
            input_tokens=100, cached_input_tokens=800, output_tokens=40), snapshot(1000))
        yield _usage_event("codex", 2, llm.UsageMetadata(
            input_tokens=300, cached_input_tokens=1600, output_tokens=60), snapshot(2500))

    reported = turn.Reported()
    await reported.read(events())
    usage = reported.ledger.totals()

    assert reported.codex.is_set()
    assert (usage.input_tokens, usage.cached_input_tokens, usage.output_tokens) == (300, 1600, 60)
    assert json.loads(reported.source()) == snapshot(2500)
    counted = llm.Interaction(role=llm.Role.ASSISTANT, usage_metadata=usage,
                              backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"codex",
                                                         store.PROVIDER_USAGE: reported.source()})
    assert store.total_usage_of([counted]).input_tokens == 1900


def test_the_provider_context_carries_a_usage_records_counters_onto_the_last_kept() -> None:
    """Codex resumes a thread counting from the snapshot on its latest interaction."""
    codex = {llm.BACKEND_METADATA_KEY: b"codex", "thread_id": b"t"}
    result = llm.Interaction(role=llm.Role.USER, backend_specific_metadata=codex,
                             content=[a11.to_chunk({"role": "user", "content": "ok"})])
    counted = llm.Interaction(role=llm.Role.ASSISTANT, usage_metadata=llm.UsageMetadata(),
                              backend_specific_metadata={**codex, store.PROVIDER_USAGE: b"{}"})

    fed = turn.provider_context([result, counted])

    assert [interaction.id for interaction in fed] == [result.id]
    assert fed[0].backend_specific_metadata[store.PROVIDER_USAGE] == b"{}"
    assert store.PROVIDER_USAGE not in result.backend_specific_metadata


def test_an_incomplete_claude_code_roll_up_gives_way_to_its_message_readings() -> None:
    """A resumed session's roll-up with no earlier roll-up to subtract carries no counters."""
    session = {llm.BACKEND_METADATA_KEY: b"claude_code", "session_id": b"s"}
    message = llm.Interaction(role=llm.Role.ASSISTANT, backend_specific_metadata={
        **session, "message_id": b"m",
        "message_usage": b'{"input_tokens":2,"output_tokens":4,"cache_read_input_tokens":20}',
    })
    incomplete = llm.Interaction(role=llm.Role.ASSISTANT, backend_specific_metadata=session,
                                 usage_metadata=llm.UsageMetadata(complete=False))
    complete = llm.Interaction(role=llm.Role.ASSISTANT, backend_specific_metadata=session,
                               usage_metadata=llm.UsageMetadata(input_tokens=1, output_tokens=9))

    assert store.total_usage_of([message, incomplete, complete]) == store.TokenUsage(
        input_tokens=23, output_tokens=9, total_tokens=32, cached_input_tokens=20,
        output_missing_calls=1,
    )


def test_the_latest_interaction_that_names_a_model_identifies_the_run() -> None:
    from a11.sdk import llm

    from agent.records import store as episode_store

    interactions = [
        llm.Interaction(role=llm.Role.ASSISTANT, model="first-model"),
        llm.Interaction(role=llm.Role.USER),
        llm.Interaction(role=llm.Role.ASSISTANT, model="used-model"),
        llm.Interaction(role=llm.Role.USER),
    ]
    assert episode_store.model_of(interactions) == "used-model"
    assert episode_store.model_of([llm.Interaction(role=llm.Role.USER)]) is None


async def test_sensor_readings_repeat_for_the_dashboard_cadence(monkeypatch) -> None:
    """An unchanged capture is quiet between intervals and sent again when the interval lands."""
    latest = SimpleNamespace(sequence=4)
    reading = SimpleNamespace(capture=4, age_ms=10_000)
    emitted = AsyncMock()
    action = SimpleNamespace(logf=AsyncMock())
    readings = object()
    monkeypatch.setattr(live_session, "latest_capture", lambda _episode_id: latest)
    monkeypatch.setattr(
        sync_state_action.wire,
        "sensor_reading",
        lambda _episode_id, _latest: reading,
    )
    monkeypatch.setattr(sync_state_action, "_emit", emitted)

    held = await sync_state_action._read_sensors(
        action, readings, "episode-1", 4
    )
    assert held == 4
    emitted.assert_not_awaited()

    held = await sync_state_action._read_sensors(
        action, readings, "episode-1", 4, resend=True
    )
    assert held == 4
    emitted.assert_awaited_once_with(action, readings, reading, revision=4)
    action.logf.assert_awaited_once()
    assert sync_state_action.SENSOR_INTERVAL_MS == 5_000


async def test_dashboard_samples_fresh_sensors_at_a_stationary_pose(monkeypatch) -> None:
    state = SimpleNamespace(
        dataset="HM3D-Live",
        house="house",
        live=SimpleNamespace(
            captures=4, position=[0.0, 0.0, 0.0], rotation=[0.0, 0.0, 0.0, 1.0],
        ),
        graph=SimpleNamespace(location="area_1"),
    )
    pose = SimpleNamespace(
        position=[1.0, 0.0, 2.0],
        rotation=[0.0, 0.5, 0.0, 0.5],
        room="area_2",
        walking=False,
    )
    frames = {"colour": b"C", "depth": b"D"}
    emitted = AsyncMock()
    action = SimpleNamespace(logf=AsyncMock())
    readings = object()
    monkeypatch.setattr(sync_state_action.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(live_session, "latest_pose", lambda _episode_id: pose)
    monkeypatch.setattr(
        live_session,
        "sensor_frames",
        lambda dataset, house, position, rotation: frames,
    )
    monkeypatch.setattr(sync_state_action, "_emit", emitted)

    sampled = await sync_state_action._sample_sensors(
        action, readings, "episode-1", stationary_only=True
    )

    assert sampled
    reading = emitted.await_args.args[2]
    assert reading.capture == 4
    assert reading.room == "area_2"
    assert reading.age_ms == 0
    assert (reading.colour, reading.depth) == (b"C", b"D")

    pose.walking = True
    assert not await sync_state_action._sample_sensors(
        action, readings, "episode-1", stationary_only=True
    )


def test_look_toward_sweeps_a_turn_and_tilts_otherwise(monkeypatch) -> None:
    calls = []
    live = SimpleNamespace(live=SimpleNamespace(actions=None))
    monkeypatch.setattr(engine, "load_state", lambda _episode_id: live)
    monkeypatch.setattr(
        engine, "look_sweep_degrees", lambda _state, direction: 90.0 if direction == "left" else 0.0
    )
    monkeypatch.setattr(
        engine, "sweep_look",
        lambda *args, cost=1: calls.append(("sweep", *args)) or ("result", "view", "rotated"),
    )
    monkeypatch.setattr(
        engine, "look",
        lambda episode_id, **kwargs: calls.append(("look", kwargs["pitch_degrees"]))
        or ("result", "view"),
    )

    assert engine.look_toward("episode-1", "left", "why") == ("result", "view", "rotated")
    assert engine.look_toward("episode-1", "up") == ("result", "view", None)
    assert calls == [("sweep", "episode-1", [30.0] * 3, "left", "why"), ("look", 30.0)]


def test_a_look_sweep_uses_one_episode_transaction(monkeypatch) -> None:
    events = []
    spent = []
    state = SimpleNamespace(
        live=SimpleNamespace(
            position=[1.0, 0.0, 2.0], rotation=[0.0, 0.5, 0.0, 0.5], floor_index=2,
            captures=0, look_poses=[], pose_history=[], reveal=False,
        ),
        graph=SimpleNamespace(
            location="area_2", log=[], spend=lambda *args, **kwargs: spent.append((args, kwargs)),
        ),
        setting=SimpleNamespace(steps=False),
        view=lambda: "view",
    )

    def apply_typed(
        _episode_id, _action, _because, operation,
    ):
        events.append("transaction")
        return operation(state)[1]

    def rotate(current, degrees):
        events.append(("rotate", degrees))
        return current, outcomes.Rotated(degrees=degrees, heading=len(events) / 10)

    def look(
        current, episode_id, *, record, direction, reason, rebuild_topology, preview,
    ):
        events.append((
            "look", episode_id, record, direction, rebuild_topology, preview,
        ))
        if len([event for event in events if isinstance(event, tuple) and event[0] == "look"]) < 3:
            current.live.captures += 1
            return current, outcomes.LookOutcome(
                room="area_2",
                revealed=[{"label": f"object_{current.live.captures}"}],
                new_instances=1,
                new_surveyed_cells=2,
            )
        return current, outcomes.LookOutcome(room="area_2", pose_repeated=True)

    monkeypatch.setattr(engine.steps, "apply_typed", apply_typed)
    monkeypatch.setattr(engine.verbs, "rotate", rotate)
    monkeypatch.setattr(engine.verbs, "look", look)
    monkeypatch.setattr(engine.verbs, "facing", lambda _state: 0.5)
    monkeypatch.setattr(engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(
        live_session, "latest_capture",
        lambda _episode_id: SimpleNamespace(sequence=state.live.captures, capture=object()),
    )
    monkeypatch.setattr(
        live_session, "visible_instance_ids", lambda _state, _capture: {"object"},
    )
    monkeypatch.setattr(
        live_session, "nodes_for", lambda _state, _ids: ["area_2/object"],
    )
    monkeypatch.setattr(live_session, "remember_pose", lambda _episode_id, _pose: None)

    result, view, rotated = engine.sweep_look("episode-1", [30.0] * 3, "left")

    assert (result.room, view, rotated.degrees) == ("area_2", "view", 30.0)
    assert [node.label for node in result.revealed] == ["object_1", "object_2"]
    assert result.new_instances == 2
    assert result.new_surveyed_cells == 4
    assert not result.pose_repeated
    assert len(spent) == 1
    assert spent[0][1]["capture"] == 2
    assert spent[0][1]["progress"].destination == "left"
    assert events == [
        "transaction",
        ("rotate", 30.0), ("look", "episode-1", False, "ahead", False, False),
        ("rotate", 30.0), ("look", "episode-1", False, "ahead", False, False),
        ("rotate", 30.0), ("look", "episode-1", False, "left", True, True),
    ]


def test_look_around_turns_a_full_circle_in_capture_steps(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(
        engine, "load_state", lambda _episode_id: SimpleNamespace(),
    )
    monkeypatch.setattr(
        engine, "sweep_look",
        lambda *args, **kwargs: calls.append((args, kwargs)) or ("result", "view", "rotated"),
    )

    assert engine.look_toward("episode-1", "around", "why") == ("result", "view", "rotated")
    assert calls == [(("episode-1", [30.0] * 12, "around", "why"), {"cost": 1})]


def test_a_look_sweep_resegments_on_its_last_new_capture(monkeypatch) -> None:
    looks = []
    # Facing -Z, heading pi; the starting view is already captured here.
    state = SimpleNamespace(
        live=SimpleNamespace(
            position=[1.0, 0.0, 2.0], rotation=[0.0, 0.0, 0.0, 1.0], floor_index=0,
            captures=1, look_poses=[[1.0, 0.0, 2.0, math.pi]], pose_history=[], reveal=False,
        ),
        graph=SimpleNamespace(location="area_0", log=[], spend=lambda *args, **kwargs: None),
        setting=SimpleNamespace(steps=False),
        view=lambda: "view",
    )

    def look(current, episode_id, *, rebuild_topology, preview, **_kwargs):
        looks.append((rebuild_topology, preview))
        if len(looks) == 12:
            return current, outcomes.LookOutcome(room="area_0", pose_repeated=True)
        current.live.captures += 1
        return current, outcomes.LookOutcome(room="area_0")

    monkeypatch.setattr(
        engine.steps, "apply_typed", lambda _id, _action, _because, apply: apply(state)[1],
    )
    monkeypatch.setattr(
        engine.verbs, "rotate",
        lambda current, degrees: (current, outcomes.Rotated(degrees=degrees, heading=0.0)),
    )
    monkeypatch.setattr(engine.verbs, "look", look)
    monkeypatch.setattr(engine.verbs, "facing", lambda _state: math.pi)
    monkeypatch.setattr(engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(live_session, "latest_capture", lambda _episode_id: None)
    monkeypatch.setattr(live_session, "nodes_for", lambda _state, _ids: [])
    monkeypatch.setattr(live_session, "remember_pose", lambda _episode_id, _pose: None)

    engine.around_look("episode-1")

    assert looks == [(False, False)] * 10 + [(True, True), (False, False)]


def test_new_headings_count_captures_here_and_earlier_headings() -> None:
    state = SimpleNamespace(live=SimpleNamespace(
        position=[1.0, 0.0, 2.0],
        look_poses=[[1.0, 0.0, 2.0, 0.5], [3.0, 0.0, 2.0, 1.0], [1.0, 0.0, 2.0, 1.5, -30.0]],
    ))

    fresh = engine.verbs.new_headings(state, [0.5, 1.0, 1.5, 1.0, 0.5 + 2 * math.pi])

    assert fresh == [False, True, True, False, False]


@pytest.mark.parametrize("wrapped", [True, False])
async def test_play_stream_contains_the_action_reason(wrapped: bool) -> None:
    play_episode.llm_router.load_provider("codex")
    reason = "I will enter the kitchen area because the mug is likely to be there."
    fields = {"to": "area_0/1", "reason": reason}
    node = a11.AsyncNode.create("thoughts")

    class Parent:
        def __init__(self):
            self.logs = []

        def __getitem__(self, name):
            assert name == "thoughts"
            return node

        async def log(self, value, *, channel=None, metadata=None):
            self.logs.append((value, channel, metadata))

    class Store:
        async def record(self, history):
            pass

    async def interactions():
        yield llm.Interaction(
            role=llm.Role.ASSISTANT,
            action_calls=[a11.ActionMessage(id="walk-1", name="walk")],
            backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"codex"},
            content=[a11.to_chunk({
                "role": "assistant",
                "tool_calls": [{
                    "id": "walk-1",
                    "type": "function",
                    "function": {
                        "name": "walk",
                        "arguments": json.dumps({"request": fields} if wrapped else fields),
                    },
                }],
            })],
        )

    parent, pending = Parent(), {}
    async for interaction in interactions():
        await play_episode._observe(interaction, pending, parent)
    await node.close()
    assert [value async for value in node] == [reason + "\n\n"]
    assert types.call_fields(parent.logs[0][0])["to"] == "area_0/1"


async def test_conversation_draws_the_reasoning_a_turn_recorded(monkeypatch) -> None:
    """A model that reasons before every call records most of its turns as reasoning alone.
    `a11.sdk.presentation` builds a thought block from a live stream and a stored turn with
    nothing else draws as nothing, so the reasoning is read from what the backend wrote."""
    def claude(role: llm.Role, blocks: list[dict]) -> llm.Interaction:
        return llm.Interaction(
            role=role,
            backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code"},
            content=[a11.to_chunk({
                "role": "assistant" if role is llm.Role.ASSISTANT else "user",
                "content": blocks,
            })],
        )

    thinking = claude(llm.Role.ASSISTANT, [
        {"type": "thinking", "thinking": "The kitchen is the likeliest room.\n\n"},
    ])
    calling = claude(llm.Role.ASSISTANT, [
        {"type": "tool_use", "id": "toolu_1", "name": "step", "input": {}},
    ])
    for interaction in (thinking, calling):
        turn.adopt(interaction)
    saved = EpisodeStore.__new__(EpisodeStore)

    async def conversation(_episode_id):
        return [thinking, calling]

    monkeypatch.setattr(saved, "conversation", conversation)

    turns = await saved.presentation_turns("episode")

    assert [
        (block.kind, block.text or block.tool_name)
        for one in turns for block in one.blocks
    ] == [
        (store.presentation.BlockKind.THOUGHT, "The kitchen is the likeliest room."),
        (store.presentation.BlockKind.TOOL_RUN, "step"),
    ]


@pytest.mark.parametrize("backend", ["codex", "claude_code"])
async def test_conversation_skips_usage_only_provider_interactions(
    monkeypatch, backend,
) -> None:
    if backend == "codex":
        content = {"role": "assistant", "content": "done"}
    else:
        content = {
            "role": "assistant",
            "content": [{"type": "text", "text": "done"}],
        }
    visible = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: backend.encode()},
        content=[a11.to_chunk(content)],
    )
    usage = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: backend.encode()},
        usage_metadata=llm.UsageMetadata(
            input_tokens=120, output_tokens=30, total_tokens=150,
        ),
    )
    saved = EpisodeStore.__new__(EpisodeStore)

    async def conversation(_episode_id):
        return [visible, usage]

    monkeypatch.setattr(saved, "conversation", conversation)

    turns = await saved.presentation_turns("episode")

    assert [block.text for turn_ in turns for block in turn_.blocks] == ["done"]
    assert store.total_usage_of([visible, usage]).total_tokens == 150


async def test_reasoning_beside_a_call_is_drawn_ahead_of_it(monkeypatch) -> None:
    """One interaction carrying both draws its reasoning first, the way it was produced."""
    both = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code"},
        content=[a11.to_chunk({
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Try the hallway."},
                {"type": "tool_use", "id": "toolu_2", "name": "step", "input": {}},
            ],
        })],
    )
    turn.adopt(both)
    saved = EpisodeStore.__new__(EpisodeStore)

    async def conversation(_episode_id):
        return [both]

    monkeypatch.setattr(saved, "conversation", conversation)

    turns = await saved.presentation_turns("episode")

    assert len(turns) == 1
    assert [block.kind for block in turns[0].blocks] == [
        store.presentation.BlockKind.THOUGHT, store.presentation.BlockKind.TOOL_RUN,
    ]


async def test_conversation_preserves_model_reason_beside_tool_logs(monkeypatch) -> None:
    reason = "The couch and television suggest this is the living area."
    request = {"episode_id": "episode", "reason": reason}
    interaction = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"codex"},
        action_calls=[a11.ActionMessage(id="guess-1", name="guess")],
        content=[a11.to_chunk({
            "role": "assistant",
            "tool_calls": [{
                "id": "guess-1",
                "type": "function",
                "function": {
                    "name": "guess",
                    "arguments": json.dumps({"request": request, "nodes": []}),
                },
            }],
        })],
    )
    saved = EpisodeStore.__new__(EpisodeStore)

    async def conversation(_episode_id):
        return [interaction]

    monkeypatch.setattr(saved, "conversation", conversation)
    turns = await saved.presentation_turns("episode")
    block = next(block for turn in turns for block in turn.blocks if block.id == "guess-1")
    assert block.tool_arguments["request"]["reason"] == reason
    assert block.tool_name == "guess"


async def test_conversation_restores_nested_provider_tool_results(monkeypatch) -> None:
    result = llm.Interaction(
        role=llm.Role.USER,
        action_outputs={"rank-1": []},
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code"},
        content=[a11.to_chunk({
            "role": "user",
            "content": [{
                "type": "tool_result",
                "tool_use_id": "rank-1",
                "content": [{"type": "text", "text": '{"report":"rank reason"}'}],
            }],
        })],
    )
    saved = EpisodeStore.__new__(EpisodeStore)

    async def conversation(_episode_id):
        return [result]

    monkeypatch.setattr(saved, "conversation", conversation)

    turns = await saved.presentation_turns("episode")

    assert len(turns) == 1
    assert [(block.kind, block.id, block.text) for block in turns[0].blocks] == [
        (store.presentation.BlockKind.TOOL_RESULT, "rank-1", '{"report":"rank reason"}'),
    ]


async def test_a_tool_result_marked_as_an_error_presents_as_a_failure(monkeypatch) -> None:
    message = "INVALID_ARGUMENT: no observed reference 'door'; read nav_state.md"
    result = llm.Interaction(
        role=llm.Role.USER,
        action_outputs={"path-1": []},
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code"},
        content=[a11.to_chunk({
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "path-1", "content": message,
                 "is_error": True},
                {"type": "tool_result", "tool_use_id": "look-1", "content": "seen"},
            ],
        })],
    )
    saved = EpisodeStore.__new__(EpisodeStore)

    async def conversation(_episode_id):
        return [result]

    monkeypatch.setattr(saved, "conversation", conversation)

    turns = await saved.presentation_turns("episode")

    blocks = {block.id: block for turn_ in turns for block in turn_.blocks}
    assert blocks["path-1"].kind == store.presentation.BlockKind.ERROR
    assert blocks["path-1"].status.code == a11.StatusCode.INVALID_ARGUMENT
    assert blocks["path-1"].status.message == message
    assert blocks["look-1"].kind == store.presentation.BlockKind.TOOL_RESULT


async def _provider(emit) -> a11.Action:
    """One provider action whose handler is ``emit``, ready for `turn.run` to drive.

    Only ``interactions`` is read: `turn.run` owns that port, and a caller that offers tools
    finalizes ``tools`` and ``config`` itself.
    """
    async def handler(action: a11.Action) -> None:
        async for _ in action["interactions"]:
            pass
        await emit(action)

    call = a11.Action(play_episode.llm_router.INTERACT_WITH_LLM_SCHEMA, handler=handler)
    call.run()
    return call


async def test_a_turn_can_run_multiple_tool_rounds_to_a_selected_boundary() -> None:
    """A provider loop continues through two results, then leaves its next call unread."""
    async def emit(action: a11.Action) -> None:
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.ASSISTANT,
            action_calls=[a11.ActionMessage(id="call-1", name="step")],
        ))
        await action["new_interactions"].put(
            llm.Interaction(role=llm.Role.USER, action_outputs={"call-1": []})
        )
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.ASSISTANT,
            action_calls=[a11.ActionMessage(id="call-2", name="step")],
        ))
        await action["new_interactions"].put(
            llm.Interaction(role=llm.Role.USER, action_outputs={"call-2": []})
        )
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.ASSISTANT,
            action_calls=[a11.ActionMessage(id="call-3", name="step")],
        ))
        await action["text_output"].close()
        await action["thoughts"].close()
        await action["new_interactions"].close()
        await action["event_stream"].close()

    history: list[llm.Interaction] = []
    question = llm.Interaction(role=llm.Role.USER)

    result = await turn.run(
        await _provider(emit), history=history, question=question,
        stop_after=lambda _interaction: len(turn.called_in(history)) >= 2,
    )

    assert result.called == ["step", "step"]
    assert len(history) == 5
    assert history[0] is question
    assert [item.previous_interaction_id for item in history[1:]] == [
        item.id for item in history[:-1]
    ]

async def test_a_persistent_turn_feeds_the_conversation_without_usage_records() -> None:
    fed: list[llm.Interaction] = []

    async def handler(action: a11.Action) -> None:
        async for interaction in action["interactions"]:
            fed.append(interaction)
        await action["text_output"].close()
        await action["thoughts"].close()
        await action["new_interactions"].finalize(llm.Interaction(
            role=llm.Role.ASSISTANT, content=[a11.to_chunk("done")],
        ))
        await action["event_stream"].close()

    call = a11.Action(play_episode.llm_router.INTERACT_WITH_LLM_SCHEMA, handler=handler)
    call.run()
    history: list[llm.Interaction] = []
    for interaction in (
        llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk("opening")]),
        llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk("looked")]),
        llm.Interaction(
            role=llm.Role.ASSISTANT, usage_metadata=llm.UsageMetadata(input_tokens=10),
        ),
    ):
        turn.chain(history, interaction)
    question = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk("next")])

    await turn.run(call, history=history, question=question)

    assert [a11.from_chunk(item.content[0]) for item in fed] == ["opening", "looked", "next"]
    assert fed[1].previous_interaction_id == history[0].id
    assert history[2].previous_interaction_id == history[1].id
    assert len(history) == 5
    assert history[3] is question


async def test_every_task_of_an_episode_feeds_one_conversation() -> None:
    fed: list[llm.Interaction] = []

    async def handler(action: a11.Action) -> None:
        async for interaction in action["interactions"]:
            fed.append(interaction)
        await action["text_output"].close()
        await action["thoughts"].close()
        await action["new_interactions"].finalize(llm.Interaction(
            role=llm.Role.ASSISTANT, content=[a11.to_chunk("done")],
        ))
        await action["event_stream"].close()

    call = a11.Action(play_episode.llm_router.INTERACT_WITH_LLM_SCHEMA, handler=handler)
    call.run()
    history: list[llm.Interaction] = []
    task_turn = _task_turn("task: first", b"\xff\xd8goal")
    task_turn.system_instructions = [a11.to_chunk("prompt")]
    for interaction in (task_turn, _said("finished")):
        turn.chain(history, interaction)

    await turn.run(call, history=history, question=_task_turn("task: second"))

    assert [_text(item) for item in fed] == [
        "task: first\n\nreference image:", "finished", "task: second",
    ]
    assert fed[0].system_instructions and not fed[2].system_instructions
    # One conversation holds every image it was sent, the closed task's goal picture included.
    assert len(_images(fed[0])) == 2 and len(_images(history[0])) == 2
    assert len(history) == 4 and history[2].previous_interaction_id == history[1].id


def _said(text: str) -> llm.Interaction:
    return llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk({
        "role": "assistant", "content": [{"type": "text", "text": text}],
    })])


def _map_block() -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}


def _round(text: str) -> llm.Interaction:
    """A round turn carrying ``text`` and a map."""
    return turn.tagged(llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user", "content": [{"type": "text", "text": text}, _map_block()],
    })]), turn.ROUND)


def _task_turn(text: str, goal: bytes = b"") -> llm.Interaction:
    return turn.with_goal_image(turn.tagged(_round(text), turn.TASK), goal)


def _text(interaction: llm.Interaction) -> str:
    value = a11.from_chunk(interaction.content[0])
    if isinstance(value, str):
        return value
    return "".join(block.get("text", "") for block in value["content"]
                   if block.get("type") == "text")


def test_every_map_and_goal_picture_of_the_conversation_stays() -> None:
    history: list[llm.Interaction] = []
    for interaction in (_task_turn("task: image goal", b"\xff\xd8goal"), _said("move"),
                        _round("round 2"), _said("move"), _round("round 3")):
        turn.chain(history, interaction)

    fed = turn.provider_context(history)

    assert [_media(image) for image in _images(fed[0])] == [
        "image/png", "image/jpeg",
    ]
    assert _images(fed[2]) == [_map_block()] and _images(fed[4]) == [_map_block()]

    turn.chain(history, _said("finish"))
    turn.chain(history, _task_turn("task: object goal"))
    after = turn.provider_context(history)
    assert len(_images(after[0])) == 2 and _images(after[-1]) == [_map_block()]


def test_a_reveal_frame_stays_in_the_conversation() -> None:
    frame = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                         "data": "BB"}}
    revealed = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "r1", "content": [frame]}],
    })])
    history: list[llm.Interaction] = []
    for interaction in (_round("round 1"), _said("reveal"), revealed, _round("round 2")):
        turn.chain(history, interaction)
    assert _count(turn.provider_context(history)[2]) == 1

    for interaction in (_said("move"), _round("round 3")):
        turn.chain(history, interaction)
    assert _count(turn.provider_context(history)[2]) == 1


def _count(interaction: llm.Interaction) -> int:
    blocks = a11.from_chunk(interaction.content[0])["content"]
    return sum(1 for block in blocks for item in block.get("content", [])
               if item.get("type") == "image")


def _long_play(rounds: int) -> list[llm.Interaction]:
    history: list[llm.Interaction] = []
    task_turn = _task_turn("task: find a mug", b"\xff\xd8goal")
    task_turn.system_instructions = [a11.to_chunk("prompt")]
    turn.chain(history, task_turn)
    for number in range(1, rounds):
        reply = _said(f"reply {number}")
        reply.backend_specific_metadata = {"thread_id": b"old", llm.BACKEND_METADATA_KEY: b"codex"}
        turn.chain(history, reply)
        turn.chain(history, _round(f"round {number + 1} " + "x" * 2000))
    return history


def test_summary_keeps_the_latest_rounds_the_goal_and_the_map() -> None:
    history = _long_play(8)
    point = turn.summary_point(history)
    rounds = [index for index, item in enumerate(history) if turn._is_round_turn(item)]
    assert point == rounds[-turn.KEEP_ROUNDS]
    before = turn.context_tokens(history)

    turn.chain(history, turn.summary_request())
    turn.chain(history, turn.tagged(_said("searched A0 and A1; plan F2"), turn.SUMMARY_EXCHANGE))
    turn.chain(history, turn.summary_turn("searched A0 and A1; plan F2", point))
    fed = turn.provider_context(history)

    assert len(fed) == len(history[point:]) - 3
    first = _text(fed[0])
    assert first.startswith("summary of earlier rounds:\nsearched A0 and A1; plan F2")
    assert "round 5" in first and first.endswith("task: find a mug\n\nreference image:")
    assert fed[0].system_instructions == history[0].system_instructions
    # The kept round's own map and the task's goal picture; the task turn's map stays behind.
    assert [_media(image) for image in _images(fed[0])] == [
        "image/png", "image/jpeg",
    ]
    assert _images(fed[-1]) == [_map_block()]
    assert not any("thread_id" in item.backend_specific_metadata for item in fed)
    assert all(turn.SUMMARY_REQUEST not in _text(item) for item in fed)
    assert turn.context_tokens(history) < before
    # The record keeps every round, the exchange and the summary for replay.
    assert len(history) == 15 + 3 and turn.summary_point(history) is None


def test_summary_waits_for_enough_rounds() -> None:
    assert turn.summary_point(_long_play(turn.KEEP_ROUNDS)) is None
    assert turn.summary_point(_long_play(turn.KEEP_ROUNDS + 1)) is not None


def test_summary_starts_at_a_share_of_the_context_window() -> None:
    assert turn.summary_at(65_536) == int(turn.SUMMARY_SHARE * 65_536)


def test_summary_starts_at_the_compaction_size_without_a_smaller_window() -> None:
    assert turn.summary_at(None) == types.COMPACT_TOKENS
    assert turn.summary_at(1_000_000) == types.COMPACT_TOKENS


def test_the_context_estimate_counts_each_image() -> None:
    blocks = [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}},
        {"type": "input_image", "image_url": "data:image/jpeg;base64,AA"},
    ]
    chunk = a11.to_chunk({"role": "user", "content": [{"type": "text", "text": ""}, *blocks]})

    assert turn._image_count(a11.from_chunk(chunk)) == 2


def test_a_round_context_reads_the_reported_input_of_one_request() -> None:
    history = _long_play(8)
    one = turn.TurnResult(interactions=[_said("move")],
                          usage=store.TokenUsage(input_tokens=12_345, output_tokens=10))
    assert turn.context_size(history, one) == (12_345, True)
    silent = turn.TurnResult(interactions=[_said("move")])
    assert turn.context_size(history, silent) == (turn.context_tokens(history), False)


def test_a_round_context_reads_the_last_reported_input_of_several_requests() -> None:
    history = _long_play(8)

    def reply(fresh: int, cached: int) -> llm.Interaction:
        said = _said("reveal")
        said.usage_metadata = llm.UsageMetadata(
            input_tokens=fresh, cached_input_tokens=cached, output_tokens=10,
        )
        return said

    def result() -> llm.Interaction:
        return llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk("x")])

    two = turn.TurnResult(interactions=[reply(1_339, 2_816), result(), reply(869, 4_096)])
    assert turn.context_size(history, two) == (4_965, True)
    partly = turn.TurnResult(interactions=[reply(1_339, 2_816), result(), _said("move")])
    assert turn.context_size(history, partly) == (turn.context_tokens(history), False)


def test_the_provider_context_keeps_every_image() -> None:
    source = {"type": "base64", "media_type": "image/png", "data": "AA"}
    image = {"type": "image", "source": source}
    first = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "c1", "content": [image]}],
    })])
    ollama = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user", "content": "frames", "images": ["AA"],
    })])
    text = llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk("walked")])
    latest = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user", "content": [{"type": "text", "text": "map"}, image],
    })])
    history: list[llm.Interaction] = []
    for interaction in (first, ollama, text, latest):
        turn.chain(history, interaction)

    fed = turn.provider_context(history)

    assert a11.from_chunk(fed[0].content[0])["content"][0]["content"] == [image]
    assert a11.from_chunk(fed[1].content[0])["images"] == ["AA"]
    assert fed[2].content is text.content
    assert a11.from_chunk(fed[3].content[0])["content"][1] == image
    assert a11.from_chunk(first.content[0])["content"][0]["content"] == [image]


def _goal_turn(text: str) -> llm.Interaction:
    opened = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user", "content": [{"type": "text", "text": text}],
    })])
    return turn.with_goal_image(opened, b"\xff\xd8goal")


def _images(interaction: llm.Interaction) -> list[dict]:
    blocks = a11.from_chunk(interaction.content[0])["content"]
    return [block for block in blocks if block.get("type") == "image"]


def _media(image: dict) -> str:
    """An image block's media type: a neutral part's, or an Anthropic block's source's."""
    return image.get("mime_type") or image["source"]["media_type"]


def test_a_goal_picture_reaches_the_openai_route() -> None:
    conversation = interact_with_gpt.chat.Conversation(llm.Backend.GPT)
    conversation.feed_next_interaction(_goal_turn("task 1"))

    fed = interact_with_gpt._responses_input(conversation.messages)

    assert [part["type"] for part in fed[0]["content"]][-1] == "input_image"


def test_the_provider_context_keeps_the_task_in_plays_goal_image() -> None:
    frame = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA"}}
    opened = _goal_turn("task 1")
    first = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user", "content": [{"type": "text", "text": "look"}, frame],
    })])
    latest = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user", "content": [{"type": "text", "text": "verify"}, frame],
    })])
    history: list[llm.Interaction] = []
    for interaction in (opened, first, latest):
        turn.chain(history, interaction)

    fed = turn.provider_context(history)

    assert a11.from_chunk(fed[0].content[0])["content"][1]["text"] == "\n\nreference image:"
    assert _media(_images(fed[0])[0]) == "image/jpeg"
    assert _images(fed[1]) == [frame] and _images(fed[2]) == [frame]


def test_a_closed_tasks_goal_image_stays_in_its_conversation() -> None:
    history: list[llm.Interaction] = []
    for interaction in (_goal_turn("task 1"), _goal_turn("task 2")):
        turn.chain(history, interaction)

    whole = turn.provider_context(history)
    sliced = turn.provider_context(history[1:])

    assert len(_images(whole[0])) == 1 and len(_images(whole[1])) == 1
    assert [len(_images(interaction)) for interaction in sliced] == [1]


def test_a_turn_without_a_goal_image_is_left_untagged() -> None:
    opened = llm.Interaction(role=llm.Role.USER, content=[a11.to_chunk({
        "role": "user", "content": [{"type": "text", "text": "task"}],
    })])

    assert turn.with_goal_image(opened, b"") is opened
    assert turn.GOAL_IMAGE not in opened.backend_specific_metadata


async def test_a_tool_free_turn_reads_the_call_to_its_end() -> None:
    async def emit(action: a11.Action) -> None:
        await action["text_output"].put("go ")
        await action["text_output"].finalize("television")
        await action["thoughts"].close()
        await action["new_interactions"].finalize(llm.Interaction(role=llm.Role.ASSISTANT))
        await action["event_stream"].close()

    history: list[llm.Interaction] = []

    result = await turn.run(
        await _provider(emit), history=history, question=llm.Interaction(role=llm.Role.USER)
    )

    assert result.text == "go television"
    assert result.called == []
    assert len(history) == 2


async def test_a_round_keeps_a_reply_that_called_nothing() -> None:
    """A reply naming no tool publishes its interaction after the text port closes, and one
    round ends on its results. The turn reads the call to its end where no result arrives, so
    what the model said is in the conversation rather than lost to the round boundary."""
    async def emit(action: a11.Action) -> None:
        await action["text_output"].finalize("I will look around first.")
        await action["thoughts"].close()
        # The backend publishes the assistant turn after the stream it was assembled from.
        await asyncio.sleep(0.05)
        await action["new_interactions"].finalize(
            llm.Interaction(role=llm.Role.ASSISTANT, model="a-model")
        )
        await action["event_stream"].close()

    history: list[llm.Interaction] = []
    question = llm.Interaction(id="episode#episode-1#1", role=llm.Role.USER)

    result = await turn.run(
        await _provider(emit), history=history, question=question, one_round=True,
    )

    assert result.text == "I will look around first."
    assert result.called == []
    assert [interaction.role for interaction in history] == [llm.Role.USER, llm.Role.ASSISTANT]


def test_the_chat_presents_each_round_prompt_without_system_instructions() -> None:
    def prompt(text: str) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.USER,
            system_instructions=[a11.to_chunk("system prompt")],
            content=[a11.to_chunk({"role": "user", "content": [{"type": "text", "text": text}]})],
        )

    history: list[llm.Interaction] = []
    for interaction in (
        prompt("round one"),
        llm.Interaction(role=llm.Role.ASSISTANT, content=[a11.to_chunk({
            "role": "assistant", "content": [{"type": "text", "text": "looking"}],
        })]),
        prompt("round two"),
    ):
        turn.chain(history, interaction)

    texts = [block.text for row in store._present(history) for block in row.blocks]
    assert texts == ["round one", "looking", "round two"]


def test_a_backend_s_own_tool_calls_are_recorded_structurally() -> None:
    """`a11.sdk.presentation` draws a tool run from `action_calls`, so an interaction carrying
    its calls only in native content contributes no block and the conversation view shows the
    model nothing. `adopt` writes what `lifecycle` reads onto the interaction."""
    from a11.sdk import presentation

    native = llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code"},
        content=[a11.to_chunk({
            "role": "assistant",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "step", "input": {}}],
        })],
    )
    assert not presentation.present_interaction(native).blocks

    turn.adopt(native)

    assert [call.name for call in native.action_calls] == ["step"]
    drawn = presentation.present_interaction(native).blocks
    assert [block.kind for block in drawn] == [presentation.BlockKind.TOOL_RUN]
    assert drawn[0].tool_name == "step"


def test_a_backend_s_own_tool_results_are_recorded_structurally() -> None:
    native = llm.Interaction(
        role=llm.Role.USER,
        backend_specific_metadata={llm.BACKEND_METADATA_KEY: b"claude_code"},
        content=[a11.to_chunk({
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": "ok"}],
        })],
    )

    turn.adopt(native)

    assert list(native.action_outputs) == ["toolu_1"]


async def test_a_round_relays_its_verb_logs_before_it_returns() -> None:
    """The actions pane groups a verb's lines by the call id they carry, so a round ends on
    its relayed lines rather than on the interaction that closed it."""
    source = a11.AsyncNode.create("log")
    received: list[object] = []

    class Parent:
        async def log(self, chunk: object) -> None:
            received.append(chunk)

    relay = asyncio.create_task(turn.relay_logs(source, Parent()))
    await source.put("look episode-1: 3 objects revealed")
    await source.close()

    await turn.drain_logs(relay)

    assert len(received) == 1 and relay.done()


async def test_a_round_ends_on_native_tool_results_too() -> None:
    """Claude Code carries a round's results as content blocks rather than action outputs."""
    async def emit(action: a11.Action) -> None:
        backend = {llm.BACKEND_METADATA_KEY: str(llm.Backend.CLAUDE_CODE).encode()}
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.ASSISTANT,
            backend_specific_metadata=backend,
            content=[a11.to_chunk({"role": "assistant", "content": [
                {"type": "tool_use", "id": "call-1", "name": "step", "input": {}},
            ]})],
        ))
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.USER,
            backend_specific_metadata=backend,
            content=[a11.to_chunk({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-1", "content": "seen"},
            ]})],
        ))
        await action["text_output"].close()
        await action["thoughts"].close()
        await action["new_interactions"].close()
        await action["event_stream"].close()

    history: list[llm.Interaction] = []
    recorded: list[int] = []

    async def observe(_interaction: llm.Interaction) -> None:
        recorded.append(len(history))

    result = await turn.run(
        await _provider(emit),
        history=history,
        question=llm.Interaction(role=llm.Role.USER),
        one_round=True,
        on_interaction=observe,
    )

    assert result.called == ["step"]
    assert len(history) == 3
    # Each interaction is in the conversation when the callback reads it, so a dashboard sees
    # the round while its tools are still running.
    assert recorded == [2, 3]


_CLAUDE_CODE = {
    llm.BACKEND_METADATA_KEY: str(llm.Backend.CLAUDE_CODE).encode(), "session_id": b"s-1",
}


async def _claude_code_round(action: a11.Action, calls: tuple[str, ...] = ("call-1",)) -> None:
    """One Claude Code reply calling ``calls``, and one interaction per result."""
    await action["new_interactions"].put(llm.Interaction(
        role=llm.Role.ASSISTANT,
        backend_specific_metadata={**_CLAUDE_CODE, "message_usage": b'{"output_tokens": 4}'},
        content=[a11.to_chunk({"role": "assistant", "content": [
            {"type": "tool_use", "id": call, "name": "move", "input": {}} for call in calls
        ]})],
    ))
    for call in calls:
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.USER,
            backend_specific_metadata={**_CLAUDE_CODE, llm.TOOL_LOGS_METADATA_KEY: b"{}"},
            content=[a11.to_chunk({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call, "content": "seen"},
            ]})],
        ))


async def _claude_code_result(action: a11.Action, subtype: str) -> None:
    """The roll-up and the result event a Claude Code call sends as it ends, then its failure
    as A11 reports an error result."""
    await action["event_stream"].put({"type": "result_message", "subtype": subtype})
    model_usage = {"claude-opus-5-5": {
        "inputTokens": 3, "outputTokens": 900, "cacheReadInputTokens": 5000,
        "cacheCreationInputTokens": 100, "thinkingTokens": 700,
    }}
    reporter = a11_usage.UsageReporter(action, "claude_code", "claude-opus-5-5")
    await reporter.report(
        llm.UsageMetadata(
            input_tokens=3, output_tokens=900, cached_input_tokens=5000,
            cache_write_tokens=100, reasoning_tokens=700, usage_scope="turn",
        ),
        {"usage": {"output_tokens": 900}, "model_usage": model_usage},
        source_id="s-1",
    )
    raise a11.Status(
        code=a11.StatusCode.INTERNAL, message=f"The Claude Code session ended with {subtype}.",
    ).to_exception()


async def test_a_claude_code_round_ends_itself_after_one_model_turn() -> None:
    """The CLI ends a call after one model turn's tool results with its usage roll-up and an
    `error_max_turns` result. The turn reads every result of the reply, records the roll-up and
    leaves the call to end rather than cancelling it. A recording slower than the call's end
    loses no result to the text port failing first."""
    cancelled: list[bool] = []

    async def record(_interaction: llm.Interaction) -> None:
        await asyncio.sleep(0.05)

    async def emit(action: a11.Action) -> None:
        try:
            await _claude_code_round(action, ("call-1", "call-2"))
            await asyncio.sleep(0.05)
            await _claude_code_result(action, turn.MAX_TURNS)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    history: list[llm.Interaction] = []
    result = await turn.run(
        await _provider(emit), history=history,
        question=llm.Interaction(role=llm.Role.USER), one_round=True, on_interaction=record,
    )

    assert not cancelled
    assert [len(turn.lifecycle(item)[1]) for item in history[2:4]] == [1, 1]
    assert result.called == ["move", "move"]
    rollup = history[-1]
    assert rollup.usage_metadata.output_tokens == 900
    assert rollup.usage_metadata.reasoning_tokens == 700
    metadata = rollup.backend_specific_metadata
    assert metadata["session_id"] == b"s-1" and llm.TOOL_LOGS_METADATA_KEY not in metadata
    assert json.loads(metadata[turn.MODEL_USAGE])["claude-opus-5-5"]["thinkingTokens"] == 700
    assert result.usage.output_tokens == 900
    # A11 reads the roll-up from the interaction kept before it when the session resumes.
    fed = turn.provider_context([*history, llm.Interaction(role=llm.Role.USER, content=[
        a11.to_chunk({"role": "user", "content": [{"type": "text", "text": "next"}]}),
    ])])
    assert fed[-2].backend_specific_metadata[turn.MODEL_USAGE] == metadata[turn.MODEL_USAGE]


async def test_a_cancelled_codex_turn_keeps_its_round_and_the_usage_reported_within_the_wait(
    monkeypatch,
) -> None:
    """Each interaction is recorded as it arrives. A turn cancelled mid-round waits for the
    request in flight to report its usage, records it, and raises the cancellation."""
    monkeypatch.setattr(turn, "CANCEL_USAGE_S", 2.0)
    monkeypatch.setattr(turn, "TERMINAL_USAGE_S", 0.05)
    codex = {llm.BACKEND_METADATA_KEY: b"codex", "thread_id": b"t"}
    arrived = asyncio.Event()

    async def emit(action: a11.Action) -> None:
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.ASSISTANT, backend_specific_metadata=dict(codex),
            action_calls=[a11.ActionMessage(id="call-1", name="move")],
        ))
        await asyncio.sleep(0.3)
        await action["event_stream"].put(_usage_event("codex", 1, llm.UsageMetadata(
            input_tokens=100, output_tokens=40, reasoning_tokens=25,
        ), {"thread_snapshot": {"total": {"inputTokens": 100}}}))
        await asyncio.sleep(30)

    recorded: list[llm.Interaction] = []

    async def record(interaction: llm.Interaction) -> None:
        recorded.append(interaction)
        arrived.set()

    history: list[llm.Interaction] = []
    running = asyncio.create_task(turn.run(
        await _provider(emit), history=history,
        question=llm.Interaction(role=llm.Role.USER, backend_specific_metadata=dict(codex)),
        one_round=True, on_interaction=record,
    ))
    await arrived.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running

    assert [item.action_calls[0].name for item in recorded[:1]] == ["move"]
    assert recorded[-1] is history[-1]
    usage = store.total_usage_of(history)
    assert (usage.output_tokens, usage.reasoning_tokens) == (40, 25)


def _codex_started(call_id: str) -> dict:
    """The app-server message starting one MCP tool call."""
    return {"method": "item/started", "params": {"item": {
        "type": "mcpToolCall", "id": call_id, "server": "a11_actions", "tool": "move",
    }}}


@pytest.mark.parametrize("settled_first", [False, True])
async def test_a_codex_round_waits_for_every_call_of_its_reply(monkeypatch, settled_first) -> None:
    """A Codex reply's second call can start after its first call's result. The round ends once
    the reply's usage report has arrived and every call it started has a result, and the next
    reply's call is not read."""
    monkeypatch.setattr(turn, "TERMINAL_USAGE_S", 0.05)
    codex = {llm.BACKEND_METADATA_KEY: b"codex", "thread_id": b"t"}

    def called(call_id: str) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.ASSISTANT, backend_specific_metadata=dict(codex),
            action_calls=[a11.ActionMessage(id=call_id, name="move")],
        )

    def answered(call_id: str) -> llm.Interaction:
        return llm.Interaction(
            role=llm.Role.USER, backend_specific_metadata=dict(codex),
            action_outputs={call_id: []},
        )

    async def emit(action: a11.Action) -> None:
        events, interactions = action["event_stream"], action["new_interactions"]
        await events.put({"method": "turn/started", "params": {"turn": {"id": "u"}}})
        await events.put(_codex_started("call-1"))
        await interactions.put(called("call-1"))
        if settled_first:
            await events.put(_codex_started("call-2"))
            await events.put({"method": "thread/tokenUsage/updated"})
            await interactions.put(called("call-2"))
            await asyncio.sleep(0.05)
        await interactions.put(answered("call-1"))
        await asyncio.sleep(0.05)
        if not settled_first:
            await events.put(_codex_started("call-2"))
            await interactions.put(called("call-2"))
            await events.put({"method": "thread/tokenUsage/updated"})
        await asyncio.sleep(0.05)
        await interactions.put(answered("call-2"))
        await asyncio.sleep(0.05)
        await events.put(_codex_started("call-3"))
        await interactions.put(called("call-3"))
        await asyncio.sleep(30)

    history: list[llm.Interaction] = []
    question = llm.Interaction(role=llm.Role.USER, backend_specific_metadata=dict(codex))
    result = await turn.run(
        await _provider(emit), history=history, question=question,
        stop_after=lambda _interaction: not turn.pending_calls(history[1:]),
    )

    assert result.called == ["move", "move"]
    assert not turn.pending_calls(result.interactions)
    assert [item.action_calls[0].id for item in history if item.action_calls] == [
        "call-1", "call-2",
    ]


def test_codex_messages_count_the_turn_s_started_calls() -> None:
    reported = turn.Reported()
    reported._codex_message(_codex_started("old"))
    reported._codex_message({"method": "turn/started"})
    reported._codex_message(_codex_started("call-1"))
    reported._codex_message({"method": "item/started", "params": {"item": {"type": "reasoning"}}})
    assert (reported.calls, reported.settled.is_set()) == (1, False)
    reported._codex_message({"method": "thread/tokenUsage/updated"})
    assert reported.settled.is_set()
    reported._codex_message(_codex_started("call-2"))
    assert (reported.calls, reported.settled.is_set()) == (2, False)


async def test_a_claude_code_call_failing_otherwise_fails_the_turn() -> None:
    async def emit(action: a11.Action) -> None:
        await _claude_code_round(action)
        await asyncio.sleep(0.05)
        await _claude_code_result(action, "error_during_execution")

    with pytest.raises(a11.status.StatusException):
        await turn.run(
            await _provider(emit), history=[],
            question=llm.Interaction(role=llm.Role.USER), one_round=True,
        )


class _Child:
    """A stand-in for a CLI child the SDK transport tracks."""

    def __init__(self) -> None:
        self.returncode: int | None = None
        self.terminated = asyncio.Event()

    def terminate(self) -> None:
        self.returncode = -15
        self.terminated.set()


@pytest.mark.parametrize("exits", [True, False])
async def test_a_claude_code_call_that_does_not_end_has_its_cli_terminated(
    monkeypatch: pytest.MonkeyPatch, exits: bool,
) -> None:
    """A call still running after its round's results has its CLI child terminated; the
    call is cancelled only where it outlasts that too."""
    monkeypatch.setattr(turn, "CLAUDE_CODE_END_S", 0.1)
    monkeypatch.setattr(turn.claude_cli, "_ACTIVE_CHILDREN", set())
    child, cancelled = _Child(), []

    async def emit(action: a11.Action) -> None:
        turn.claude_cli._ACTIVE_CHILDREN.add(child)
        await _claude_code_round(action)
        try:
            if exits:
                await child.terminated.wait()
            else:
                await asyncio.sleep(60)
        except asyncio.CancelledError:
            cancelled.append(True)
            raise
        for port in ("text_output", "thoughts", "new_interactions", "event_stream"):
            await action[port].close()

    result = await turn.run(
        await _provider(emit), history=[],
        question=llm.Interaction(role=llm.Role.USER), one_round=True,
    )

    assert child.terminated.is_set()
    assert cancelled == ([] if exits else [True])
    assert result.called == ["move"]


async def test_a_claude_code_round_waits_for_a_call_streamed_in_after_its_boundary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The CLI runs a reply's calls as they stream in, so a walk the reply names after the
    boundary's result can outlast `turn.CLAUDE_CODE_END_S`; the CLI is left to end itself."""
    monkeypatch.setattr(turn, "CLAUDE_CODE_END_S", 0.1)
    monkeypatch.setattr(turn.claude_cli, "_ACTIVE_CHILDREN", set())
    child = _Child()

    async def emit(action: a11.Action) -> None:
        turn.claude_cli._ACTIVE_CHILDREN.add(child)
        await _claude_code_round(action, ("call-1",))
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.ASSISTANT, backend_specific_metadata=dict(_CLAUDE_CODE),
            content=[a11.to_chunk({"role": "assistant", "content": [
                {"type": "tool_use", "id": "call-2", "name": "move", "input": {}},
            ]})],
        ))
        await asyncio.sleep(0.35)
        await action["new_interactions"].put(llm.Interaction(
            role=llm.Role.USER,
            backend_specific_metadata={**_CLAUDE_CODE, llm.TOOL_LOGS_METADATA_KEY: b"{}"},
            content=[a11.to_chunk({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": "call-2", "content": "arrived"},
            ]})],
        ))
        await asyncio.sleep(0.05)
        await _claude_code_result(action, turn.MAX_TURNS)

    result = await turn.run(
        await _provider(emit), history=[],
        question=llm.Interaction(role=llm.Role.USER), one_round=True,
    )

    assert not child.terminated.is_set()
    assert result.called == ["move", "move"]
    assert not turn.pending_calls(result.interactions)


async def test_a_round_reports_the_verbs_its_step_composed(monkeypatch) -> None:
    """A11 relays a tool call's child logs under that call's name, so the pane reads the verbs
    a `step` composed from the episode's own record instead."""
    from agent.state import EpisodeState, GraphState, StepRecord

    state = EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=0,
        location="room-a",
        graph=GraphState(location="room-a", log=[
            StepRecord(action="finish", result="ended", steps=1, at=1.0, location="room-a"),
            StepRecord(action="guess", result="kitchen claimed", steps=0, at=2.0, location="room-a"),
            StepRecord(action="walk", result="walked 3.2 m", steps=0, at=3.0, location="room-b"),
            StepRecord(action="look", result="3 objects", steps=1, at=4.0, location="room-b"),
        ]),
    )
    monkeypatch.setattr(play_episode.engine, "load_state", lambda _episode_id: state)

    class Parent:
        def __init__(self) -> None:
            self.cards: list[tuple[object, dict[str, str]]] = []

        async def log(self, value, *, channel=None, metadata=None) -> None:
            self.cards.append((value, metadata or {}))

    parent = Parent()

    # The model called `finish` itself, so only the composed verbs are reported here.
    named = await play_episode._report_verbs(parent, "episode-1", 0, ["finish"])

    assert named == ["guess", "walk", "look"]
    assert [card[1]["a11-child-action"] for card in parent.cards] == [
        "guess", "guess", "walk", "walk", "look", "look",
    ]
    assert len({card[1]["a11-child-call-id"] for card in parent.cards}) == 3


async def test_play_verbs_in_one_reply_run_in_the_order_they_started() -> None:
    order: list[str] = []

    @turn.in_order
    async def walking(_action) -> None:
        await asyncio.sleep(0.05)
        order.append("walk")

    @turn.in_order
    async def finishing(_action) -> None:
        order.append("finish")

    await asyncio.gather(walking(None), finishing(None))

    assert order == ["walk", "finish"]

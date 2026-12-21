"""The model-play query guard scopes repeats to one episode revision."""

from pathlib import Path
from types import SimpleNamespace

import a11
import pytest
from a11 import status as a11_status
from pydantic import BaseModel

from agent import types
from agent.actions import repeats
from agent.episode import points
from agent.episode.session import EpisodeSession


class Request(BaseModel):
    episode_id: str
    category: str = ""


def test_an_identical_query_is_refused_until_the_revision_changes(monkeypatch):
    state = SimpleNamespace(episode_id="episode", revision=3)
    monkeypatch.setattr(repeats.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(repeats.engine, "count_tool_call", lambda *_args: None)
    request = Request(episode_id="episode", category="chair")

    with repeats.reject_repeats():
        with repeats.once("query", request):
            pass
        with pytest.raises(a11_status.StatusException) as failure:
            with repeats.once("query", request):
                pass
        assert failure.value.status.code == a11.StatusCode.FAILED_PRECONDITION
        assert "reuse its result" in failure.value.status.message
        assert "revision" not in failure.value.status.message

        state.revision += 1
        with repeats.once("query", request):
            pass


def test_distinct_queries_and_a_failed_query_remain_available(monkeypatch):
    state = SimpleNamespace(episode_id="episode", revision=3)
    monkeypatch.setattr(repeats.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(repeats.engine, "count_tool_call", lambda *_args: None)

    with repeats.reject_repeats():
        with repeats.once("query", Request(episode_id="episode", category="chair")):
            pass
        with repeats.once("query", Request(episode_id="episode", category="sofa")):
            pass
        with pytest.raises(ValueError):
            with repeats.once("rank", Request(episode_id="episode")):
                raise ValueError("query failed")
        with repeats.once("rank", Request(episode_id="episode")):
            pass


def test_direct_query_calls_are_not_guarded(monkeypatch):
    state = SimpleNamespace(episode_id="episode", revision=3)
    monkeypatch.setattr(repeats.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(repeats.engine, "count_tool_call", lambda *_args: None)
    request = Request(episode_id="episode", category="chair")

    with repeats.once("query", request):
        pass
    with repeats.once("query", request):
        pass


async def test_the_guard_reaches_session_action_tasks(monkeypatch):
    state = SimpleNamespace(revision=3, live=SimpleNamespace(reveal=False, perception="detector"),
                            setting=types.AgentSettings())
    monkeypatch.setattr(repeats.engine, "episode_dir", lambda _episode_id: Path("."))
    monkeypatch.setattr(repeats.engine, "load_state", lambda _episode_id: state)
    monkeypatch.setattr(repeats.engine, "count_tool_call", lambda *_args: None)
    monkeypatch.setattr(repeats.engine, "record_read", lambda *_args: None)
    route = types.FloorRoute(revision=3, source="here", target="A0", floor_index=0,
                             status="reachable", distance_m=1.0)
    monkeypatch.setattr(repeats.engine, "visible_route", lambda *_args, **_kwargs: route)
    monkeypatch.setattr(points, "resolve", lambda _state, text: types.Target(
        kind="area", ref=text, point=[0.0, 0.0, 0.0], area="raw",
    ))
    monkeypatch.setattr(points, "route_ref", lambda _state, target: target.ref)
    session = EpisodeSession("episode", actions=["path"])

    with repeats.reject_repeats():
        first = await session.call_ports("path", request={"to": ["A0"], "reason": "measure"})
        assert first["result"].routes[0].route.revision == 3
        assert first["report"] == "A0 route=1.0m"
        with pytest.raises(a11_status.StatusException) as failure:
            await session.call_ports("path", request={"to": ["A0"], "reason": "measure"})
    assert failure.value.status.code == a11.StatusCode.FAILED_PRECONDITION

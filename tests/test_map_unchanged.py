"""A round turn sends the map only when it changed, and the feed keeps the latest one sent."""

from __future__ import annotations

import pytest
from a11.sdk import llm

from agent import types
from agent.episode import text_map
from agent import state as models
from agent.actions import play_episode, turn


def _images(interaction: llm.Interaction) -> int:
    return sum(
        part.type == llm.NormalizedContentType.IMAGE
        for part in llm.normalize_interaction(interaction).parts
    )


def _text(interaction: llm.Interaction) -> str:
    return " ".join(part.text or "" for part in llm.normalize_interaction(interaction).parts)


@pytest.fixture
def drawn(monkeypatch: pytest.MonkeyPatch) -> list[bytes]:
    maps = [b"\x89PNG one"]
    monkeypatch.setattr(play_episode, "semantic_map", lambda *_a: (maps[-1], None))
    monkeypatch.setattr(
        text_map, "round_text", lambda *_a, **_k: ("pose @(0.0,0.0)", text_map.Shown()),
    )
    return maps


def test_an_unchanged_map_is_not_sent_again(drawn: list[bytes]) -> None:
    view = types.RoundView()
    first, shown = play_episode.round_turn("ep", None, view)
    again, kept = play_episode.round_turn("ep", None, view, shown=shown)
    drawn.append(b"\x89PNG two")
    changed, _ = play_episode.round_turn("ep", None, view, shown=kept)

    assert _images(first) == 1 and shown.map
    assert _images(again) == 0 and play_episode.MAP_UNCHANGED_LINE in _text(again)
    assert kept.map == shown.map
    assert _images(changed) == 1 and play_episode.MAP_UNCHANGED_LINE not in _text(changed)


def test_the_feed_keeps_the_latest_map_sent(drawn: list[bytes]) -> None:
    view = types.RoundView()
    history: list[llm.Interaction] = []
    first, shown = play_episode.round_turn("ep", None, view)
    turn.chain(history, first)
    turn.chain(history, llm.Interaction(role=llm.Role.ASSISTANT, content=[]))
    for _ in range(3):
        later, shown = play_episode.round_turn("ep", None, view, shown=shown)
        turn.chain(history, later)

    fed = turn.provider_context(history)

    assert [_images(item) for item in fed if turn._is_round_turn(item)] == [1, 0, 0, 0]


def test_a_detect_that_adds_a_word_ends_the_round() -> None:
    started = models.EpisodeState(
        dataset="HM3D-Live",
        house="h",
        seed=1,
        graph=models.GraphState(location="a"),
    )
    latest = started.model_copy(deep=True)
    assert not play_episode._round_is_complete(started, latest)
    latest.live.detected = ["carpet"]
    assert play_episode._round_is_complete(started, latest)

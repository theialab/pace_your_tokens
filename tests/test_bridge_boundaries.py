"""The baseline bridge marks where each closed subtask's slice of the conversation ends."""

from __future__ import annotations

import json
from pathlib import Path

from a11.sdk import llm

from baselines import container


def _bridge(out: Path) -> container.Bridge:
    return container.Bridge("ep", {}, out / "marker.json", {}, out)


def _write(out: Path, lines: list[dict]) -> None:
    (out / "trajectory_k.jsonl").write_text("".join(json.dumps(line) + "\n" for line in lines))


def _ask(bridge: container.Bridge) -> None:
    """One answered call, as `Bridge._chat` records it after counting the closed subtasks."""
    bridge._mark_closed()
    bridge.history.extend([llm.Interaction(role=llm.Role.USER), llm.Interaction(role=llm.Role.ASSISTANT)])


def test_a_subtask_ends_where_the_next_ones_first_call_began(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path)
    pose = {"position": [0, 0, 0], "subtask": 0}
    _write(tmp_path, [pose])
    _ask(bridge)
    _ask(bridge)
    _write(tmp_path, [pose, {"subtask": 0, "stop_reason": "snapshot reached"}])
    _ask(bridge)

    # The replay reaches the stop line after the next subtask's first call was answered.
    assert bridge.boundary(0) == 4
    assert len(bridge.history) == 6


def test_the_last_subtask_ends_with_the_conversation(tmp_path: Path) -> None:
    bridge = _bridge(tmp_path)
    _ask(bridge)
    _write(tmp_path, [{"subtask": 0, "stop_reason": "step budget"}])

    assert bridge.boundary(0) == 2


def test_a_bridge_without_an_output_directory_ends_every_subtask_now(tmp_path: Path) -> None:
    bridge = container.Bridge("ep", {}, tmp_path / "marker.json", {})
    _ask(bridge)

    assert bridge.boundary(0) == 2

"""Read a recorded episode as plain data, whatever revision wrote it.

The clips replay records of earlier revisions (HM3D-OVON and GOAT-Bench runs with their own state
schema) that the current `agent.state.EpisodeState` refuses to load, so a record is read from its
``dashboard/state.json`` as attributes over the raw JSON: `Rec` returns None for a missing key,
as an unset optional field does, and 0 for the counters in `_ZERO`. Only the data root and the episode directory come from `agent`.
"""

from __future__ import annotations

import json
from typing import Any

from agent.state import DATA_ROOT, episode_dir

#: Counters a record leaves out when they are zero, as `StepRecord.trail` and `Subtask` marks do.
_ZERO = {"trail", "capture", "interactions", "log", "at"}

#: Fields of a record that live under ``live`` in the stored JSON.
_LIVE = {"live_pose_history": "pose_history", "live_camera_rig": "camera_rig", "body": "body"}


class Rec:
    """A JSON object read by attribute: nested objects and lists of them wrapped, a missing key None."""

    def __init__(self, data: dict) -> None:
        self._data = data

    def __getattr__(self, name: str) -> Any:
        if name in _LIVE:
            return self._data["live"].get(_LIVE[name])
        return _wrap(self._data.get(name, 0 if name in _ZERO else None))

    def get(self, name: str, default: Any = None) -> Any:
        return self._data.get(name, default)


def _wrap(value: Any) -> Any:
    if isinstance(value, dict):
        return Rec(value)
    if isinstance(value, list) and value and isinstance(value[0], dict):
        return [Rec(one) for one in value]
    return value


def load(episode_id: str) -> Rec:
    """The episode's ``dashboard/state.json`` as a `Rec`."""
    return Rec(json.loads((episode_dir(episode_id) / "dashboard" / "state.json").read_text()))


def episode_rows() -> dict[str, dict]:
    """The episode table's rows by episode id."""
    rows = json.loads((DATA_ROOT / "episode_rows.json").read_text())["rows"]
    return {episode_id: one["row"] for episode_id, one in rows.items()}

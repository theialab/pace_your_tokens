"""Read GOAT-Bench episodes as chains of subtasks.

``$GOAT_ROOT`` names the GOAT-Bench HM3D directory, ``goat_bench/hm3d/v1`` of the dataset
archive the GOAT-Bench repository links. It holds one ``<split>/content/<scene hash>.json.gz``
file per scene, each carrying ``episodes`` and ``goals``.

A GOAT-Bench episode is played as it is: its start pose, and one subtask per task `tasks`
keeps, in order. A task names a category, how the goal is given (``object``,
``description`` or ``image``) and, for the last two, the goal instance's ``object_id``. An
object task accepts every instance of its category and of the child categories its goals
list; the others accept their one instance. `agent.benchmarks.chains` words and scores
each subtask.
"""

from __future__ import annotations

import gzip
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import a11

ROOT = Path(os.environ.get("GOAT_ROOT") or "~/data/goat_bench/hm3d/v1").expanduser()

#: The longest goal description, in words, GOAT-Bench's ``GoatDataset`` keeps a task for.
DESCRIPTION_WORDS = 55

#: GOAT-Bench's question per task kind, as its evaluation in
#: ``baselines/msgnav/MSGNav/src/logger_goatbench.py`` words it.
PROMPTS = {
    "object": "Can you find the {category}?",
    "description": "Could you find the object exactly described as the '{described}'?",
    "image": (
        "Identify the target object shown near the center of the reference image. Use scene"
        " context to locate the same object in the environment."
    ),
}


def _content(split: str) -> Path:
    return ROOT / split / "content"


def scene_hashes(split: str) -> set[str]:
    """The scene hashes ``split`` carries an episode file for."""
    return {path.name.split(".", 1)[0] for path in _content(split).glob("*.json.gz")}


@lru_cache(maxsize=4)
def scene_file(split: str, house: str) -> dict[str, Any]:
    """One house's episode file for ``split``, keyed as the dataset writes it."""
    path = _content(split) / f"{house.split('-', 1)[-1]}.json.gz"
    if not path.exists():
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=f"no GOAT-Bench {split} episodes for {house} at {path}; set $GOAT_ROOT",
        ).to_exception()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def episode(split: str, house: str, index: int) -> dict[str, Any]:
    """The raw episode at ``index`` in ``house``'s ``split`` file."""
    episodes = scene_file(split, house)["episodes"]
    if index >= len(episodes):
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=f"no GOAT-Bench {split} episode {index} in {house}",
        ).to_exception()
    return episodes[index]


def tasks(split: str, house: str, index: int) -> list[int]:
    """Positions of episode ``index``'s tasks GOAT-Bench evaluates, in order.

    GOAT-Bench's evaluation leaves out a description task whose goal's ``lang_desc`` runs past
    `DESCRIPTION_WORDS` space-separated words, as ``GoatDataset`` does in
    ``goat_bench/dataset/goat_dataset.py`` of github.com/Ram81/goat-bench. 3D-Mem and MSGNav
    copy that filter, so MSGNav's subtask ``i`` is the chain's ``i``-th played subtask.
    """
    return [
        position
        for position in range(len(episode(split, house, index)["tasks"]))
        if (found := task(split, house, index, position))[0] != "description"
        or len((found[2] or "").split(" ")) <= DESCRIPTION_WORDS
    ]


def task(split: str, house: str, index: int, position: int) -> tuple[
    Literal["object", "description", "image"], str, str | None, list[dict[str, Any]]
]:
    """Task ``position`` of episode ``index``: its kind, category, the goal instance's
    ``lang_desc`` for a description task, and the goals it accepts."""
    category, kind, object_id = episode(split, house, index)["tasks"][position][:3]
    found = scene_file(split, house)["goals"]
    scene = house.split("-", 1)[-1]
    own = found.get(f"{scene}.basis.glb_{category}", [])
    if kind == "object":
        children = {
            child for goal in own for child in goal.get("children_object_categories") or []
        }
        return kind, category, None, [
            *own,
            *(goal for child in sorted(children)
              for goal in found.get(f"{scene}.basis.glb_{child}", [])),
        ]
    goal_list = [goal for goal in own if goal["object_id"] == object_id]
    described = goal_list[0].get("lang_desc") if kind == "description" and goal_list else None
    return kind, category, described, goal_list

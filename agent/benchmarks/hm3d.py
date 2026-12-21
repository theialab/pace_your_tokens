"""Read HM3D open-vocabulary object-search episodes.

``$HM3D_EPISODES_ROOT`` names the extracted ``hm3d`` directory of the episode archive. It
holds one ``<split>/content/<scene hash>.json.gz`` file per scene:

    curl -LO https://huggingface.co/datasets/nyokoyama/hm3d_ovon/resolve/main/hm3d.tar.gz
    tar xzf hm3d.tar.gz

An HM3D episode is played alone, as one object subtask. Any instance of its category, or of
a child category the episode lists, qualifies. `agent.benchmarks.chains` words and scores the
subtasks of an HM3D or GOAT-Bench episode.
"""

from __future__ import annotations

import gzip
import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import a11


ROOT = Path(os.environ.get("HM3D_EPISODES_ROOT") or "~/data/ovon/hm3d").expanduser()


def _content(split: str) -> Path:
    return ROOT / split / "content"


def scene_hashes(split: str) -> set[str]:
    """The scene hashes ``split`` carries an episode file for."""
    return {path.name.split(".", 1)[0] for path in _content(split).glob("*.json.gz")}


@lru_cache(maxsize=4)
def mtu3d_episodes(split: str) -> dict[str, list[int]]:
    """The episode positions MTU3D's released set lists for ``split``, by scene hash.

    The set holds 120 episodes of each of ``val_seen``, ``val_seen_synonyms`` and
    ``val_unseen``; a position indexes the scene file's episode list.
    """
    path = Path(__file__).with_name("mtu3d_hm3d_episodes.json")
    return json.loads(path.read_text(encoding="utf-8"))[split]


@lru_cache(maxsize=4)
def scene_file(split: str, house: str) -> dict[str, Any]:
    """One house's episode file for ``split``, keyed as the dataset writes it."""
    path = _content(split) / f"{house.split('-', 1)[-1]}.json.gz"
    if not path.exists():
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=f"no HM3D {split} episodes for {house} at {path}; set $HM3D_EPISODES_ROOT",
        ).to_exception()
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def episode(split: str, house: str, position: int) -> dict[str, Any]:
    """The raw episode at ``position`` in ``house``'s ``split`` file."""
    return scene_file(split, house)["episodes"][position]


def goals(split: str, house: str, raw: dict[str, Any]) -> list[dict[str, Any]]:
    """Every goal instance of one raw episode's category, its child categories' included."""
    found = scene_file(split, house)["goals_by_category"]
    scene = house.split("-", 1)[-1]
    return [
        goal
        for category in (raw["object_category"], *(raw.get("children_object_categories") or []))
        for goal in found.get(f"{scene}.basis.glb_{category}", [])
    ]



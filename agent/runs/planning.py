"""Plan a benchmark split's episodes: the fixed search tasks a batch sweep runs."""

from __future__ import annotations

import functools
import hashlib
from collections.abc import Iterator
from types import ModuleType

import a11
from a11 import status as a11_status
from pydantic import BaseModel, Field

from agent import engine, types
from agent.sim import world
from agent.episode import creation
from agent.benchmarks import goat, hm3d
from agent.state import BenchmarkEpisode


class PlannedEpisode(BaseModel):
    """One benchmark episode specification drawn by the global batch seed."""

    dataset: str
    house: str
    instruction: str
    dataset_seed: int = Field(description="Independent seed controlling spawn and reveals.")
    floor_index: int | None = Field(
        default=None,
        description="Selected floor for an HM3D-Live task.",
        exclude_if=lambda v: v is None,
    )
    benchmark_episode: BenchmarkEpisode | None = Field(
        default=None,
        description="The benchmark episode supplying the start pose and subtasks.",
        exclude_if=lambda v: v is None,
    )


def _houses() -> list[tuple[str, str]]:
    """List the materialized HM3D-Live houses, sorted."""
    houses = sorted(engine.available_houses(world.materialized_houses()))
    if not houses:
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=f"no materialized HM3D-Live houses under {world.GT_DIR}",
        ).to_exception()
    return houses


def houses_with_episodes(split: types.BenchmarkSplit) -> dict[str, int]:
    """Each materialized house with episodes in ``split``, and how many its scene file names.

    Any index below the count is launchable, so the count is the scene file's, not the
    subset a sweep draws. A split whose episode files are missing answers empty, as does one
    with no materialized house.
    """
    reader, directory = _reader(split)
    by_hash = {
        house.split("-", 1)[-1]: house
        for _dataset, house in sorted(engine.available_houses(world.materialized_houses()))
    }
    return {
        by_hash[scene]: _scene_size(split, by_hash[scene])
        for scene in sorted(_listed(reader, directory) & by_hash.keys())
    }


def _listed(reader: ModuleType, directory: str) -> set[str]:
    """The scene hashes of a split directory that a sweep plays: every one with an episode
    file, narrowed for HM3D to the scenes MTU3D's set lists."""
    scenes = reader.scene_hashes(directory)
    return scenes & hm3d.mtu3d_episodes(directory).keys() if reader is hm3d else scenes


def sweep(split: types.BenchmarkSplit) -> Iterator[PlannedEpisode]:
    """Yield every benchmark episode of a split that episode creation accepts.

    ``goat_val_unseen`` yields every episode of each scene, and an HM3D split the episodes
    `hm3d.mtu3d_episodes` lists, in the scenes it lists.

    Episodes come in scene-hash order, then by index in the scene file, over the
    materialized HM3D-Live houses. Each episode is checked only when the iterator reaches it,
    so a consumer plans an episode immediately before running it. An episode's dataset seed
    is a SHA-256 of its dataset split, house and index.
    """
    by_hash = _scenes(split, _houses())
    for scene in sorted(by_hash):
        dataset, house = by_hash[scene]
        for index in _sweep_indices(split, house):
            digest = hashlib.sha256(
                f"{types.BENCHMARK_SPLITS[split][1]}/{house}/{index}".encode()
            ).digest()
            planned = _planned(
                dataset, house, split, index, int.from_bytes(digest[:4]) & 0x7FFFFFFF,
            )
            if planned is not None:
                yield planned


def _benchmark_name(split: str) -> str:
    return {"hm3d": "HM3D", "goat": "GOAT-Bench"}[types.BENCHMARK_SPLITS[split][0]]


def _reader(split: str) -> tuple[ModuleType, str]:
    """The module reading ``split``'s episode files, and the split directory they sit in."""
    benchmark, directory = types.BENCHMARK_SPLITS[split]
    return {"hm3d": hm3d, "goat": goat}[benchmark], directory


def _sweep_indices(split: str, house: str) -> list[int]:
    """Positions of the episodes a sweep runs from a scene of ``split``.

    A GOAT-Bench scene runs every episode. An HM3D scene runs the positions of its scene file
    that MTU3D's released set lists, in the order it lists them.
    """
    benchmark, directory = types.BENCHMARK_SPLITS[split]
    if benchmark == "goat":
        return list(range(_scene_size(split, house)))
    return hm3d.mtu3d_episodes(directory)[house.split("-", 1)[-1]]


@functools.cache
def _scene_size(split: str, house: str) -> int:
    """Episodes a scene of ``split`` names."""
    reader, directory = _reader(split)
    return len(reader.scene_file(directory, house)["episodes"])


def _scenes(split: str, houses: list[tuple[str, str]]) -> dict[str, tuple[str, str]]:
    """Map each benchmark scene hash of a split to its materialized house."""
    reader, directory = _reader(split)
    by_hash = {house.split("-", 1)[-1]: (dataset, house) for dataset, house in houses}
    scenes = _listed(reader, directory) & by_hash.keys()
    if not scenes:
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=(
                f"no {_benchmark_name(split)} {split} episodes for a materialized house under"
                f" {reader.ROOT}"
            ),
        ).to_exception()
    return {scene: by_hash[scene] for scene in scenes}


def _planned(
    dataset: str, house: str, split: str, index: int, dataset_seed: int,
) -> PlannedEpisode | None:
    """Plan one benchmark episode, or return None when creation would refuse it.

    An episode qualifies when it has a subtask; every subtask is played.
    """
    benchmark, directory = types.BENCHMARK_SPLITS[split]
    ref = BenchmarkEpisode(benchmark=benchmark, split=directory, index=index)
    try:
        opened = creation.new_episode(dataset, house, dataset_seed, benchmark_episode=ref)
    except a11_status.StatusException as error:
        if error.status.code == a11.StatusCode.INVALID_ARGUMENT:
            return None
        raise
    return PlannedEpisode(
        dataset=dataset,
        house=house,
        instruction=opened.instruction,
        dataset_seed=dataset_seed,
        floor_index=opened.live.floor_index,
        benchmark_episode=ref,
    )

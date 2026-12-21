"""Declare and run `get_benchmark_houses`: the houses a live launch may open, per benchmark.

A launch names a benchmark episode by house and position in that house's episode file, so a
form needs the houses that have episodes and how many each holds. The answer covers the
benchmark splits the release plays, read from the episode files and the materialized
ground truth alone.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import types
from agent.runs import planning


class BenchmarkHouse(BaseModel):
    """One materialized house carrying episodes of a benchmark split."""

    model_config = types.STRICT

    house: str
    episodes: int = Field(description="Episodes in the house's scene file; any index is launchable.")


class BenchmarkHouses(BaseModel):
    """The launchable houses of each benchmark split."""

    model_config = types.STRICT

    splits: dict[str, list[BenchmarkHouse]] = Field(
        description="Houses by benchmark split, sorted by house id; empty when the split has no episode files."
    )


GET_BENCHMARK_HOUSES_SCHEMA = a11.ActionSchema(
    name="get_benchmark_houses",
    description=(
        "The materialized houses with episodes in each benchmark split, and each house's episode\n"
        "count. A split whose episode files are missing answers an empty list."
    ),
    inputs={},
    outputs={
        "houses": a11.ActionPortSchema(
            name="houses",
            type=f"{BenchmarkHouses.__module__}.{BenchmarkHouses.__qualname__}",
            typeinfo=BenchmarkHouses,
            required=True,
            unary=True,
            description="The houses, keyed by benchmark split.",
        ),
    },
)


async def get_benchmark_houses(action: a11.Action) -> None:
    """Answer each benchmark split's houses with episodes, sorted by house id."""
    splits: dict[str, list[BenchmarkHouse]] = {}
    for split in types.BENCHMARK_SPLITS:
        counts = planning.houses_with_episodes(split)  # type: ignore[arg-type]
        splits[split] = [
            BenchmarkHouse(house=house, episodes=count) for house, count in sorted(counts.items())
        ]
    await action.logf(
        "get_benchmark_houses: %s",
        ", ".join(f"{split} {len(found)}" for split, found in splits.items()),
    )
    await action["houses"].finalize(BenchmarkHouses(splits=splits))

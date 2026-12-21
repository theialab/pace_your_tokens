"""Declare and run `get_corpus`: the lists a form's suggestions are drawn from.

`list_episodes` streams one row per episode, which is what a table renders. A field that
suggests needs short lists and no rows at all, and a browser reading ~1900 streamed
fragments spends far longer on them than one unary value costs. This action answers with that
one value.

Each episode contributes the `agent.state.EpisodeHeader` at the head of its saved state,
so the lists cost one small read per episode and no record parse.

A house is suggested once it is openable, which covers two sources: the houses saved episodes
name, and the houses carrying materialized ground truth under `agent.sim.world.GT_DIR`.
`/map-walk` previews a house before opening an episode in it, so a materialized `HM3D-Live`
scene is selectable when `python scripts/datasets/hm3d.py materialize` has written it.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import engine, types
from agent.sim import world
from agent import state as episode_state


class EpisodeOption(BaseModel):
    """One existing episode a form may select without reading its full record."""

    model_config = types.STRICT

    episode_id: str
    dataset: str
    house: str
    seed: int


class Corpus(BaseModel):
    """Every name a form may suggest."""

    model_config = types.STRICT

    episode_ids: list[str] = Field(description="Every saved episode id, sorted.")
    tags: list[str] = Field(description="Every saved batch identifier, sorted.")
    episodes: list[EpisodeOption] = Field(
        description="Saved episodes with the fields needed to resolve a selection."
    )
    datasets: list[str] = Field(
        description="Every dataset carrying an episode or materialized ground truth, sorted."
    )
    houses: dict[str, list[str]] = Field(
        description=(
            "Houses by dataset, each sorted, for a house field narrowed by dataset. A house an"
            " episode names and a house carrying materialized ground truth both appear."
        )
    )


GET_CORPUS_SCHEMA = a11.ActionSchema(
    name="get_corpus",
    description=(
        "The episodes, batch tags, datasets and houses a form suggests from, as one value.\n"
        "Reads the\n"
        "same episodes `list_episodes` streams plus the materialized ground truth, and carries\n"
        "names alone."
    ),
    inputs={},
    outputs={
        "corpus": a11.ActionPortSchema(
            name="corpus",
            type=f"{Corpus.__module__}.{Corpus.__qualname__}",
            typeinfo=Corpus,
            required=True,
            unary=True,
            description="The lists, keyed by what a field suggests.",
        ),
    },
)


async def get_corpus(action: a11.Action) -> None:
    """Every episode id, and every dataset and house an episode names or ground truth holds."""
    headers = {
        episode_id: header
        for episode_id in episode_state.list_episodes()
        if (header := episode_state.read_episode_header(episode_id)) is not None
    }
    candidates = [(header.dataset, header.house) for header in headers.values()]
    candidates.extend(world.materialized_houses())
    houses: dict[str, set[str]] = {}
    for dataset, house in engine.available_houses(candidates):
        houses.setdefault(dataset, set()).add(house)
    corpus = Corpus(
        episode_ids=sorted(headers),
        tags=sorted({header.tag for header in headers.values() if header.tag}),
        episodes=[
            EpisodeOption(
                episode_id=episode_id,
                dataset=header.dataset,
                house=header.house,
                seed=header.seed,
            )
            for episode_id, header in sorted(headers.items())
        ],
        datasets=sorted(houses),
        houses={dataset: sorted(named) for dataset, named in sorted(houses.items())},
    )
    await action.logf(
        "get_corpus: %d episodes, %d datasets, %d houses",
        len(corpus.episode_ids),
        len(corpus.datasets),
        sum(len(named) for named in corpus.houses.values()),
    )
    await action["corpus"].finalize(corpus)

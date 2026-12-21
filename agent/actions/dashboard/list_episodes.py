"""Declare and run `list_episodes`: every saved episode, as a stream."""

from __future__ import annotations

import re

import a11
from pydantic import BaseModel, Field

from agent import types
from agent.runs import batch
from agent.records.store import EpisodeRow, EpisodeStore
from agent.actions import deadline


#: The tags a batch launch accepts, which name a job file.
TAG_PATTERN = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9._-]*$")


class EpisodeFilter(BaseModel):
    """Which episodes to list."""

    model_config = types.STRICT

    dataset: str | None = Field(default=None, description="Keep only episodes from this dataset.")
    tag: str | None = Field(
        default=None,
        description=(
            "Keep only the episodes this tag's batch job lists, read under the tag, or, with no"
            " job, those carrying the tag."
        ),
    )
    limit: int = Field(default=200, ge=1, le=10000, description="Stop after this many.")


LIST_EPISODES_SCHEMA = a11.ActionSchema(
    name="list_episodes",
    description="Every saved episode, as a stream: id, house, model, cost and run state.",
    inputs={
        "which": a11.ActionPortSchema(
            name="which",
            type=f"{EpisodeFilter.__module__}.{EpisodeFilter.__qualname__}",
            typeinfo=EpisodeFilter,
            required=True,
            unary=True,
            description="Which episodes to list.",
        ),
    },
    outputs={
        "episodes": a11.ActionPortSchema(
            name="episodes",
            type=f"{EpisodeRow.__module__}.{EpisodeRow.__qualname__}",
            typeinfo=EpisodeRow,
            required=True,
            description="One row per episode.",
        ),
    },
)


async def list_episodes(action: a11.Action) -> None:
    """Every saved episode the filter keeps, streamed a row at a time."""
    which = await action["which"].consume(EpisodeFilter, timeout=deadline.remaining(action))
    if which.tag and not TAG_PATTERN.fullmatch(which.tag):
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=f"tag {which.tag!r} is not a batch tag: letters, digits, '.', '_' and '-'",
        ).to_exception()
    saved = await EpisodeStore().list_episodes()
    kept: list[EpisodeRow] = []
    for row in batch.tag_rows(saved, which.tag, batch.episodes_of(which.tag)) if which.tag else saved:
        if which.dataset and row.dataset != which.dataset:
            continue
        kept.append(row)
        if len(kept) >= which.limit:
            break
    await action.logf(
        "list_episodes: %d of %d saved kept (dataset=%s, tag=%s, limit=%d)",
        len(kept),
        len(saved),
        which.dataset or "any",
        which.tag or "any",
        which.limit,
    )
    episodes = action["episodes"]
    try:
        for row in kept:
            await episodes.put(row)
    finally:
        await episodes.finalize()

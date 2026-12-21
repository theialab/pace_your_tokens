"""Declare and run `get_model_maps`: read the map-bearing turns sent to the model.

A round turn's semantic map is archived as ``round``, keyed by the rounds spent when the turn
was built. Each archived map pairs, in order, with the next recorded round turn carrying a PNG.
"""

from __future__ import annotations

import a11
from a11.sdk import llm
from pydantic import BaseModel, Field

from agent import state as episode_state, types
from agent.actions import deadline, turn
from agent.mapping import visual_memory
from agent.records.store import EpisodeStore


class ModelMapPrompt(BaseModel):
    """One map-bearing turn as the model received it."""

    action: str = Field(
        description="What carried the map: ``round`` for a round turn.",
    )
    step: int = Field(
        default=0,
        description=(
            "The archive key: a round turn's rounds spent when it was built, so the opening"
            " turn is 0 and the turn round ``n`` answered is ``n - 1``."
        ),
    )
    prompt: str = Field(description="Text sent beside the map.")


GET_MODEL_MAPS_SCHEMA = a11.ActionSchema(
    name="get_model_maps",
    description=(
        "The top-down map images and accompanying turn text sent to the model: each round"
        " turn's semantic map."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{types.EpisodeRequest.__module__}.{types.EpisodeRequest.__qualname__}",
            typeinfo=types.EpisodeRequest,
            required=True,
            unary=True,
            description="The episode to read.",
        )
    },
    outputs={
        "prompts": a11.ActionPortSchema(
            name="prompts",
            type=f"{ModelMapPrompt.__module__}.{ModelMapPrompt.__qualname__}",
            typeinfo=ModelMapPrompt,
            required=True,
            description="One prompt for each map, in matching order.",
        ),
        "maps": a11.ActionPortSchema(
            name="maps",
            type="image/png",
            required=True,
            description="The corresponding top-down maps, in matching order.",
        ),
    },
)


async def get_model_maps(action: a11.Action) -> None:
    """Return the map-bearing turns in the newest model run."""
    request = await action["request"].consume(
        types.EpisodeRequest, timeout=deadline.remaining(action)
    )
    interactions = await EpisodeStore().conversation(request.episode_id)
    archived = visual_memory.model_maps(episode_state.episode_dir(request.episode_id))
    pairs = _model_maps(interactions, archived)

    prompts, maps = action["prompts"], action["maps"]
    try:
        for prompt, image in pairs:
            await prompts.put(prompt)
            await maps.put(image.data, mimetype=image.get_mimetype())
    finally:
        await prompts.finalize()
        await maps.finalize()
    await action.logf("get_model_maps %s: %d maps", request.episode_id, len(pairs))


def _model_maps(
    interactions: list[llm.Interaction],
    archived: list[tuple[int, str, bytes]],
) -> list[tuple[ModelMapPrompt, a11.Chunk]]:
    """Pair exact archived map bytes with the recorded turn text."""
    prompts = _model_prompts(interactions)
    pairs: list[tuple[ModelMapPrompt, a11.Chunk]] = []
    used: set[int] = set()
    for step, action, image in archived:
        match = next(
            (
                index
                for index, (prompt_action, _prompt) in enumerate(prompts)
                if index not in used and prompt_action == action
            ),
            None,
        )
        prompt = ""
        if match is not None:
            used.add(match)
            prompt = prompts[match][1]
        chunk = a11.Chunk(
            metadata=a11.ChunkMetadata(mimetype="image/png"),
            data=image,
        )
        pairs.append((ModelMapPrompt(action=action, step=step, prompt=prompt), chunk))
    return pairs


def _model_prompts(interactions: list[llm.Interaction]) -> list[tuple[str, str]]:
    """The text of each round turn carrying a PNG, in order, each named ``round``."""

    prompts: list[tuple[str, str]] = []
    for interaction in interactions:
        blocks = turn.content_blocks(interaction) if interaction.role == llm.Role.USER else []
        if any(
            block.get("type") == "image"
            and (block.get("source") or {}).get("media_type") == "image/png"
            for block in blocks
        ):
            if turn.ROUND not in (interaction.backend_specific_metadata or {}):
                continue
            prompts.append(("round", "".join(
                block["text"] for block in blocks
                if block.get("type") == "text" and isinstance(block.get("text"), str)
            ).strip()))
    return prompts

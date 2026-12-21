"""Declare `play_episode`, `play_agent_geometric` and `play_agent_unpaced`: hand an episode
to a model.

The three share one contract and differ in the preset they play.

Three outputs have different lifecycles: prose and reasoning stream while the model runs, and a
summary arrives at the end. Child action activity streams through the reserved structured log.

A call naming no provider or model, by header or by `provider.HEADER_ENVIRONMENT`, plays
`provider.DEFAULT_PROVIDER` and its default model; the credential headers carry no default.
"""

from __future__ import annotations


import a11
from a11.sdk.llm import LlmHeaders
from pydantic import BaseModel, Field

from agent import types


class PlayRequest(BaseModel):
    """Which episode to play, and how long to let it run."""

    model_config = types.STRICT

    episode_id: str | None = Field(
        default=None,
        description="Play an episode that already exists. Omitted, a new one is opened from `house`.",
    )
    briefing: str | None = Field(
        default=None,
        description="Extra instruction appended to the system prompt, e.g. a strategy to try.",
    )
    max_tool_calls: int | None = Field(
        default=None,
        title="Max Tool Calls",
        ge=1,
        le=300,
        exclude_if=lambda v: v is None,
        description=(
            "The model rounds each task may spend, each task of a chained run its own; a round is"
            " one reply, however many calls it carries. Omitted, each task may spend 100."
        ),
    )
    context_window: int | None = Field(
        default=None,
        ge=1_000,
        exclude_if=lambda v: v is None,
        description=(
            "Tokens in the playing model's context window. The conversation compacts once a"
            f" round's context reaches {types.COMPACT_TOKENS} tokens or 85% of this window,"
            f" whichever is smaller. Omitted, it compacts at {types.COMPACT_TOKENS}."
        ),
    )


class PlaySummary(BaseModel):
    """How the episode went."""

    episode_id: str
    steps: int = Field(description="Steps spent, the unit a goal is scored in.")
    rooms_visited: int
    instruction: str | None = Field(default=None, description="What the agent was asked to do.")
    answered_step: int | None = Field(default=None, description="The step the answer was named on.")
    input_tokens: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Input tokens the model reported over this run.",
    )
    output_tokens: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Output tokens it reported, which is priced apart from the input.",
    )
    total_tokens: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The total it reported, or the two sides added where it reported none.",
    )
    reasoning_tokens: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="The part of ``output_tokens`` the model spent thinking.",
    )
    output_missing_calls: int | None = Field(
        default=None,
        exclude_if=lambda v: v is None,
        description="Provider calls whose output no reading reports, left out of ``output_tokens``.",
    )
    answer: str = Field(description="What the model said when it stopped.")


_INPUTS = {
    "request": a11.ActionPortSchema(
        name="request",
        type="agent.actions.play_episode_schema.PlayRequest",
        typeinfo=PlayRequest,
        required=True,
        unary=True,
        description="Which episode to play, and how long to let it run.",
    ),
    "house": a11.ActionPortSchema(
        name="house",
        type="agent.types.NewEpisode",
        typeinfo=types.NewEpisode,
        unary=True,
        description="The house to open, when no episode id is given.",
    ),
}


_OUTPUTS = {
    "text": a11.ActionPortSchema(
        name="text",
        type="text/plain",
        typeinfo=str,
        required=True,
        description="What the model says.",
    ),
    "thoughts": a11.ActionPortSchema(
        name="thoughts",
        type="text/plain",
        typeinfo=str,
        required=True,
        description="The model's reasoning.",
    ),
    "summary": a11.ActionPortSchema(
        name="summary",
        type="agent.actions.play_episode_schema.PlaySummary",
        typeinfo=PlaySummary,
        required=True,
        unary=True,
        description="How the episode went.",
    ),
}


_HEADERS = {
    LlmHeaders.PROVIDER.value: a11.ActionHeaderSchema(
        LlmHeaders.PROVIDER.value,
        "codex, claude_code, claude, gemini or ollama. Required.",
    ),
    LlmHeaders.MODEL.value: a11.ActionHeaderSchema(
        LlmHeaders.MODEL.value,
        "The model to play with. Required.",
    ),
    LlmHeaders.API_KEY.value: a11.ActionHeaderSchema(
        LlmHeaders.API_KEY.value,
        "The provider's key. Unread by codex, claude_code and ollama.",
    ),
    LlmHeaders.BASE_URL.value: a11.ActionHeaderSchema(
        LlmHeaders.BASE_URL.value,
        "Where a self-hosted provider is served, e.g. http://localhost:11434 for ollama.",
    ),
}


def _schema(name: str, description: str) -> a11.ActionSchema:
    """The contract of the entry action ``name``, which differs from the others in its
    description alone."""
    return a11.ActionSchema(
        name=name, description=description,
        inputs=_INPUTS, outputs=_OUTPUTS, headers=_HEADERS,
    )


PLAY_EPISODE_SCHEMA = _schema(
    "play_episode",
    (
        "Play one fog-of-war exploration episode with a model.\n\n"
        "Opens or adopts the episode, offers its verbs as the model's only tools, and runs until\n"
        "the model finishes or stops calling them. Returns what the model said, its reasoning, the\n"
        "child Action reports as they happen, and how the episode went."
    ),
)


PLAY_AGENT_UNPACED_SCHEMA = _schema(
    "play_agent_unpaced",
    (
        "Play one HM3D-Live episode as agent-unpaced, a model that steers with primitive steps.\n\n"
        "The episode plays on no detector perception in one conversation, with no map, no text lines"
        " and no round limit beside the robot-action limit. Each round turn carries the robot's"
        " point and facing. The model calls `step` to turn and walk forward, `reveal` to see the"
        " current frame and `finish` to stop where it stands."
    ),
)


PLAY_AGENT_GEOMETRIC_SCHEMA = _schema(
    "play_agent_geometric",
    (
        "Play one HM3D-Live episode as agent-geometric, agent-graph with no semantic layer.\n\n"
        "The episode plays on no detector perception: no detector runs and no object is observed."
        " Each round turn carries the occupancy map with frontier edges and no area fills, the"
        " robot's point and facing and one line per frontier. The model calls `move` to walk"
        " to a point or a frontier, `path` to measure routes, `reveal` to see frames and"
        " `finish` to answer with a point; no `detect` or `recall` is offered."
    ),
)

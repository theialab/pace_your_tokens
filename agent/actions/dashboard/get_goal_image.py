"""Declare and run `get_goal_image`: the goal picture one subtask showed the model.

An image task's goal picture is archived as the playing model received it, and
`agent.state.Subtask.goal_image` names it. A subtask with none closes the port.
"""

from __future__ import annotations

import a11
from pydantic import BaseModel, Field

from agent import engine, types
from agent.actions import deadline
from agent.mapping import visual_memory
from agent.state import episode_dir


class GoalImageRequest(BaseModel):
    """Which subtask's goal picture to read."""

    model_config = types.STRICT

    episode_id: str = Field(min_length=1, description="The episode this call is about.")
    subtask: int = Field(ge=0, description="The subtask, an index into the episode's subtasks.")


GET_GOAL_IMAGE_SCHEMA = a11.ActionSchema(
    name="get_goal_image",
    description=(
        "The goal picture one subtask of an image task showed the model, as archived when the"
        " subtask opened. Closed where the subtask has none.\n\n"
        "Reads no ground truth, and is a dashboard read rather than a step."
    ),
    inputs={
        "request": a11.ActionPortSchema(
            name="request",
            type=f"{GoalImageRequest.__module__}.{GoalImageRequest.__qualname__}",
            typeinfo=GoalImageRequest,
            required=True,
            unary=True,
            description="Which subtask's goal picture to read.",
        ),
    },
    outputs={
        "image": a11.ActionPortSchema(
            name="image",
            type="image/jpeg",
            unary=True,
            description="The goal picture, JPEG. Closed where the subtask has none.",
        ),
    },
)


async def get_goal_image(action: a11.Action) -> None:
    """Publish the named subtask's goal picture, or close the port where it has none."""
    request = await action["request"].consume(
        GoalImageRequest, timeout=deadline.remaining(action),
    )
    state = engine.load_state(request.episode_id)
    if request.subtask >= len(state.subtasks):
        await action["image"].close()
        raise a11.Status(
            code=a11.StatusCode.NOT_FOUND,
            message=f"{request.episode_id} has no subtask {request.subtask}",
        ).to_exception()
    image = visual_memory.goal_image(episode_dir(request.episode_id), state.subtasks[request.subtask])
    if image:
        await action["image"].finalize(image, mimetype="image/jpeg")
    else:
        await action["image"].close()
    await action.logf(
        "get_goal_image %s: subtask %d, %d bytes", request.episode_id, request.subtask,
        len(image),
    )

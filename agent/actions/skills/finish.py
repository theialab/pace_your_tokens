"""Declare and run `finish`: end the episode, and release what it held open.

A `finish` answering with an observed object first walks to it through `move`'s `carry`, and
the walk's report opens the report; a refused walk stays recorded on its phase and the task
closes where the body stands, and an object whose walk would not move the body, `move.stays`,
closes there as already reached. A point, a camera pose ``@(x,y) facing=θ``, which answers as
its point, an area and no answer close where the body stands. `finish` carries `move`'s
output ports, closed where the body did not walk.
"""

from __future__ import annotations

import a11
from a11 import status as a11_status
from pydantic import BaseModel, Field

from agent import engine, types
from agent.actions import deadline, turn
from agent.actions.skills import move as move_action
from agent.episode import outcomes, points, render
from agent.sim import session as live_session
from agent.state import EpisodeState

#: ``answer``'s description where the setting takes no object or area target.
ANSWER_POINT = (
    "The goal, or where it most likely is where none was found: a point such as @(-1.6,3.2)."
    " Leave empty to give up."
)

#: `finish`'s description where the setting takes no object target, whose answers never walk.
STAYS = (
    "End the episode, or its current task where the result names a next task, answering"
    " with the goal or, where none was found, the place it most likely is. Finish does not"
    " move the body: walk there first. A walk's last line gives the body's distance to its"
    " object."
)


def walks_text(settings: types.AgentSettings) -> str:
    """`finish`'s description: `STAYS` where ``settings`` takes no object target, else that
    an object answer walks first."""
    if not settings.accepts("object"):
        return STAYS
    return (
        "End the episode, or its current task where the result names a next task, answering"
        " with the goal or, where none was found, the place it most likely is. An object answer"
        " first walks the body to the object, as a move to it does, and the report gives that"
        " walk before what closed; any other answer ends where the body stands."
    )


class FinishRequest(BaseModel):
    """End the episode, or its current task where it carries several."""

    model_config = types.STRICT

    episode_id: types.EpisodeId
    reason: str = Field(
        min_length=1,
        description=(
            "Why the answer is the goal or the place it most likely is."
        ),
    )
    answer: list[str] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description=(
            "The goal, or where it most likely is where none was found: an observed object such"
            " as object@(-1.6,3.2), an area such as A2, or a point such as @(-1.6,3.2). Leave"
            " empty to give up."
        ),
    )


FINISH_SCHEMA = a11.ActionSchema(
    name="finish",
    description=walks_text(types.AgentSettings()),
    inputs={
        "request": a11.ActionPortSchema(name="request", type=f"{FinishRequest.__module__}.{FinishRequest.__qualname__}", typeinfo=FinishRequest, required=True, unary=True, description="The concrete answer and why it satisfies the instruction."),
        "control_events": move_action.MOVE_SCHEMA.inputs["control_events"],
    },
    outputs={
        "result": a11.ActionPortSchema(
            name="result",
            type=f"{outcomes.FinishOutcome.__module__}.{outcomes.FinishOutcome.__qualname__}",
            typeinfo=outcomes.FinishOutcome,
            required=True,
            unary=True,
            description="The concrete answer and completed coverage."
        ),
        "report": a11.ActionPortSchema(
            name="report",
            type="text/plain",
            required=True,
            unary=True,
            description="What closed and, where the episode carries several tasks, the next task.",
        ),
        "walk": a11.ActionPortSchema(
            name="walk",
            type="agent.types.MoveResult",
            typeinfo=types.MoveResult,
            unary=True,
            description="What the walk to the answer did. Closed where none ran.",
        ),
        **{name: port for name, port in move_action.MOVE_SCHEMA.outputs.items()
           if name not in {"result", "report"}},
    },
    output_to_json_field={"report": "$"},
)


@turn.in_order
async def finish(action: a11.Action) -> None:
    """Walk to the answer where it names an observed object, and end the episode, or its task,
    where the caller says it is over."""
    request = await action["request"].consume(FinishRequest, timeout=deadline.remaining(action))
    episode_id = request.episode_id
    engine.count_tool_call(episode_id, engine.call_key("finish", request))
    with engine.call(episode_id, "finish"):
        start = len(engine.load_state(episode_id).graph.log)
        targets, exact = await _answered(action, _pose_answer(request))
        walked, walk, before = await _walk(action, request, targets)
        result, closing = await _close(action, request, exact)
        report = "\n\n".join(part for part in (walked, closing) if part)
        engine.record_report(episode_id, start, report, walk, request.reason)
    if walk is None:
        await action["walk"].close()
    else:
        await action["walk"].finalize(walk)
    await move_action.publish(action, episode_id, before)
    await action["result"].finalize(result)
    await action["report"].finalize(report, mimetype="text/plain")


async def _answered(
    action: a11.Action, request: FinishRequest,
) -> tuple[list[types.Target], list[str]]:
    """Resolve the answer: its targets and the answers `engine.finish` takes. A refused
    answer is recorded and raised."""
    state = engine.load_state(request.episode_id)
    try:
        targets = _answer_targets(request, state)
    except a11_status.StatusException as refused:
        engine.record_refusal(
            request.episode_id, "finish", refused.status.message, request.reason,
        )
        await action.logf(
            "finish %s: refused: %s", request.episode_id, refused.status.message
        )
        raise
    return targets, [_concrete(target) for target in targets]


async def _close(
    action: a11.Action, request: FinishRequest, exact: list[str],
) -> tuple[outcomes.FinishOutcome, str]:
    """Close the task or the episode on ``exact``, and return the outcome and its report."""
    result = engine.finish(
        request.episode_id, request.reason, exact, require_approach=False,
    )
    await action.logf(
        "finish %s%s", request.episode_id,
        f": next task {result.next_task!r}" if result.next_task else "",
    )
    await action.logf("finish reason %s", request.reason, level="debug")
    if not result.next_task:
        await action.logf("finish %s: released %s", request.episode_id, _release(request.episode_id))
    return result, render.finish(result)


def _pose_answer(request: FinishRequest) -> FinishRequest:
    """``request`` answering with a camera pose's point where it names a pose."""
    pose = points.parse_pose(request.answer[0]) if len(request.answer) == 1 else None
    if pose is None:
        return request
    return request.model_copy(update={"answer": [points.format_point(pose[0], pose[1])]})


async def _walk(
    action: a11.Action, request: FinishRequest, targets: list[types.Target],
) -> tuple[str, types.MoveResult | None, EpisodeState | None]:
    """Walk to an answered object as `move` with ``to`` that object does, and return
    the walk's report, its result and the state before it. A target the body already stands
    at, `move.stays`, returns that line alone and walks nowhere; a refused walk returns its
    refusal alone; no walk returns nothing. Where no walk runs this finalises ``progress``,
    which a walk finalises itself."""
    if [target.kind for target in targets] != ["object"]:
        await action["progress"].finalize()
        return "", None, None
    try:
        here = move_action.stays(engine.load_state(request.episode_id), targets[0])
    except a11_status.StatusException:
        here = False
    if here:
        await action["progress"].finalize()
        return f"already at {targets[0].ref}; nothing walked.", None, None
    try:
        walk, walked, before = await move_action.carry(action, move_action.MoveRequest(
            episode_id=request.episode_id, to=targets[0].ref, reason=request.reason,
        ))
    except a11_status.StatusException as refused:
        why = refused.status.message
        return f"walk to {targets[0].ref} refused; closed where the body stands: {why}", None, None
    return walked, walk, before


def _concrete_answers(
    request: FinishRequest, state: EpisodeState,
) -> list[str]:
    """Each answer as `engine.finish` takes it, `_concrete`."""
    return [_concrete(target) for target in _answer_targets(request, state)]


def _answer_targets(request: FinishRequest, state: EpisodeState) -> list[types.Target]:
    """Each answer as `points.resolve` reads it, as `move` and `reveal` do: an object, an area
    or a point, for a goal seen in a frame that no detected object names. Refuses any other
    target, an area where the setting takes none, and more than one answer."""
    if len(request.answer) > 1:
        _refuse(state, "finish takes one answer")
    targets = []
    for text in request.answer:
        target = points.resolve(state, text)
        if target.kind not in ("object", "point") and not (
                target.kind == "area" and _takes_areas(state)):
            _refuse(state, f"finish cannot answer with {text.strip()!r}")
        targets.append(target)
    return targets


def _concrete(target: types.Target) -> str:
    """An answer target as `engine.finish` takes it: an object's live instance id, an area's
    or a point's text."""
    return target.node_id if target.kind == "object" else target.ref


def _takes_areas(state: EpisodeState) -> bool:
    return state.settings is None or state.settings.accepts("area")


def _refuse(state: EpisodeState, why: str) -> None:
    """Refuse an answer, naming the answers the episode's setting takes."""
    takes = "an object category@(x,y), a point @(x,y)" + (
        " or an area A<n>" if _takes_areas(state) else ""
    )
    raise a11.Status(
        code=a11.StatusCode.INVALID_ARGUMENT,
        message=f"{why}; name {takes}, or leave answer empty to give up",
    ).to_exception()


def _release(episode_id: str) -> str:
    """Release any simulator scene and live-session tally held for the episode."""

    tally = live_session.release_votes(episode_id)
    scene = live_session.release_scene()
    return ", ".join(
        [what for what, went in (("the scene", scene), ("the tally", tally)) if went]
    ) or "nothing"

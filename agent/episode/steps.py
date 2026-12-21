"""Apply typed domain operations and manage episode lifecycle."""

from __future__ import annotations

from datetime import datetime, timezone
from collections.abc import Callable
import functools
from pathlib import Path
from typing import TypeVar

import a11
from a11 import status as a11_status
from pydantic import BaseModel

from agent import benchmarks, sim, types
from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent import state as episode_state
from agent.state import ClosedBy, EpisodeState
from agent.episode import creation, outcomes, points, queries, render, verbs
from agent.benchmarks import chains, metrics

TypedResult = TypeVar("TypedResult", bound=BaseModel)


def episode_dir(episode_id: str) -> Path:
    """The directory holding one episode."""
    return world.EPISODES_DIR / episode_id


def apply_typed(
    episode_id: str,
    action: str,
    because: str,
    operation: Callable[[EpisodeState], tuple[EpisodeState, TypedResult]],
) -> TypedResult:
    """Run one typed domain operation under the episode transaction.

    A refusal aborts the transaction, so nothing it touched is written. The refusal itself is
    then recorded in a transaction of its own and re-raised, which is what makes an attempt the
    rules turned away visible in the log and in a replay. An operation that would leave the task
    past its action limit is refused the same way.

    ``action`` names the verb for that record; nothing here decides whether the verb may run.
    """
    def change(state: EpisodeState) -> TypedResult:
        metrics.require_actions_left(state)
        state, result = operation(state)
        metrics.require_within_limit(state)
        return result

    try:
        commit = repository.episodes.update(episode_id, change)
    except a11_status.StatusException as refused:
        record_refusal(episode_id, action, refused.status.message, because)
        raise
    return commit.result  # type: ignore[return-value]


def record_refusal(episode_id: str, action: str, why: str, because: str) -> None:
    """Append a refused call to the log, leaving everything else as it stood."""
    def change(state: EpisodeState) -> None:
        state.graph.refuse(action, why, because)

    repository.episodes.update(episode_id, change)


# ── Lifecycle ───────────────────────────────────────────────────────────────

def generate_house(
    dataset: str | None = None,
    house: str | None = None,
    seed: int = 0,
    instruction: str = "",
    floor_index: int | None = None,
    tag: str | None = None,
    batch_seed: int | None = None,
    benchmark_episode: episode_state.BenchmarkEpisode | None = None,
) -> EpisodeState:
    """Open an episode in the named materialized house.

    Both ``dataset`` and ``house`` are required.
    """
    if not dataset or not house:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT, message="an episode names its dataset and house"
        ).to_exception()
    return creation.new_episode(
        dataset, house, seed, instruction,
        floor_index=floor_index, tag=tag, batch_seed=batch_seed,
        benchmark_episode=benchmark_episode,
    )


def minted_id(dataset: str, house: str, seed: int, tag: str | None = None) -> str:
    """A name no saved episode holds, for one run of ``dataset``/``house`` under ``seed``.

    The seed orders the reveals and names no episode, so two runs of one house and seed are two
    records with two ids, each replayable on its own. A tagged batch prefixes the usual name
    with its tag. The suffix counts up from the UTC minute, so an id sorts by start time.
    """
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    named_dataset = "HM3D" if dataset == "HM3D-Live" else dataset
    stem = f"{named_dataset}-{house}-s{seed}-{stamp}"
    if tag is not None:
        stem = f"{tag}-{stem}"
    candidate = stem
    for nth in range(1, 1000):
        if not (episode_dir(candidate) / "dashboard" / "state.json").exists():
            return candidate
        candidate = f"{stem}-{nth}"
    raise a11.Status(
        code=a11.StatusCode.RESOURCE_EXHAUSTED,
        message=f"no free episode id under {stem!r}",
    ).to_exception()



#: The fixed classes MSGNav's detector searches every capture for, one per line.
DETECTOR_CLASSES = (
    episode_state.REPO_ROOT / "baselines" / "msgnav" / "MSGNav" / "data" / "scannet200_classes.txt"
)


@functools.cache
def detector_classes() -> frozenset[str]:
    """`DETECTOR_CLASSES`, lowercased."""
    return frozenset(
        line.strip().lower() for line in DETECTOR_CLASSES.read_text().splitlines() if line.strip()
    )


def add_vocabulary(
    state: EpisodeState, words: list[str], named: bool = False,
) -> list[types.DetectedWord]:
    """Add ``words`` to ``state``'s detector vocabulary, `LiveState.vocabulary`, and return
    what became of each distinct one.

    Only an episode on detector perception keeps them. A word among `detector_classes` is no addition: every
    capture searched for it. ``named`` words, the model's own, also join
    `LiveState.detected`, whatever became of them.
    """
    if state.live.perception != "detector":
        return []
    cleaned = [" ".join(word.replace("_", " ").split()).lower() for word in words]
    done = []
    for word in dict.fromkeys(word for word in cleaned if word):
        if word in detector_classes():
            done.append(types.DetectedWord(word=word, outcome="detector class"))
        elif word in state.live.vocabulary:
            done.append(types.DetectedWord(word=word, outcome="already added"))
        else:
            state.live.vocabulary.append(word)
            done.append(types.DetectedWord(word=word, outcome="added"))
        if named and word not in state.live.detected:
            state.live.detected.append(word)
    return done


def _detect_goal(state: EpisodeState) -> None:
    """Add the open task's goal category to the detector vocabulary, as the task opens.

    A chained object task adds its benchmark category, whether or not its goal bound to an
    instance on the start floor. A description or image task adds none: its words or picture
    give the goal, and `detect` adds what the player names.
    """
    if state.subtasks and state.subtasks[state.active_subtask].task != "object":
        return
    if state.mission is not None and state.mission.goal is not None:
        add_vocabulary(state, [state.mission.goal.category])
    elif state.subtasks and state.benchmark_episode is not None and state.live.perception == "detector":
        active = state.subtasks[state.active_subtask]
        add_vocabulary(
            state, [chains.subtask_spec(state.benchmark_episode, state.house, active.episode)[1]],
        )


def _goal_image(state: EpisodeState) -> bytes | None:
    """The active image subtask's goal picture, the one GOAT-Bench defines and
    ``scripts/render_goat_goals.py`` rendered from `chains.goal_camera`; None for another task or
    one already archived.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` where the picture was never rendered.
    """
    if not state.subtasks or state.benchmark_episode is None:
        return None
    active = state.subtasks[state.active_subtask]
    if active.task != "image" or active.goal_image:
        return None
    camera = chains.goal_camera(state.benchmark_episode, state.house, active.episode)
    if camera is None:
        return None
    instance, image, _camera = camera
    path = chains.goal_picture_path(state.benchmark_episode.split, state.house, instance, image)
    if not path.exists():
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=f"no GOAT-Bench goal picture at {path}; run scripts/render_goat_goals.py",
        ).to_exception()
    return path.read_bytes()


def _keep_goal_image(episode_id: str, state: EpisodeState, image: bytes | None) -> None:
    """Archive ``image`` as the active subtask's goal picture and record it on the subtask."""
    if not image:
        return
    # `agent.mapping.visual_memory` imports `agent.episode`, so it loads on use.
    from agent.mapping import visual_memory  # noqa: PLC0415

    active = state.subtasks[state.active_subtask]
    active.goal_image = visual_memory.keep_goal_image(
        episode_dir(episode_id), state.active_subtask, image,
    )


def open_episode(
    dataset: str | None = None,
    house: str | None = None,
    seed: int = 0,
    instruction: str = "",
    episode_id: str | None = None,
    floor_index: int | None = None,
    tag: str | None = None,
    batch_seed: int | None = None,
    benchmark_episode: episode_state.BenchmarkEpisode | None = None,
    camera_rig: str | None = None,
    perception: str = "detector",
) -> tuple[str, EpisodeState]:
    """Open a fresh, unobserved episode on disk and return ``(episode_id, state)``.

    A live episode records ``camera_rig``, which every later capture renders with and which
    defaults to its benchmark's, `EpisodeState.benchmark_camera_rig`, and for an episode with
    no benchmark to `sim.DEFAULT_CAMERA_RIG`,
    and ``perception``, which every later capture reads its objects through. Under detector
    perception the goal's category joins the detector's
    vocabulary, as each later subtask's does when it opens.
    """
    state = generate_house(
        dataset=dataset,
        house=house,
        seed=seed,
        instruction=instruction,
        floor_index=floor_index,
        tag=tag,
        batch_seed=batch_seed,
        benchmark_episode=benchmark_episode,
    )
    state.live.camera_rig = (
        camera_rig or state.benchmark_camera_rig or sim.DEFAULT_CAMERA_RIG
    )
    state.live.perception = perception
    state.code_commit = episode_state.code_commit()
    _detect_goal(state)
    goal_image = _goal_image(state)
    while True:
        chosen_id = episode_id or minted_id(state.dataset, state.house, seed, state.tag)
        with repository.episodes.locked(chosen_id):
            if not (episode_dir(chosen_id) / "dashboard" / "state.json").exists():
                _keep_goal_image(chosen_id, state, goal_image)
                repository.episodes.write_state(chosen_id, state)
                repository.episodes.write_status(chosen_id, running=False)
                return chosen_id, state
        # Another process took a minted id between its check and this lock; mint the next one.
        if episode_id:
            raise a11.Status(
                code=a11.StatusCode.ALREADY_EXISTS,
                message=f"episode {chosen_id!r} already exists",
            ).to_exception()


def finish(
    episode_id: str,
    because: str,
    answers: list[str] | None = None,
    *,
    require_approach: bool = True,
    next_step: str = "",
    closed_by: ClosedBy = "model",
) -> outcomes.FinishOutcome:
    """End the episode under its state lock where the caller says it is over, with the
    answer it names.

    ``answers`` are revealed node or visited-room references as ``nav_state.md`` renders them,
    object handles resolved against the record. Which resolved references satisfy the
    instruction is the caller's own reading. ``require_approach`` preserves playable graph
    navigation's completion gate. A controller that records unsuccessful attempts may disable
    it and let evaluation score the final pose. ``next_step`` is where a player giving up would
    go next, kept as `Mission.next_step`, and ``closed_by`` a controller ending the task in its
    place, kept as `Mission.closed_by`.
    """
    try:
        with repository.episodes.locked(episode_id):
            state = repository.episodes.read_state(episode_id)
            named = _resolve_answers(state, [
                ref if ref.startswith("@") else nav.resolve_object_handle(state, ref)
                for ref in answers or []
            ])
            if require_approach:
                _require_live_object_approach(state, named)
            if state.mission is not None:
                state.mission.answer = named
                state.mission.answered_step = state.graph.steps
                state.mission.next_step = next_step.strip()
                state.mission.closed_by = closed_by
            # A chained episode's subtask closes on counters alone; ground truth scores
            # the chain once the last one closes, after play.
            following = _close_subtask(state) if state.subtasks else None
            if following is None:
                # `agent.sim.session` imports `agent.episode`, so it loads on use.
                from agent.sim import session  # noqa: PLC0415

                scene = session.scene_for(
                    state.dataset, state.house, state.live.camera_rig, state.body,
                )
                if state.subtasks:
                    chains.score_episode(state, scene)
                else:
                    state.navigation_metrics = metrics.within_budget(
                        state, metrics.score(state, scene)
                    )
            outcome = outcomes.FinishOutcome(
                episode_id=episode_id,
                covered=nav.is_episode_complete(state),
                answer=named,
                next_step=next_step.strip(),
                next_task=(
                    state.subtasks[following].mission.instruction if following is not None
                    else ""
                ),
            )
            state.graph.spend(
                "finish",
                render.finish(outcome),
                steps=0,
                because=because,
                pose=state.live.position,
                heading=verbs.facing(state),
                capture=state.live.captures,
                trail=len(state.live.pose_history),
            )
            if following is None:
                state.finished = True
            else:
                _open_subtask(state, following)
                _keep_goal_image(episode_id, state, _goal_image(state))
            state.revision += 1
            repository.episodes.write_state(episode_id, state)
            if state.finished:
                repository.episodes.write_status(episode_id, running=False)
            return outcome
    except a11_status.StatusException as refused:
        record_refusal(episode_id, "finish", refused.status.message, because)
        raise


def _close_subtask(state: EpisodeState) -> int | None:
    """Record the active subtask's answer and closing counters; return the next playable
    subtask's index, or None.

    Nothing here reads ground truth: `chains.score_episode` scores every subtask from these
    counters once the episode has finished.
    """
    current = state.subtasks[state.active_subtask]
    current.mission = state.mission.model_copy(deep=True) if state.mission else current.mission
    current.end = _counters(state)
    remaining = [
        index for index in range(state.active_subtask + 1, len(state.subtasks))
        if state.subtasks[index].skipped is None
    ]
    return remaining[0] if remaining else None


def _counters(state: EpisodeState) -> episode_state.SubtaskStart:
    """The episode's counters now, as a subtask starts or closes on them."""
    return episode_state.SubtaskStart(
        log=len(state.graph.log),
        trail=len(state.live.pose_history),
        capture=state.live.captures,
        steps=state.graph.steps,
        metres=round(max(0.0, state.graph.metres), 6),
        actions=chains.actions_spent(state),
        rounds=state.model_tool_call_rounds or 0,
        calls=state.model_tool_calls,
    )


def _open_subtask(state: EpisodeState, index: int) -> None:
    """Make subtask ``index`` the mission, starting at the episode's current counters."""
    subtask = state.subtasks[index]
    subtask.start = _counters(state)
    state.active_subtask = index
    state.mission = subtask.mission.model_copy(deep=True)
    _detect_goal(state)


def _require_live_object_approach(
    state: EpisodeState, answers: list[types.NodeRef],
) -> None:
    """Refuse a live object answer until the body is beside one named instance.

    Beside means within `benchmarks.SUCCESS_RADIUS_M` of the instance's box. Where no reached
    surveyed cell gains `benchmarks.CLOSEST_GAIN_M` on the body's distance, the body already
    stands at the closest approach.
    """
    if not state.live.position:
        return
    targets = [
        instance
        for answer in answers
        if answer.kind == "object"
        and (instance := state.live.instances.get(answer.node_id)) is not None
    ]
    distances = [
        benchmarks.object_distance(
            state.live.position, instance.position,
            instance.aabb_min, instance.aabb_max,
        )
        for instance in targets
    ]
    if not distances or min(distances) <= benchmarks.SUCCESS_RADIUS_M:
        return
    try:
        paths = queries.VisiblePaths(state)
    except a11_status.StatusException:
        paths = None
    if paths is not None:
        for instance, distance in zip(targets, distances, strict=True):
            closest = [
                benchmarks.object_distance(
                    paths.paths.point(cell), instance.position,
                    instance.aabb_min, instance.aabb_max,
                )
                for cell in paths.object_cells(instance, paths.surveyed)
            ]
            if not closest or distance - min(closest) <= benchmarks.CLOSEST_GAIN_M:
                return
    raise a11.Status(
        code=a11.StatusCode.FAILED_PRECONDITION,
        message=(
            f"walk closer to an answered object before finishing; nearest is "
            f"{min(distances):.2f} m away, must be within "
            f"{benchmarks.SUCCESS_RADIUS_M:g} m or at the closest surveyed approach"
        ),
    ).to_exception()


def _resolve_answers(state: EpisodeState, answers: list[str]) -> list[types.NodeRef]:
    """Each reference as the nodes it names.

    A bare label names every node carrying it, since an instruction taking any of them --
    ``find a tv`` -- is answered by each. ``A3/television`` names the one in that room, for
    an instruction that constrains which.

    An answer must name a revealed node or a visited room. Guessed room types and objects are
    hypotheses, not observations, so their labels do not resolve here.
    """
    named: list[types.NodeRef] = []
    for ref in answers:
        if ref.startswith("@"):
            # A point names where the goal stands where no detected object does.
            named.append(types.NodeRef(kind="unknown", node_id="", room="", label=ref))
            continue
        direct = state.live.instances.get(ref)
        if direct is not None:
            named.append(types.NodeRef(
                kind="object", node_id=ref, room=direct.room,
                label=points.shown_text(state, direct),
            ))
            continue
        hits = nav.find_node_ref(state, ref)
        room = nav.resolve_room_display_id(state, ref)
        if room is not None and not hits:
            named.append(
                types.NodeRef(kind="room", node_id=room, room=room, label=ref.strip())
            )
            continue
        if not hits:
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT,
                message=(
                    f"{ref!r} names no observed object or visited area"
                ),
            ).to_exception()
        named.extend(
            types.NodeRef(
                kind="object",
                node_id=node_id,
                room=found_room,
                label=points.shown_text(state, state.live.instances[node_id])
                if node_id in state.live.instances
                else nav.display_ids(state, found_room)[node_id],
            )
            for found_room, node_id in hits
        )
    return named


def apply_reveal(state: EpisodeState, shown: dict[str, int], line: str, because: str) -> None:
    """Record one `reveal` call: each object node id in ``shown`` had an archived frame shown
    to the player, which marks it viewed. Spends no step."""
    for node_id in shown:
        if node_id in state.live.instances:
            state.live.instances[node_id].verified = "viewed"
    state.live.instances = dict(state.live.instances)
    state.graph.spend(
        "reveal", line, steps=0, because=because, capture=state.live.captures,
        pose=list(state.live.position or []) or None,
    )

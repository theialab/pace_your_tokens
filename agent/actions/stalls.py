"""The stops a controller loop makes besides the model's own `finish`.

`play_episode` counts its passes with one `Stalls` and closes the task in play through the
helpers here, so every preset stops at the same thresholds, with the same `Mission.closed_by`
and the same reasons.
"""

from __future__ import annotations

from dataclasses import dataclass

from agent import engine
from agent import state as episode_state
from agent.benchmarks import metrics

#: Rounds naming no action before a play ends. Each one before the last is asked again, so a
#: reply in prose alone costs a round rather than the run.
IDLE_ROUNDS = 3

#: Query rounds without a capture before the controller stops an unproductive play.
NO_OBSERVATION_ROUNDS = 10

#: Walk rounds without a capture before recovery permits only a stationary observation.
FAILED_WALK_ROUNDS = 2


@dataclass
class Stalls:
    """Consecutive passes of the task in play that named no action, made no observation, or
    walked without one."""

    idle: int = 0
    without_observation: int = 0
    failed_walks: int = 0

    def after(self, called: list[str], advanced: bool, moved: bool = False) -> str:
        """Count a pass that called ``called``, ``moved`` the body where any of its calls ran a
        walk or a look, and, where ``advanced``, made an observation; return the stall reason
        that ends the task in play, or an empty string."""
        if advanced:
            self.failed_walks = 0
        elif moved:
            self.failed_walks += 1
        self.without_observation = 0 if advanced else self.without_observation + 1
        if self.without_observation >= NO_OBSERVATION_ROUNDS:
            return f"{NO_OBSERVATION_ROUNDS} rounds without an observation"
        self.idle = 0 if called else self.idle + 1
        if self.idle >= IDLE_ROUNDS:
            return f"{IDLE_ROUNDS} rounds naming no action"
        return ""

    @property
    def recovering(self) -> bool:
        """Whether enough walks in a row made no observation to ask for a stationary one."""
        return self.failed_walks >= FAILED_WALK_ROUNDS


def finish_on_budget(
    episode_id: str, state: episode_state.EpisodeState,
) -> episode_state.EpisodeState | None:
    """Finish a run when its scored-step budget, `metrics.budget_reached`, is spent.

    A chained episode's budget closes its active subtask alone. Returns None where the play is
    over, and otherwise the state to play on: ``state``, or the record after a closed subtask.
    """
    if not metrics.budget_reached(state):
        return state
    if not state.finished:
        engine.finish(
            episode_id, "the episode budget", require_approach=False, closed_by="budget",
        )
    if not state.subtasks:
        return None
    state = engine.load_state(episode_id)
    return None if state.finished else state


def stop_at_budget(episode_id: str, reason: str) -> bool:
    """Stop the task in play where the body stands once it has spent its rounds; return
    whether another subtask remains.

    The stop costs no call and closes the task as a `finish` at that pose, `Mission.closed_by`
    ``budget`` recording that the controller made it, so it scores as a failure.
    """
    engine.finish(episode_id, reason, require_approach=False, closed_by="budget")
    return not engine.load_state(episode_id).finished


def close_subtask(
    episode_id: str, state: episode_state.EpisodeState, reason: str,
    closed_by: episode_state.ClosedBy = "stall",
) -> bool:
    """Close a chained episode's active subtask on ``reason``; return whether another remains.

    The stall that would end a single-task play ends the task in play instead, and the task
    scores as a failure.
    """
    if not state.subtasks or state.finished:
        return False
    engine.finish(episode_id, reason, require_approach=False, closed_by=closed_by)
    return not engine.load_state(episode_id).finished

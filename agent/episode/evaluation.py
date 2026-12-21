"""Score what an episode found and what it cost, against its goal and its own survey.

An episode's areas are segmented from its own survey, so no room type or adjacency of the
house's answers them. `evaluate` reports the final answer against the goal's instances, the
floor the survey covered, the instances the captures placed, the navigation metrics and the
steps and metres spent.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from agent import types
from agent.mapping import nav
from agent.sim import world
from agent.state import EpisodeState


class Tally(BaseModel):
    """One prediction's hits and misses, both ways."""

    true_positive: int = Field(default=0, description="Claimed, and really there.")
    false_positive: int = Field(default=0, description="Claimed, and not there.")
    false_negative: int = Field(default=0, description="There, and never claimed.")

    @property
    def precision(self) -> float:
        """Of what was claimed, how much was real. ``0.0`` where nothing was claimed."""
        claimed = self.true_positive + self.false_positive
        return self.true_positive / claimed if claimed else 0.0

    @property
    def recall(self) -> float:
        """Of what was there, how much was claimed. ``0.0`` where nothing was there."""
        real = self.true_positive + self.false_negative
        return self.true_positive / real if real else 0.0

    @property
    def f1(self) -> float:
        """The harmonic mean of the two, ``0.0`` where either is zero."""
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p and r else 0.0


class Claimed(BaseModel):
    """One node `finish` named."""

    node_id: str
    label: str = Field(description="As the episode read it.")
    room: str = Field(description="Raw id of the area it sits in.")
    revealed: bool = Field(
        description="Whether the episode had actually revealed this node when it claimed it."
    )


class Evaluation(BaseModel):
    """What one episode found, and what it cost."""

    episode_id: str
    goal: Tally = Field(
        default_factory=Tally, description="The final answer against the fixed search target."
    )
    surveyed_cells: int = Field(
        default=0, description="Floor cells the survey covered on the episode's floor."
    )
    navigable_cells: int = Field(
        default=0, description="Navigable cells of the episode's floor, from its grid."
    )
    nodes_revealed: int = Field(default=0, description="Instances revealed in entered areas.")
    nodes_observed: int = Field(default=0, description="Instances the captures placed.")
    edges_walked: int = Field(default=0, description="Area crossings walked.")
    steps: int = 0
    metres: float = 0.0
    sr: float | None = Field(
        default=None, description="Success at any acceptable target."
    )
    spl: float | None = Field(
        default=None,
        description="SPL using the closest acceptable target as the optimal-path reference.",
    )
    ndtw: float | None = Field(
        default=None, description="nDTW against the route to the closest acceptable target."
    )
    tl: float | None = Field(default=None, description="Total navigation length in metres.")
    answered_step: int | None = Field(
        default=None, description="The step `finish` named an answer on, or absent."
    )
    answer: list[Claimed] = Field(
        default_factory=list,
        description="What the episode said satisfies its instruction.",
    )


def evaluate(state: EpisodeState, episode_id: str) -> Evaluation:
    """Score ``state`` on what its goal and its own survey can answer.

    Coverage is the surveyed share of the floor's navigable cells. ``nodes_observed`` is the
    instances the captures placed, which is what the episode found rather than what the house
    holds.
    """
    out = Evaluation(episode_id=episode_id)
    out.nodes_revealed = sum(len(nav.known_ids(state, room)) for room in state.graph.visited_rooms)
    out.nodes_observed = len(state.live.instances)
    floor_index = state.live.floor_index or 0
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    if grids:
        grid = grids[max(0, min(floor_index, len(grids) - 1))]
        out.navigable_cells = sum(row.count(False) for row in grid.get("blocked") or [])
        out.surveyed_cells = len(state.live.evidence.floor_cells.get(floor_index) or set())
    out.edges_walked = len({tuple(sorted(edge)) for edge in state.graph.traversed_edges})
    out.steps = state.graph.steps
    out.metres = state.graph.metres
    if state.navigation_metrics is not None:
        out.sr = state.navigation_metrics.sr
        out.spl = state.navigation_metrics.spl
        out.ndtw = state.navigation_metrics.ndtw
        out.tl = state.navigation_metrics.tl
    if state.mission is not None:
        out.answered_step = state.mission.answered_step
        out.answer = [_claimed(state, one) for one in state.mission.answer]
        _score_goal(state, out.goal)
    return out


def _score_goal(state: EpisodeState, tally: Tally) -> None:
    """Score the final node ids against a fixed goal, which any one target answers."""
    mission = state.mission
    if mission is None or mission.goal is None:
        return
    expected = {target.node_id for target in mission.goal.targets}
    claimed = {answer.node_id for answer in mission.answer if answer.node_id}
    hits = expected & claimed
    tally.true_positive = int(bool(hits))
    tally.false_negative = int(not hits)
    tally.false_positive = len(claimed - expected)


def _claimed(state: EpisodeState, named: types.NodeRef) -> Claimed:
    """One claim, with whether the episode ever revealed the node.

    An ``unknown`` reference sits on no node and in no area, so it carries its words and
    nothing else, ``revealed`` false.
    """
    if named.kind == "unknown":
        return Claimed(node_id="", label=named.label, room="", revealed=False)
    return Claimed(
        node_id=named.node_id,
        label=named.label,
        room=named.room,
        revealed=named.node_id in nav.known_ids(state, named.room)
        or named.node_id == named.room,
    )

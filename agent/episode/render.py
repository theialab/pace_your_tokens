"""Render a domain outcome as the text a step reads.

The only module that formats an `agent.episode.outcomes` value. Every other function in `agent.episode` returns a model, so a caller reading a
fact reads a field and the wording lives here alone.

The wording of a step's result is what `agent.records.replay` matches and what every archived
transcript carries, so these strings are held to the byte.
"""

from __future__ import annotations

import math

from agent import benchmarks, types
from agent.episode import text_map
from agent.episode import evaluation as evaluation_models
from agent.episode import outcomes

# ── Verbs ───────────────────────────────────────────────────────────────────


def _in(room: str) -> str:
    """The `` in <area>`` clause, or "" for an episode that segments no areas."""
    return f" in {room}" if room else ""


def _listed(room: str, names: list[str]) -> list[str]:
    """``names`` folded by `types.collapse_categories`, or each one in an episode with no areas."""
    return types.collapse_categories(names) if room else names


def rotate(value: outcomes.Rotated) -> str:
    """One rotation result."""
    if not value.status.is_ok():
        return f"declined: {value.status.message}"
    return (
        f"rotated {value.degrees:g} degrees{_in(value.room)};"
        f" now facing {round(math.degrees(value.heading))} degrees"
    )


def look(value: outcomes.LookOutcome) -> str:
    """One `look`'s result."""
    if value.pose_repeated:
        return (
            f"this pose{_in(value.room)} was already captured, so this look rendered nothing --"
            " look in another direction, or move on."
        )
    if value.revealed:
        names = [node.label for node in value.revealed]
        thing = "thing" if len(names) == 1 else "things"
        msg = (
            f"noticed {len(names)} new {thing}{_in(value.room)}:"
            f" {', '.join(_listed(value.room, names))}."
        )
    elif value.glimpse is not None:
        msg = (
            f"nothing new noticed{_in(value.room)} from here -- look in another direction,"
            " or move on."
        )
    else:
        msg = f"this look produced no new observation{_in(value.room)}."
    if value.new_instances is not None:
        visible = ", ".join(
            _listed(value.room, [node.label for node in value.visible])
        ) or "none"
        msg += (
            f" Visible here now: {visible}."
            f" New instances{' across all areas' if value.room else ''}: {value.new_instances}."
            f" New surveyed floor cells: {value.new_surveyed_cells or 0}."
        )
    return msg + _elsewhere(value)


def _elsewhere(value: outcomes.LookOutcome) -> str:
    """The clause naming what this glance saw standing in another room."""
    if not value.elsewhere:
        return ""
    names = [node.label for node in value.elsewhere]
    thing = "thing" if len(names) == 1 else "things"
    return (
        f" Through an opening, {len(names)} {thing} standing in another room:"
        f" {', '.join(types.collapse_categories(names))}."
    )


def _facing(value: outcomes.WalkOutcome) -> str:
    """The clause naming the way the body ends up facing, empty where no body walked."""
    if value.heading is None:
        return ""
    return f" Now facing {round(math.degrees(value.heading))} degrees."


def _walk_continuation(value: outcomes.WalkOutcome) -> str:
    """What to do after a live walk, with the body's line to an object destination."""
    progress = ""
    if value.reroutes:
        plural = "s" if value.reroutes > 1 else ""
        progress = f" Rerouted around {value.reroutes} collision{plural} on the way."
    if value.new_surveyed_cells is not None:
        progress += (
            f" New surveyed floor cells: {value.new_surveyed_cells}."
            f" Distance since last look: {value.metres_since_look or 0.0:.1f} m."
        )
    if value.observation_required:
        progress += " Call move with face left, right, up or down before walking again."
    beside = benchmarks.beside_target(
        value.toward, value.target_distance_m, value.target_in_sight, value.target_rendered,
    )
    if value.reached:
        arrival = f" Arrived at {value.toward}." if value.toward else ""
        if value.stopped_by == "target_reached":
            arrival = f" Stopped short of the planned stop: {value.toward} came within reach."
        return arrival + beside + progress
    left = (
        f" About {value.remaining_metres:.1f} m remains."
        if value.remaining_metres
        else ""
    )
    if value.stopped_by == "closest_approach":
        return (
            f" Stopped at the closest surveyed approach to {value.toward}: no reached floor within"
            f" {benchmarks.SUCCESS_RADIUS_M:g} m of it is surveyed yet.{beside} Look from here, or walk"
            f" a frontier toward {value.toward}."
        ) + progress
    if value.stopped_by == "target_closed":
        return (
            f" Stopped short of {value.toward}: captures on the way surveyed past it, so it no"
            " longer leads to unseen floor."
        ) + progress
    if value.stopped_by == "segment_limit":
        return (
            f" Paused on the way to {value.toward}.{left} Rank from this fresh pose before"
            f" choosing whether to continue toward {value.toward}."
        ) + progress
    recorded = (
        " The collision point is recorded; the next path or walk plans around it. The"
        f" collision rules out this route, not {value.toward}: look from this stop, or walk to"
        " another frontier."
        if value.contact_cells else ""
    )
    return (
        f" Stopped by {value.stopped_by} before reaching {value.toward}.{left}{beside}{recorded}"
        + progress
    )



def walk(value: outcomes.WalkOutcome) -> str:
    """Report the ground covered, rooms crossed, and ending heading.

    A route inside one room covers ground without crossing a boundary. Each reads as its own
    line, and ``already in`` describes a call that moved nothing at all. A walk with no
    ``from_room``, in an episode that segments no areas, reports its metres alone. Each accepted
    call costs one step.
    """
    if not value.from_room and not value.path:
        if not value.metres:
            return f"nothing walked.{_facing(value)}" + _walk_continuation(value)
        return f"walked {value.metres:.1f} m.{_facing(value)}" + _walk_continuation(value)
    if not value.path and not value.metres:
        if value.heading is not None:
            return f"No movement in {value.from_room}.{_facing(value)}" + _walk_continuation(value)
        return f"already in {value.from_room}; nothing walked." + _walk_continuation(value)
    if not value.path:
        line = (
            f"walked {value.metres:.1f} m inside {value.to_room}, crossing into no other"
            f" area.{_facing(value)}"
        )
        return line + _walk_continuation(value)
    route = " -> ".join([value.from_room, *value.path])
    line = f"walked {route}"
    if value.metres:
        line += f" -- {value.metres:.1f} m"
    line += "."
    if value.entered:
        line += f" First time in {', '.join(value.entered)}."
    return line + _facing(value) + _walk_continuation(value)


def finish(value: outcomes.FinishOutcome) -> str:
    """One `finish`'s result. An object answer reads the names its token shows, such as
    ``tv`` or ``tv/monitor``."""
    gave_up = f", next step {value.next_step}" if value.next_step and not value.answer else ""
    if value.next_task:
        closed = f"task closed with {_named(value)}" if value.answer else f"task closed{gave_up}"
        return f"{closed}; next task: {value.next_task}"
    if not value.answer:
        return f"episode finished{gave_up}"
    return f"answered with {_named(value)}"


def _named(value: outcomes.FinishOutcome) -> str:
    """The answer's objects by their token's names and its areas by id."""
    return ", ".join(text_map.category_of(one.label) if one.kind == "object" else one.label
                     for one in value.answer)


def closing(value: outcomes.FinishOutcome) -> str:
    """The line `finish` reports, over its result."""
    if value.answer and not value.covered:
        return f"episode {value.episode_id} finished: {finish(value)}."
    return (
        f"episode {value.episode_id} finished: every visited room was judged explored,"
        " with no ??? edges left."
    )


def evaluation(value: evaluation_models.Evaluation) -> str:
    """One `evaluate`'s result, as the report it renders."""
    tally = value.goal
    lines = [
        f"** {value.episode_id} **",
        "",
        f"{'goal':<20} P {tally.precision:.2f}  R {tally.recall:.2f}  F1 {tally.f1:.2f}"
        f"   ({tally.true_positive} right, {tally.false_positive} wrong,"
        f" {tally.false_negative} missed)",
        "",
        f"surveyed {value.surveyed_cells}/{value.navigable_cells} navigable cells,"
        f" {value.nodes_revealed}/{value.nodes_observed} instances,"
        f" {value.edges_walked} crossings",
    ]
    cost = f"{value.steps} step(s)"
    if value.metres:
        cost += f", {value.metres:.1f} m"
    lines.append(cost + ".")
    if value.tl is not None:
        scores = [f"TL {value.tl:.1f} m"]
        if value.sr is not None and value.spl is not None and value.ndtw is not None:
            scores = [
                f"SR {value.sr:.2f}",
                f"SPL {value.spl:.2f}",
                f"nDTW {value.ndtw:.2f}",
                *scores,
            ]
        lines.append("  ".join(scores))
    if value.answered_step is None:
        lines.append("The episode named no answer.")
    else:
        lines.append(f"Answered on step {value.answered_step}:")
        for claim in value.answer:
            seen = "" if claim.revealed else "  -- never revealed in play"
            lines.append(f"  {claim.label} in {claim.room}{seen}")
    return "\n".join(lines)

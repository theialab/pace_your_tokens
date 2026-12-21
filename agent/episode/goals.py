"""Word a benchmark goal category as an instruction and bind its instances to house nodes."""

from __future__ import annotations

import math
from typing import Any

import a11

from agent.sim import world
from agent.state import NodeRef, SearchGoal


def node_bounds(node: dict[str, Any]) -> tuple[list[float], list[float]] | None:
    """One object's finite axis-aligned bounds."""
    low, high = node.get("aabb_min"), node.get("aabb_max")
    if (
        not isinstance(low, list)
        or not isinstance(high, list)
        or len(low) < 3
        or len(high) < 3
    ):
        return None
    bounds = [(float(low[axis]), float(high[axis])) for axis in range(3)]
    if (
        not any(upper > lower for lower, upper in bounds)
        or not all(math.isfinite(value) for pair in bounds for value in pair)
    ):
        return None
    return [pair[0] for pair in bounds], [pair[1] for pair in bounds]


def node_position(node: dict[str, Any], floor_y: float | None = None) -> list[float] | None:
    """An object's bounds centre, placed on ``floor_y`` when routing a body."""
    bounds = node_bounds(node)
    if bounds is None:
        return None
    low, high = bounds
    point = [(lower + upper) / 2 for lower, upper in zip(low, high)]
    if floor_y is not None:
        point[1] = float(floor_y)
    return point


def instruction(category: str) -> str:
    """The search instruction for one category: ``Could you find a <category>?``."""
    return f"Could you find {indefinite(category)}?"


def indefinite(category: str) -> str:
    """``category`` after its indefinite article: ``a chair``, ``an oven``."""
    return f"{'an' if category[:1].lower() in 'aeiou' else 'a'} {category}"


def bind(
    dataset: str,
    house: str,
    category: str,
    instances: set[str],
    reachable_rooms: set[str] | list[str],
) -> SearchGoal:
    """Bind a benchmark's goal set, the node ids ``instances``, under its own ``category``.

    The category stays as the benchmark writes it, so an open-vocabulary goal keeps its
    vocabulary. Targets are the instances in ``reachable_rooms``, ordered by node id.
    """
    targets: list[NodeRef] = []
    for room in sorted(reachable_rooms):
        for node in world.room_tree_nodes(dataset, house, room):
            if node.get("type") == "object" and str(node["id"]) in instances:
                targets.append(NodeRef(
                    kind="object",
                    node_id=str(node["id"]),
                    room=room,
                    label=str(node.get("category") or category),
                ))
    if not targets:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=f"no reachable {category} in {dataset}/{house}",
        ).to_exception()
    targets.sort(key=lambda reference: reference.node_id)
    return SearchGoal(category=category, targets=targets)

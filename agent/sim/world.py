"""Read a house's materialized ground truth.

``scripts/datasets/hm3d.py materialize`` writes each HM3D scene under the data root's ``gt/``:
one markdown file per region, plus an ``index.json`` sidecar carrying the regions, their
containment trees, their centroids and floors, and one walkability grid per floor. This module
reads those files and nothing else, so it imports no simulator.

A region carries no room type and the index no connectivity: an episode's areas are segmented
from its own survey and its edges walked. Episode creation and spawn placement read the regions;
nothing read here reaches a playing model.

The data root is `agent.state.DATA_ROOT`, so one variable moves the ground truth, the
episodes and the node store together.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from typing import Any

import a11

from agent import state as episode_state

GT_DIR = episode_state.DATA_ROOT / "gt"
EPISODES_DIR = episode_state.DATA_ROOT / "episodes"

#: Semantic surfaces represented in geometry but omitted from object graphs.
SURFACE_CATEGORIES = frozenset({"wall", "floor", "ceiling"})
SURFACE_CATEGORY_ALIASES = frozenset({*SURFACE_CATEGORIES, "ceiling wall"})
_SURFACE_CATEGORY_KEYS = frozenset(
    re.sub(r"[\s_-]+", "", category.casefold())
    for category in SURFACE_CATEGORY_ALIASES
)

#: Categories present in nearly every indoor room type regardless of function.
STRUCTURAL_CATEGORIES = {*SURFACE_CATEGORY_ALIASES, "window"}


def is_surface_category(category: str) -> bool:
    """Whether a raw or rendered category names a semantic room surface."""
    key = re.sub(r"[\s_-]+", "", category.strip().casefold())
    return key in _SURFACE_CATEGORY_KEYS


def surface_kind(category: str) -> str | None:
    """Canonical room-surface kind carried into typed observed-instance state."""
    key = re.sub(r"[\s_-]+", "", category.strip().casefold())
    if key == "floor":
        return "floor"
    if key == "wall":
        return "wall"
    if key in {"ceiling", "ceilingwall"}:
        return "ceiling"
    return None


@lru_cache(maxsize=64)
def house_index(dataset: str, house: str) -> dict[str, Any]:
    """The house's ``index.json``, cached per house.

    ``rooms`` maps a raw region id to its ``region_id``, ``file``, containment ``tree``,
    centroid, bounds and floors.

    Raises:
        StatusException: `FAILED_PRECONDITION` where the house is not materialized,
            `DATA_LOSS` where its index is unreadable.
    """
    path = GT_DIR / dataset / house / "index.json"
    if not path.exists():
        raise a11.Status(
            code=a11.StatusCode.FAILED_PRECONDITION,
            message=(
                f"{dataset}/{house} has no materialized index -- run"
                f" `python scripts/datasets/hm3d.py materialize --scene {house}` first."
            ),
        ).to_exception()
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError) as exc:
        raise a11.Status(
            code=a11.StatusCode.DATA_LOSS, message=f"unreadable index at {path}: {exc}"
        ).to_exception() from exc


def render_room_body(tree: dict[str, Any], root_id: str) -> list[tuple[str, str | None]]:
    """One room's containment tree as the indented body of its ground-truth document.

    ``(line_text, node_id)`` per line, four spaces per level of containment, the category text
    alone. The caller adds the ``# <label>`` heading above it and records each line number into
    the index's ``nodes``, so a duplicate category stays redactable by id.

    Children are walked in sorted id order, so re-materializing a house writes the same lines.
    `agent.sim.materialize` renders through this.
    """
    children_of: dict[str, list[str]] = {}
    for edge in tree["edges"]:
        children_of.setdefault(edge["source"], []).append(edge["target"])
    nodes_by_id = {node["id"]: node for node in tree["nodes"]}

    lines: list[tuple[str, str | None]] = []

    def walk(node_id: str, depth: int) -> None:
        for child_id in sorted(children_of.get(node_id, [])):
            lines.append(("    " * depth + nodes_by_id[child_id]["category"], child_id))
            walk(child_id, depth + 1)

    walk(root_id, 1)
    return lines


def is_materialized(dataset: str, house: str) -> bool:
    """Whether the house carries a materialized index."""
    return (GT_DIR / dataset / house / "index.json").exists()


def materialized_houses(dataset: str | None = None) -> list[tuple[str, str]]:
    """Every ``(dataset, house)`` already written under `GT_DIR`, sorted.

    A house is listed once its ``index.json`` is there, which is what every read below needs.
    """
    if not GT_DIR.is_dir():
        return []
    found: list[tuple[str, str]] = []
    for dataset_dir in sorted(GT_DIR.iterdir()):
        if not dataset_dir.is_dir() or (dataset is not None and dataset_dir.name != dataset):
            continue
        for house_dir in sorted(dataset_dir.iterdir()):
            if (house_dir / "index.json").is_file():
                found.append((dataset_dir.name, house_dir.name))
    return found


def room_ids(dataset: str, house: str) -> list[str]:
    """Every raw room id in the house."""
    return list(house_index(dataset, house)["rooms"])


def scene_id(dataset: str, house: str) -> str:
    """The HM3D scene ``house`` was materialized from.

    The index records the id rather than the asset paths, so
    `agent.sim.assets.scene_paths` resolves them against the configured asset root
    and one variable moves the scenes.
    """
    return house_index(dataset, house).get("scene_id") or house


def region_floors(dataset: str, house: str, room: str) -> list[int]:
    """Every floor index ``room`` occupies, lowest first.

    A list rather than one index: a stairwell hall opens off one storey and carries a landing on
    the next, so it is drawn on both and admits a pose on both.
    `agent.sim.materialize.region_floors` decides the set from where the region's
    objects stand.
    """
    return [int(one) for one in house_index(dataset, house)["rooms"][room]["floors"]]


@lru_cache(maxsize=64)
def live_map_grids(dataset: str, house: str, body: str = "habitat") -> list[dict[str, Any]]:
    """One navmesh-derived walkability grid per floor, its ``blocked`` raster ``body``'s.

    ``{gh, gw, min_x, min_z, voxel_m, floor_y, blocked}``, where ``min_x``/``min_z`` are the
    real world position of cell (0, 0). The origin is exact, so a world-metres trajectory, a
    view cone and the grid share one coordinate system. ``blocked`` comes from the navmesh
    baked for `agent.sim.BODIES` entry ``body``: the index keeps the ``habitat``
    body's as ``blocked`` and every other body's under ``blocked_by_body``, each sampled at the
    same cell centres, so a cell id means one place whatever the body.

    ``[]`` for a house with no grids recorded.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` where the index holds no raster for ``body``.
    """
    grids = []
    for grid in house_index(dataset, house).get("live_map_grids", []):
        rasters = grid.get("blocked_by_body", {})
        if body != "habitat" and body not in rasters:
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message=(
                    f"{dataset}/{house} has no {body} body raster -- run"
                    " `python scripts/rebake_navmesh.py` first."
                ),
            ).to_exception()
        grids.append({
            **{key: value for key, value in grid.items() if key != "blocked_by_body"},
            **({"blocked": rasters[body]} if body != "habitat" else {}),
        })
    return grids


def room_tree_nodes(dataset: str, house: str, room: str) -> list[dict[str, Any]]:
    """Every node in ``room``'s tree, each with its own ``aabb_min``/``aabb_max``/``category``.

    Ground truth for goal binding and scoring alone; the live map never reads them.
    """
    tree = house_index(dataset, house)["rooms"][room]["tree"]
    return tree["nodes"] if tree else []

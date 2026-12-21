"""Render one HM3D scene to the ground-truth documents `agent.sim.world` reads.

``python scripts/datasets/hm3d.py materialize --scene <scene_id>`` is the entry point.
The output is one ``region_<n>.md`` per region and an ``index.json`` sidecar: ``live``,
``scene_id``, each region's containment ``tree``, ``region_centroid``/``region_aabb_min``/
``region_aabb_max``/``floors``, each tree node's own ``aabb_min``/``aabb_max``, and one
``live_map_grids`` entry per floor.

``label`` is ``null``: HM3D's semantic export carries no room type. ``edges`` is empty:
connectivity is discovered by walking. A region's reveal order comes from real captures, which
leaves ``tree`` serving goal binding and scoring alone; play never reads it.

## Where each field comes from

`agent.sim.sim` is the only importer of habitat-sim, so everything here reads the
scene through `sim.Scene.regions` and `sim.Navmesh`. The containment relations come from
`agent.mapping.relations`, the vendored VLA-3D algorithm, from object boxes alone.

The tree shape -- room, structure and object nodes, ``on`` and ``in`` edges, one collapsed
structure node per room per kind except walls -- is `object_tree.py`'s in the sibling
`semantic_game` repo, ported rather than imported: that module reads a pre-existing
``relationships`` field, which HM3D has none of.

## Which storeys a region occupies

``floors`` is a list, not an index: a stairwell hall opens off one storey and carries a landing
on the next, and both draw a label on the map and admit a pose. `region_floors` reads it off
where the region's objects stand. The bounds cannot answer it -- a double-height hall's own
vertical extent covers both storeys whichever way it is measured, and an upstairs room with one
picture hung down the stairwell covers both too.

## Region geometry

`SemanticRegion.aabb` reads all zeros for every HM3D region, so `region_geometry` aggregates the
member objects' bounds instead, placeable objects only. Including a region's walls, floor and
ceiling moves its centroid by about half a metre horizontally at most. A
region holding no placeable object at all falls back to every object it has.

## What is not written

``points``, ``scene_paths`` and ``habitat_grid_maps`` are absent. The first was per-room object
samples from a walked capture tour, which nothing reads. The second held absolute asset paths, which
``scene_id`` and ``$HM3D_ASSET_ROOT`` resolve instead. The third was fetched from a sibling
repository's own server over HTTP.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import a11

from agent import sim as sim_package
from agent.sim import world
from agent.mapping import relations
from agent.sim import sim

#: Categories no ``hanging_on`` relation is believed for, and the footprint in square metres
#: above which one is not. Both are `object_tree.py`'s own filter: VLA-3D computes
#: ``hanging_on`` from bounds alone, which hangs a dining table off a wall it abuts.
HANGING_IMPLAUSIBLE = frozenset({"desk", "table", "dining table", "chair", "computer", "stairs"})
HANGING_MAX_FOOTPRINT_M2 = 3.0

#: What puts a region on a storey: this share of its placeable objects standing on that storey,
#: and at least this many of them. A region clearing neither on any storey falls back to the one
#: its median object height is nearest, so every region names at least one.
#:
#: Both thresholds separate a room that occupies two storeys from a room that merely has an
#: object or two reaching into the next: a double-height hall with a tenth of its objects on
#: the upper storey takes both, and an upstairs room with a few objects down the stairwell
#: takes its own storey alone.
ROOM_FLOOR_MIN_SHARE = 0.08
ROOM_FLOOR_MIN_OBJECTS = 4

#: How far below a storey's own surface an object still counts as standing on it. A floor mat
#: reads a few centimetres under the navmesh height it sits on.
ROOM_FLOOR_SLACK_M = 0.4

#: Version of the generated live ground-truth index. A mismatch rebuilds the scene when the
#: materializer next runs, so stored node types cannot drift from capture-time node ids.
MATERIALIZATION_SCHEMA_VERSION = 2


def _sorted_ids(ids: list[str]) -> list[str]:
    """Semantic ids in numeric order, non-numeric ones after them.

    Every id here is a semantic id in text and sorts numerically. `scene_graph_io.py`'s own
    convention, and what makes a re-materialized tree write the same lines.
    """
    return sorted(ids, key=lambda one: (0, int(one)) if one.isdigit() else (1, one))


def _with_bounds(objects: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``sim.Scene.regions``' objects in the shape `agent.mapping.relations` takes.

    Adds the eight ``bbox`` corners the relation tests read, and the two AABB
    corners the tree nodes and the region geometry carry. ``heading`` is 0 for every HM3D
    instance, so the corners are every combination of each axis's min and max.
    """
    out = []
    for obj in objects:
        center, size = obj["center"], obj["size"]
        enriched = {
            **obj,
            "bbox": relations.object_aabb_corners(center, size),
            "aabb_min": [c - s / 2 for c, s in zip(center, size, strict=True)],
            "aabb_max": [c + s / 2 for c, s in zip(center, size, strict=True)],
        }
        out.append(enriched)
    return out


def region_geometry(objects: list[dict[str, Any]]) -> tuple[list[float], list[float], list[float]]:
    """One region's centroid and AABB corners, from its members' own bounds.

    Placeable objects alone, falling back to every object where the region holds none. The
    centroid is the midpoint of the aggregate, which is what ranks a pose against a region
    horizontally; which storeys the region occupies is `region_floors`' separate answer.
    """
    if not objects:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    placeable = [one for one in objects if one["category"] not in world.SURFACE_CATEGORIES] or objects
    low = [min(one["aabb_min"][axis] for one in placeable) for axis in range(3)]
    high = [max(one["aabb_max"][axis] for one in placeable) for axis in range(3)]
    return [(a + b) / 2 for a, b in zip(low, high, strict=True)], low, high


def storey_of(floor_ys: list[float], y: float) -> int:
    """The storey ``y`` stands on: the highest surface at or `ROOM_FLOOR_SLACK_M` below it,
    else the lowest. ``floor_ys`` may come in any order; `map_grids` appends storeys.

    Distinct from `agent.sim.sim.floor_for`, which takes the *nearest* surface. A
    2.2 m-high object on a floor at 0.16 with the next at 3.17 is nearer the one above it and
    stands on the one below, so a pose is filed by nearest and an object by what carries it.
    """
    under = [index for index, floor_y in enumerate(floor_ys) if y >= floor_y - ROOM_FLOOR_SLACK_M]
    if under:
        return max(under, key=lambda index: floor_ys[index])
    return min(range(len(floor_ys)), key=lambda index: floor_ys[index])


def region_floors(objects: list[dict[str, Any]], floor_ys: list[float]) -> list[int]:
    """Every storey ``objects`` occupies, lowest first.

    A region occupies a storey once `ROOM_FLOOR_MIN_SHARE` of its placeable objects and at
    least `ROOM_FLOOR_MIN_OBJECTS` of them stand on it, so a stairwell hall reads as both the
    floor it opens off and the landing above it, and both get a label on the map and admit a
    pose. Falling through leaves the one storey the median object height is nearest.
    """
    if not floor_ys:
        return [0]
    placeable = [one for one in objects if one["category"] not in world.SURFACE_CATEGORIES] or objects
    if not placeable:
        return [0]
    counts = [0] * len(floor_ys)
    for one in placeable:
        counts[storey_of(floor_ys, one["center"][1])] += 1
    occupied = [
        index
        for index, count in enumerate(counts)
        if count >= ROOM_FLOOR_MIN_OBJECTS and count / len(placeable) >= ROOM_FLOOR_MIN_SHARE
    ]
    if occupied:
        return sorted(occupied, key=lambda index: floor_ys[index])
    heights = sorted(one["center"][1] for one in placeable)
    median = heights[len(heights) // 2]
    return [min(range(len(floor_ys)), key=lambda i: abs(floor_ys[i] - median))]


def _hanging_implausible(obj: dict[str, Any]) -> bool:
    """Whether to drop a ``hanging_on`` relation naming ``obj`` as the hanging one."""
    if obj["category"] in HANGING_IMPLAUSIBLE:
        return True
    size = obj["size"]
    return len(size) >= 2 and size[0] * size[1] > HANGING_MAX_FOOTPRINT_M2


def _supporter_of(
    found: dict[str, dict[str, list[str]]], objects_by_id: dict[str, dict[str, Any]]
) -> dict[str, tuple[str, str]]:
    """The one object each object rests on, as ``{object_id: (supporter_id, relation)}``.

    ``on`` wins over ``in`` and ``in`` over ``hanging_on``, first relation to name an object
    keeping it. `object_tree.py`'s own priority order.
    """
    supporter_of: dict[str, tuple[str, str]] = {}
    for relation in ("on", "in", "hanging_on"):
        for supporter, resting in found.get(relation, {}).items():
            if supporter not in objects_by_id:
                continue
            for object_id in resting:
                if object_id not in objects_by_id or object_id in supporter_of:
                    continue
                if relation == "hanging_on" and _hanging_implausible(objects_by_id[object_id]):
                    continue
                supporter_of[object_id] = (supporter, relation)
    return supporter_of


def build_region_tree(region_id: str, objects: list[dict[str, Any]]) -> dict[str, Any]:
    """One room-rooted containment tree over ``objects``.

    ``{"nodes", "edges", "stats"}``, the shape `agent.sim.world.room_tree_nodes` reads
    goal and scoring nodes from. Structure nodes come
    first, then the placeable objects in semantic-id order, each edge running from its container.

    Every room carries a ``floor`` node whether or not HM3D annotated one, and an object no
    relation places hangs off it, so the tree is rooted for every object in the region.

    ``stats.cycle_fixups`` counts the objects reparented onto the floor to break a containment
    cycle. VLA-3D's relations are computed per pair, so two objects can each rest on the other;
    the pass below repeats until every object is reachable from the room.
    """
    room_id = f"region_{region_id}"
    objects_by_id = {one["object_id"]: one for one in objects}
    structure_kind_of = {
        object_id: one["category"]
        for object_id, one in objects_by_id.items()
        if one["category"] in world.SURFACE_CATEGORIES
    }
    placeable_ids = {
        object_id
        for object_id, one in objects_by_id.items()
        if one["category"] not in world.SURFACE_CATEGORIES
    }
    supporter_of = _supporter_of(relations.compute_containment(objects), objects_by_id)

    # (node id, kind, the one semantic id it stands for). A wall is one node per
    # object and carries that object's own bounds; a ceiling or a floor collapses to one node
    # per room and has no single instance behind it.
    structure_nodes: list[tuple[str, str, str | None]] = []
    for object_id in _sorted_ids([o for o, k in structure_kind_of.items() if k == "wall"]):
        structure_nodes.append((sim.node_id_for(region_id, "wall", object_id), "wall", object_id))
    if "ceiling" in structure_kind_of.values():
        structure_nodes.append((sim.node_id_for(region_id, "ceiling", 0), "ceiling", None))
    floor_id = sim.node_id_for(region_id, "floor", 0)
    structure_nodes.append((floor_id, "floor", None))
    structure_ids = {node_id for node_id, _, _ in structure_nodes}

    def node_id_of(object_id: str) -> str:
        """One placeable object's node id, from its own category."""
        return sim.node_id_for(region_id, objects_by_id[object_id]["category"], object_id)

    def container_of(supporter_id: str) -> tuple[str, str] | None:
        """``supporter_id``'s node id and the edge type reaching it, or ``None``."""
        kind = structure_kind_of.get(supporter_id)
        if kind is not None:
            return sim.node_id_for(region_id, kind, supporter_id), "in"
        if supporter_id in placeable_ids:
            category = objects_by_id[supporter_id]["category"]
            return sim.node_id_for(region_id, category, supporter_id), "in"
        return None

    parent_of: dict[str, tuple[str, str]] = {}
    for object_id in _sorted_ids(list(placeable_ids)):
        entry = supporter_of.get(object_id)
        if entry is None:
            parent_of[object_id] = (floor_id, "on")
            continue
        supporter_id, relation = entry
        resolved = container_of(supporter_id)
        edge_type = "on" if relation in ("on", "hanging_on") else "in"
        parent_of[object_id] = (
            (resolved[0], edge_type) if resolved is not None else (floor_id, "on")
        )

    cycle_fixups = 0
    for _ in range(len(placeable_ids) + 1):
        children_of: dict[str, list[str]] = {}
        for object_id, (parent_id, _) in parent_of.items():
            children_of.setdefault(parent_id, []).append(node_id_of(object_id))
        reached = {room_id} | structure_ids
        stack = list(reached)
        while stack:
            for child in children_of.get(stack.pop(), []):
                if child not in reached:
                    reached.add(child)
                    stack.append(child)
        stranded = [
            object_id for object_id in placeable_ids if node_id_of(object_id) not in reached
        ]
        if not stranded:
            break
        for object_id in stranded:
            parent_of[object_id] = (floor_id, "on")
            cycle_fixups += 1

    nodes: list[dict[str, Any]] = [
        {"id": room_id, "type": "room", "region_name": "room", "clip_text": "room"}
    ]
    edges: list[dict[str, Any]] = []
    for node_id, kind, source_id in structure_nodes:
        node = {
            "id": node_id,
            "type": "structure",
            "structure_kind": kind,
            "category": kind,
            "clip_text": kind,
        }
        if source_id is not None:
            node["aabb_min"] = objects_by_id[source_id]["aabb_min"]
            node["aabb_max"] = objects_by_id[source_id]["aabb_max"]
        nodes.append(node)
        edges.append({"source": room_id, "target": node_id, "type": "in"})
    for object_id in _sorted_ids(list(placeable_ids)):
        obj = objects_by_id[object_id]
        node_id = node_id_of(object_id)
        node = {
            "id": node_id,
            "type": "object",
            "category": obj["category"],
            "clip_text": obj["category"],
            "aabb_min": obj["aabb_min"],
            "aabb_max": obj["aabb_max"],
        }
        nodes.append(node)
        parent_id, edge_type = parent_of[object_id]
        edges.append({"source": parent_id, "target": node_id, "type": edge_type})

    return {
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "object_count": len(placeable_ids),
            "structure_count": len(structure_nodes),
            "cycle_fixups": cycle_fixups,
        },
    }


def map_grids(scene_id: str, kept: list[float] | None = None) -> list[dict[str, Any]]:
    """One navmesh-derived walkability grid per floor, in `world.live_map_grids`' own shape.

    ``kept`` lists floor heights an earlier materialization recorded, in its order. They keep
    their indices, so a recorded floor index keeps its meaning, and every storey
    `sim.Navmesh.floor_heights` reads at least `sim.FLOOR_MIN_SEPARATION_M` from all of them
    follows, lowest first.

    ``min_x``/``min_z`` are the navmesh's own low corner, so they are the exact world position
    of cell (0, 0) and the grid needs no fitting against anything. ``blocked`` is the complement
    of what the navmesh admits, row-major, which `agent.mapping.wire.pack_bits` bit-packs
    before it crosses a port. ``blocked_by_body`` holds every other `sim_package.BODIES` entry's
    raster, sampled at the same cell centres from the navmesh baked for that body.
    """
    navmesh = sim.Navmesh(sim_package.DATASET, scene_id, scene_id=scene_id)
    min_x, min_z = navmesh.bounds()
    kept = kept or []
    grids = []
    for floor_y in [*kept, *(
        found for found in navmesh.floor_heights()
        if all(abs(found - one) >= sim.FLOOR_MIN_SEPARATION_M for one in kept)
    )]:
        walkable = navmesh.walkable(floor_y)
        grids.append({
            "gh": len(walkable),
            "gw": len(walkable[0]) if walkable else 0,
            "min_x": min_x,
            "min_z": min_z,
            "voxel_m": sim.MAP_VOXEL_M,
            "floor_y": floor_y,
            "blocked": [[not cell for cell in row] for row in walkable],
        })
    for body in sim_package.BODIES:
        if body == sim_package.DEFAULT_BODY:
            continue
        other = sim.Navmesh(sim_package.DATASET, scene_id, scene_id=scene_id, body=body)
        for grid in grids:
            grid.setdefault("blocked_by_body", {})[body] = [
                [not cell for cell in row] for row in other.walkable_on(grid)
            ]
    return grids


def materialize_scene(scene_id: str, force: bool = False) -> Path:
    """Write ``scene_id``'s ground truth under `world.GT_DIR`, and return its ``index.json``.

    A scene already carrying an index is left alone unless ``force``. Stale ``.md`` files are
    removed first, so a re-materialization that finds fewer regions leaves none behind.

    Args:
        scene_id: An HM3D scene directory name.
        force: Whether to re-render a scene already materialized.

    Raises:
        StatusException: ``FAILED_PRECONDITION`` where habitat-sim is absent, ``NOT_FOUND``
            where the scene's assets are, and ``DATA_LOSS`` where the semantic export carries
            no region at all.
    """
    house_dir = world.GT_DIR / sim_package.DATASET / scene_id
    index_path = house_dir / "index.json"
    try:
        current = json.loads(index_path.read_text()) if index_path.exists() else {}
    except (OSError, json.JSONDecodeError):
        current = {}
    if current.get("materialization_schema_version") == MATERIALIZATION_SCHEMA_VERSION and not force:
        return index_path

    sim.require()
    grids = map_grids(
        scene_id, [float(grid["floor_y"]) for grid in current.get("live_map_grids", [])],
    )
    scene = sim.open_scene(sim_package.DATASET, scene_id, with_depth=False, scene_id=scene_id)
    try:
        regions = {
            region_id: _with_bounds(objects) for region_id, objects in scene.regions().items()
        }
    finally:
        scene.close()
    if not regions:
        raise a11.Status(
            code=a11.StatusCode.DATA_LOSS,
            message=f"{sim_package.DATASET}/{scene_id} carries no annotated region",
        ).to_exception()

    house_dir.mkdir(parents=True, exist_ok=True)
    for stale in house_dir.glob("*.md"):
        stale.unlink()

    floor_ys = [grid["floor_y"] for grid in grids]
    rooms: dict[str, Any] = {}
    nodes: dict[str, Any] = {}
    for region_id in _sorted_ids(list(regions)):
        objects = regions[region_id]
        room_id = f"region_{region_id}"
        tree = build_region_tree(region_id, objects) if objects else None
        centroid, low, high = region_geometry(objects)

        # `# edges` stays empty and the heading is `# room`: a live region has no ground-truth
        # connectivity and no room type. Both sections are still there, so one parser reads
        # every dataset's rooms.
        lines = ["# edges", "", "# room"]
        type_line = len(lines)
        if tree is not None:
            for text, node_id in world.render_room_body(tree, room_id):
                lines.append(text)
                if node_id is not None:
                    nodes[node_id] = {"room": room_id, "line": len(lines)}

        room_path = house_dir / f"{room_id}.md"
        room_path.write_text("\n".join(lines) + "\n")
        rooms[room_id] = {
            "region_id": region_id,
            "label": None,
            "file": room_path.name,
            "type_line": type_line,
            "tree": tree,
            "region_centroid": centroid,
            "region_aabb_min": low,
            "region_aabb_max": high,
            "floors": region_floors(objects, floor_ys),
        }

    index_path.write_text(json.dumps({
        "materialization_schema_version": MATERIALIZATION_SCHEMA_VERSION,
        "dataset": sim_package.DATASET,
        "house": scene_id,
        "live": True,
        "scene_id": scene_id,
        "entryway": None,
        "rooms": rooms,
        "edges": [],
        "nodes": nodes,
        "live_map_grids": grids,
    }, indent=2))
    world.house_index.cache_clear()
    world.live_map_grids.cache_clear()
    return index_path

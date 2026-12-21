"""Classify bbox containment: a vendored subset of VLA-3D's spatial-relationship computation.

Copied from https://github.com/HaochenZ11/VLA-3D (`scene_graph/generate_scene_info.py` +
`scene_graph/bbox_utils.py` + `scene_graph/special_relation_classes.py`, checked out at commit
a0c023c as of 2026-08-19). VLA-3D is the published algorithm IRef-VLA's own `relationships`
field was computed with, and is upstream of both IRef-VLA and the sibling `game` repo, which
each read a pre-existing `relationships` field. HM3D scenes carry no IRef-VLA annotations, so
its containment tree is computed here from habitat_sim's own semantic scene API.

The port covers `on`/`hanging_on` classification, which is what `object_tree.py`'s
containment tree reads, from boxes alone. VLA-3D's remaining relations -- above/below/near/between/closest/
farthest -- are left behind. Trimmed accordingly from the originals:

- ``bbox_utils.py``: `get_bbox_face_planes`, `is_inside_bbox`, `calculate_iom_poly`,
  `get_bbox_horiz_distance` -- copied near-verbatim. The numba-jitted vectorized IoM path,
  read only by `relate_between`, is dropped.
- ``special_relation_classes.py``: left behind. Its tables key VLA-3D's class terms on NYU
  class ids, which detected objects do not carry, so every test here reads boxes alone. That
  drops `relate_in` (it holds only for listed container classes) and the wall/floor/ceiling
  guards on `on` and `hanging_on`.
- ``generate_scene_info.py``: `relate_on`, `relate_hanging_on` -- each split into a per-pair
  test that evaluates its conjunction's height terms before any polygon, and their default threshold values from that file's own
  `argparse` defaults (`on_thres=0.01`, `under_thres=0.01`,
  `hanging_thres_h=0.01`, `hanging_thres_v=0.5`, `vertical_iom=0.5`) hoisted into named
  constants below, since this module has no argparse layer of its own.

Expected object dict shape uses Habitat's Y-up world coordinates:
``{"object_id": str, "bbox": [[x,y,z], ...8 corners...],
"center": [x,y,z], "size": [xlen, ylen, zlen]}``. Materialization builds it from `habitat_sim`'s
axis-aligned per-object AABB, where `heading=0` makes the 8 corners every combination of each
axis's min/max. The relation port changes VLA-3D's Z-up vertical checks and XY footprints to
Habitat's Y-up vertical checks and XZ footprints. Indices 0-3 trace the top face full loop and
4-7 the bottom face in the same XZ order. `object_aabb_corners` below builds them.

One further local deviation chooses among ``hanging_on`` anchors. VLA-3D's test accepts any
anchor whose footprint touches the target's, so a wall meeting a wall mirror's end at a corner
qualifies beside the wall behind it, and the first anchor listed wins. Support "from behind"
(Silberman et al., "Indoor Segmentation and Support Inference from RGBD Images", ECCV 2012)
is contact across a face: `compute_containment` keeps, for each hanging target, the anchor its
footprint shares the longest face with, `face_contact`.

The thresholds are VLA-3D's own, tuned across its whole
Matterport/HM3D/ScanNet/ARKitScenes/3RScan corpus, and are not re-validated against
HM3D's object layout. A materialized room's `.md` is where a spot-check reads.
"""

from __future__ import annotations

import functools

import numpy as np
from shapely.geometry import Polygon
from shapely import distance as _shapely_distance

# ── vendored default thresholds (generate_scene_info.py's own argparse defaults) ──

ON_THRES = 0.01
UNDER_THRES = 0.01
HANGING_THRES_H = 0.01
HANGING_THRES_V = 0.5
VERTICAL_IOM = 0.5

# ── vendored from bbox_utils.py ──

_BBOX_FACES = np.array([
    [0, 1, 2, 3],
    [4, 7, 6, 5],
    [1, 5, 6, 2],
    [0, 3, 7, 4],
    [0, 4, 5, 1],
    [2, 6, 7, 3],
])


def get_bbox_face_planes(bbox: np.ndarray):
    vec1 = bbox[_BBOX_FACES[:, 1]] - bbox[_BBOX_FACES[:, 0]]
    vec2 = bbox[_BBOX_FACES[:, 3]] - bbox[_BBOX_FACES[:, 0]]
    norm = np.cross(vec1, vec2)
    norm /= np.linalg.norm(norm, axis=-1, keepdims=True)
    bias = -np.sum(norm * bbox[_BBOX_FACES[:, 0]], axis=-1)
    return norm, bias


def is_inside_bbox(point: np.ndarray, bbox: np.ndarray) -> bool:
    norm, bias = get_bbox_face_planes(bbox)
    t = -np.sum(norm * point[None, :], axis=-1) - bias
    return bool((t > 0).all())


def calculate_iom_poly(obj1: dict, obj2: dict) -> float:
    """Intersection-over-minimum-area between two objects' XZ-plane footprints (their bbox's
    top-face polygon, traced in the corner order `object_aabb_corners` below produces)."""
    bbox1 = np.array(obj1["bbox"])[[0, 3, 2, 1, 0]][:, [0, 2]]
    bbox2 = np.array(obj2["bbox"])[[0, 3, 2, 1, 0]][:, [0, 2]]
    poly1, poly2 = Polygon(bbox1), Polygon(bbox2)
    if min(poly1.area, poly2.area) == 0.0:
        return 0.0
    return poly1.intersection(poly2).area / min(poly1.area, poly2.area)


def get_bbox_horiz_distance(obj1: dict, obj2: dict) -> float:
    bbox1 = np.array(obj1["bbox"])[[0, 3, 2, 1, 0]][:, [0, 2]]
    bbox2 = np.array(obj2["bbox"])[[0, 3, 2, 1, 0]][:, [0, 2]]
    return float(_shapely_distance(Polygon(bbox1), Polygon(bbox2)))


# ── vendored from generate_scene_info.py: `relate_on` and `relate_hanging_on`, split into
# per-pair tests with each conjunction's cheap terms first, class terms dropped ──

def _y_range(obj: dict) -> tuple[float, float]:
    heights = [pt[1] for pt in obj["bbox"]]
    return min(heights), max(heights)


def _rests_on(
    anchor_obj: dict, target: dict, vertical_iom: float, on_thres: float, under_thres: float,
) -> bool:
    min_y_tgt, _max_y_tgt = _y_range(target)
    min_y_anc, max_y_anc = _y_range(anchor_obj)
    return (min_y_tgt <= (max_y_anc + on_thres)
            and min_y_tgt >= (min_y_anc + under_thres)
            and anchor_obj["size"][0] * anchor_obj["size"][2]
            > target["size"][0] * target["size"][2]
            and calculate_iom_poly(target, anchor_obj) > vertical_iom)


def _hangs_by(
    anchor_obj: dict, target: dict, hanging_thres_h: float, hanging_thres_v: float,
) -> bool:
    """`relate_hanging_on`'s geometric test, without its check for an on relation."""
    min_y_tgt, max_y_tgt = _y_range(target)
    min_y_anc, max_y_anc = _y_range(anchor_obj)
    if not (min_y_tgt > (min_y_anc + hanging_thres_v) and max_y_tgt < max_y_anc):
        return False
    # The gap between the two footprints' XZ extents bounds their polygon distance from below.
    anchor_xz = np.array(anchor_obj["bbox"])[:4][:, [0, 2]]
    target_xz = np.array(target["bbox"])[:4][:, [0, 2]]
    gap = np.maximum(anchor_xz.min(0) - target_xz.max(0), target_xz.min(0) - anchor_xz.max(0))
    if gap.max() >= hanging_thres_h:
        return False
    return abs(get_bbox_horiz_distance(anchor_obj, target)) < hanging_thres_h


def face_contact(anchor_obj: dict, target: dict) -> float:
    """Metres two touching footprints share along one face: the longer of their overlaps along
    the two horizontal axes. Boxes meeting at a corner share almost none."""
    anchor_xz = np.array(anchor_obj["bbox"])[:4][:, [0, 2]]
    target_xz = np.array(target["bbox"])[:4][:, [0, 2]]
    overlap = (
        np.minimum(anchor_xz.max(0), target_xz.max(0))
        - np.maximum(anchor_xz.min(0), target_xz.min(0))
    )
    return float(max(0.0, overlap.max()))


def _key(obj: dict) -> tuple:
    return (
        tuple(obj["center"]), tuple(obj["size"]), tuple(tuple(pt) for pt in obj["bbox"]),
    )


@functools.lru_cache(maxsize=1 << 18)
def _pair(anchor_key: tuple, target_key: tuple) -> tuple[bool, bool]:
    """``on`` and geometric ``hanging_on`` for one ordered pair of object keys."""
    anchor_obj = dict(zip(("center", "size", "bbox"), anchor_key, strict=True))
    target = dict(zip(("center", "size", "bbox"), target_key, strict=True))
    return (
        _rests_on(anchor_obj, target, VERTICAL_IOM, ON_THRES, UNDER_THRES),
        _hangs_by(anchor_obj, target, HANGING_THRES_H, HANGING_THRES_V),
    )


def compute_containment(objects: list) -> dict:
    """The two containment relations over one region's object dicts.

    Takes objects in VLA-3D shape, as the module docstring gives it, and returns
    ``{"on": {anchor_id: [target_id, ...]}, "hanging_on": {...}}`` -- the relations
    `object_tree.py` in the sibling `game` repo builds a containment tree from,
    computed with VLA-3D's own default thresholds. Trimmed from
    `generate_scene_info.compute_spatial_relationships`, which also computes
    above/below/near/between/closest/farthest.

    Each ordered pair's result is cached by both objects' boxes, so a repeated call
    tests only the pairs a changed or new box takes part in. ``hanging_on`` excludes a target
    any anchor holds ``on``, and lists a target under the one anchor with the longest
    `face_contact`, the first listed on a tie.
    """
    keys = [_key(obj) for obj in objects]
    relationships = {"on": {}, "hanging_on": {}}
    hanging: dict[str, list[str]] = {}
    held: set[str] = set()
    for anchor_index, (anchor, anchor_key) in enumerate(zip(objects, keys, strict=True)):
        found = {"on": [], "hanging_on": []}
        for index, target in enumerate(objects):
            if index == anchor_index:
                continue
            rests_on, hangs = _pair(anchor_key, keys[index])
            for relation, holds in (("on", rests_on), ("hanging_on", hangs)):
                if holds:
                    found[relation].append(target["object_id"])
        oid = anchor["object_id"]
        relationships["on"][oid] = found["on"]
        hanging[oid] = found["hanging_on"]
        held.update(found["on"])
    by_id = {obj["object_id"]: obj for obj in objects}
    best: dict[str, tuple[float, str]] = {}
    for oid, targets in hanging.items():
        for target in targets:
            contact = face_contact(by_id[oid], by_id[target])
            if target not in best or contact > best[target][0]:
                best[target] = (contact, oid)
    for oid, targets in hanging.items():
        relationships["hanging_on"][oid] = [
            target for target in targets if target not in held and best[target][1] == oid
        ]
    return relationships


def object_aabb_corners(center, size) -> list:
    """8 corner points of an axis-aligned bbox, from a center and full extents.

    ``center`` is ``[x,y,z]`` and ``size`` is ``[xlen,ylen,zlen]``. The corner ordering is the
    one `bbox_utils.get_bbox_coords_heading` produces for `heading=0`, which every function
    above assumes.
    """
    cx, cy, cz = center
    half_x, half_y, half_z = (value / 2 for value in size)
    x_corners = [-half_x, half_x, half_x, -half_x, -half_x, half_x, half_x, -half_x]
    y_corners = [half_y, half_y, half_y, half_y, -half_y, -half_y, -half_y, -half_y]
    z_corners = [half_z, half_z, -half_z, -half_z, half_z, half_z, -half_z, -half_z]
    return [[cx + x, cy + y, cz + z] for x, y, z in zip(x_corners, y_corners, z_corners)]

"""Give an HM3D stage mesh solid back faces, so a hole in the scan renders as a surface.

Habitat culls back faces, so a camera looking through a hole in an HM3D scan, or out through a
window the scan never closed, sees past the house while the navmesh treats the gap as solid.
`patched_paths` writes a copy of the scene's ``basis.glb`` in which every triangle primitive
gains a reversed twin carrying one white unlit material, and returns the paths habitat-sim
opens instead of the raw ones. Front faces keep their own textures.

The GLB rewrite is the ``force_white`` mode of ``modules/eval/backface_mesh_fix.py`` in
recuriosity (https://github.com/recuriosity/recuriosity, Apache-2.0).

The copy lives in a mirror of the asset tree under ``$PACEDNAV_DATA_ROOT/hm3d_backface``:
``<split>/<scene id>/`` holds the patched stage beside links to the shipped navmesh, the
semantic mesh and the descriptor, and ``<split>/`` holds a copy of the scene-dataset config, whose stage paths are
relative to its own directory. A patched stage is written once per scene, under a file lock.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path
from typing import Any

import numpy as np
from filelock import FileLock

from agent import state
from agent.sim import assets

#: The mirror of the HM3D asset tree holding patched stages.
ROOT = state.DATA_ROOT / "hm3d_backface"

#: The `assets.scene_paths` files the mirror links to unchanged.
LINKED = ("navmesh", "semantic_glb", "semantic_txt")

_MAGIC = b"glTF"
_JSON_CHUNK = 0x4E4F534A
_BIN_CHUNK = 0x004E4942
_TRIANGLES = 4
_INDEX_DTYPES = {5121: "<u1", 5123: "<u2", 5125: "<u4"}
_MATERIAL = {
    "name": "backface_white",
    "doubleSided": False,
    "pbrMetallicRoughness": {
        "baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 1.0,
    },
}


def patched_paths(scene_id: str) -> dict[str, str]:
    """`assets.scene_paths` for ``scene_id``, its stage and dataset config in the mirror."""
    raw = assets.scene_paths(scene_id)
    source = Path(raw["glb"])
    config = Path(raw["scene_dataset_config"])
    split = ROOT / config.parent.name
    here = split / source.parent.name
    stage = here / source.name
    mirrored_config = split / config.name
    linked = {key: here / Path(raw[key]).name for key in LINKED}
    if not stage.exists() or not mirrored_config.exists() or not all(
        link.exists() for link in linked.values()
    ):
        here.mkdir(parents=True, exist_ok=True)
        with FileLock(str(here / ".lock")):
            for key, link in linked.items():
                if not link.exists():
                    link.symlink_to(raw[key])
            if not mirrored_config.exists():
                shutil.copyfile(config, f"{mirrored_config}.tmp")
                os.replace(f"{mirrored_config}.tmp", mirrored_config)
            if not stage.exists():
                temporary = stage.with_name(f"{stage.name}.{os.getpid()}.tmp")
                temporary.write_bytes(with_backfaces(source.read_bytes()))
                os.replace(temporary, stage)
    return {
        **{key: str(link) for key, link in linked.items()},
        "glb": str(stage),
        "scene_dataset_config": str(mirrored_config),
    }


def with_backfaces(glb: bytes) -> bytes:
    """``glb`` with a reversed, white twin beside every indexed or plain triangle primitive."""
    version, chunks = _chunks(glb)
    kinds = [kind for kind, _data in chunks]
    payload = json.loads(chunks[kinds.index(_JSON_CHUNK)][1].rstrip(b" \x00").decode("utf-8"))
    if _BIN_CHUNK not in kinds:
        chunks.append((_BIN_CHUNK, b""))
        kinds.append(_BIN_CHUNK)
    blob = bytearray(chunks[kinds.index(_BIN_CHUNK)][1])
    materials = payload.setdefault("materials", [])
    material = len(materials)
    materials.append(_MATERIAL)
    for mesh in payload.get("meshes", []):
        twins = []
        for primitive in mesh.get("primitives", []):
            if primitive.get("mode", _TRIANGLES) != _TRIANGLES:
                continue
            indices = _indices(payload, primitive, blob, np)
            if indices is None:
                continue
            twins.append({
                **primitive,
                "indices": _append_indices(payload, blob, indices.reshape(-1, 3)[:, [0, 2, 1]]),
                "material": material,
            })
        mesh.get("primitives", []).extend(twins)
    blob.extend(b"\x00" * (-len(blob) % 4))
    payload.setdefault("buffers", [{}])[0]["byteLength"] = len(blob)
    text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    chunks[kinds.index(_JSON_CHUNK)] = (_JSON_CHUNK, text + b" " * (-len(text) % 4))
    chunks[kinds.index(_BIN_CHUNK)] = (_BIN_CHUNK, bytes(blob))
    body = b"".join(struct.pack("<II", len(data), kind) + data for kind, data in chunks)
    return struct.pack("<4sII", _MAGIC, version, 12 + len(body)) + body


def _chunks(glb: bytes) -> tuple[int, list[tuple[int, bytes]]]:
    magic, version, length = struct.unpack_from("<4sII", glb, 0)
    if magic != _MAGIC or length != len(glb):
        raise ValueError("not a well-formed GLB")
    chunks, offset = [], 12
    while offset < len(glb):
        size, kind = struct.unpack_from("<II", glb, offset)
        chunks.append((kind, glb[offset + 8:offset + 8 + size]))
        offset += 8 + size
    return version, chunks


def _indices(payload: dict[str, Any], primitive: dict[str, Any], blob: bytearray, np: Any) -> Any:
    """A primitive's triangle indices, or None where they sit outside the GLB's own buffer."""
    accessors = payload.get("accessors", [])
    if "indices" not in primitive:
        count = accessors[primitive["attributes"]["POSITION"]]["count"]
        return np.arange(count, dtype=np.uint32) if count and count % 3 == 0 else None
    accessor = accessors[primitive["indices"]]
    view = payload["bufferViews"][accessor["bufferView"]]
    dtype = np.dtype(_INDEX_DTYPES[accessor["componentType"]])
    if view.get("buffer", 0) != 0 or view.get("byteStride", dtype.itemsize) != dtype.itemsize:
        return None
    count = accessor["count"]
    offset = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
    if not count or count % 3 or offset + count * dtype.itemsize > len(blob):
        return None
    return np.frombuffer(bytes(blob), dtype=dtype, count=count, offset=offset).astype(np.uint32)


def _append_indices(payload: dict[str, Any], blob: bytearray, indices: Any) -> int:
    """Append ``indices`` to the binary chunk as a new accessor; return its index."""
    flat = indices.reshape(-1)
    top = int(flat.max(initial=0))
    component = next(kind for kind, limit in ((5121, 0xFF), (5123, 0xFFFF), (5125, 2**32 - 1))
                     if top <= limit)
    raw = flat.astype(_INDEX_DTYPES[component]).tobytes()
    blob.extend(b"\x00" * (-len(blob) % 4))
    views = payload.setdefault("bufferViews", [])
    views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(raw), "target": 34963})
    blob.extend(raw)
    accessors = payload.setdefault("accessors", [])
    accessors.append({
        "bufferView": len(views) - 1, "componentType": component, "count": int(flat.size),
        "type": "SCALAR", "min": [int(flat.min(initial=0))], "max": [top],
    })
    return len(accessors) - 1

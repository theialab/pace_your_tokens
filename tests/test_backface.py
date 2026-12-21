"""The stage back-face patch: one reversed, white twin per triangle primitive."""

from __future__ import annotations

import json
import struct

import pytest

from agent.sim import backface

np = pytest.importorskip("numpy")


def _glb(payload: dict, blob: bytes) -> bytes:
    text = json.dumps(payload).encode()
    text += b" " * (-len(text) % 4)
    blob += b"\x00" * (-len(blob) % 4)
    body = (
        struct.pack("<II", len(text), backface._JSON_CHUNK) + text
        + struct.pack("<II", len(blob), backface._BIN_CHUNK) + blob
    )
    return struct.pack("<4sII", b"glTF", 2, 12 + len(body)) + body


def _read(glb: bytes) -> tuple[dict, bytearray]:
    _version, chunks = backface._chunks(glb)
    payload = json.loads(chunks[0][1].rstrip(b" "))
    return payload, bytearray(chunks[1][1])


def test_every_triangle_primitive_gains_a_reversed_white_twin() -> None:
    positions = np.zeros((4, 3), dtype="<f4").tobytes()
    indices = np.array([0, 1, 2, 0, 2, 3], dtype="<u2").tobytes()
    payload = {
        "buffers": [{"byteLength": len(positions) + len(indices)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(positions)},
            {"buffer": 0, "byteOffset": len(positions), "byteLength": len(indices)},
        ],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": 4, "type": "VEC3"},
            {"bufferView": 1, "componentType": 5123, "count": 6, "type": "SCALAR"},
        ],
        "materials": [{"name": "scan"}],
        "meshes": [{"primitives": [
            {"attributes": {"POSITION": 0}, "indices": 1, "material": 0},
            {"attributes": {"POSITION": 0}, "mode": 1},
        ]}],
    }

    patched, blob = _read(backface.with_backfaces(_glb(payload, positions + indices)))
    primitives = patched["meshes"][0]["primitives"]

    assert len(primitives) == 3
    twin = primitives[2]
    assert twin["material"] == 1
    assert patched["materials"][1]["pbrMetallicRoughness"]["baseColorFactor"] == [1, 1, 1, 1]
    assert twin["attributes"] == {"POSITION": 0}
    assert backface._indices(patched, twin, blob, np).tolist() == [0, 2, 1, 0, 3, 2]
    assert backface._indices(patched, primitives[0], blob, np).tolist() == [0, 1, 2, 0, 2, 3]
    assert patched["buffers"][0]["byteLength"] == len(blob)

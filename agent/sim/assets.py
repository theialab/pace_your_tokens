"""Name the raw HM3D scene files.

``$HM3D_ASSET_ROOT`` names the tree, and the default is home-relative.

Raw data stays outside the repository, separate from ``$PACEDNAV_DATA_ROOT``.
The root holds scene directories directly or split directories named ``train``, ``val`` and
``test``. Each split holds its annotated scene-dataset config beside its scenes.

``python scripts/datasets/hm3d.py assemble`` builds that tree as symlinks into the extracted
release tars, which ship the habitat assets, the semantic annotations and the config
separately.

A materialized house records its scene id, not these paths, so one variable moves the assets
without rewriting ``index.json``.
"""

from __future__ import annotations

import os
from pathlib import Path

import a11

#: Where the raw HM3D scenes sit.
ASSET_ROOT = Path(os.environ.get("HM3D_ASSET_ROOT") or "~/data/HM3D").expanduser()

#: The configuration filename the assembly command links.
SCENE_DATASET_CONFIG = "hm3d_annotated_basis.scene_dataset_config.json"

def _scene_roots() -> list[Path]:
    return [ASSET_ROOT, *(ASSET_ROOT / split for split in ("train", "val", "test"))]


def scene_dir(scene_id: str) -> Path:
    """Resolve a scene directly under the root or within one of its splits."""
    return next(
        (root / scene_id for root in _scene_roots() if (root / scene_id).is_dir()),
        ASSET_ROOT / scene_id,
    )


def scene_paths(scene_id: str, check: bool = True) -> dict[str, str]:
    """The five absolute paths habitat-sim needs to open ``scene_id``.

    A scene id is ``<index>-<hash>``; the files inside are named by the hash alone.

    Args:
        scene_id: The scene directory name.
        check: Whether to require every path to exist.

    Raises:
        StatusException: ``INVALID_ARGUMENT`` for an id carrying no ``-``, or ``NOT_FOUND``
            naming the first missing file and the command that builds the tree.
    """
    if "-" not in scene_id:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=f"not an HM3D scene id: {scene_id!r} (expected <index>-<hash>)",
        ).to_exception()
    name = scene_id.split("-", 1)[1]
    here = scene_dir(scene_id)
    root = here.parent
    configs = [
        root / f"hm3d_annotated_{root.name}_basis.scene_dataset_config.json",
        *sorted(root.glob("hm3d_annotated_*_basis.scene_dataset_config.json")),
        root / "hm3d_annotated_basis.scene_dataset_config.json",
    ]
    config = next((path for path in configs if path.is_file()), root / SCENE_DATASET_CONFIG)
    paths = {
        "glb": here / f"{name}.basis.glb",
        "navmesh": here / f"{name}.basis.navmesh",
        "semantic_glb": here / f"{name}.semantic.glb",
        "semantic_txt": here / f"{name}.semantic.txt",
        "scene_dataset_config": config,
    }
    if check:
        for key, path in paths.items():
            if not path.exists():
                raise a11.Status(
                    code=a11.StatusCode.NOT_FOUND,
                    message=(
                        f"{scene_id}'s {key} is not at {path}. Point $HM3D_ASSET_ROOT at the"
                        " scene tree, or build one with `python scripts/datasets/hm3d.py"
                        " assemble --from <extracted-tar-dir>`."
                    ),
                ).to_exception()
    return {key: str(path) for key, path in paths.items()}


def available_scenes() -> list[str]:
    """Every scene id under the asset root whose four files are all present."""
    if not ASSET_ROOT.is_dir():
        return []
    found = []
    children = {
        child
        for root in _scene_roots() if root.is_dir()
        for child in root.iterdir()
    }
    for child in sorted(children):
        if not child.is_dir() or "-" not in child.name:
            continue
        try:
            scene_paths(child.name)
        except Exception:  # noqa: BLE001 -- an incomplete scene directory is not an error here
            continue
        found.append(child.name)
    return sorted(set(found))

"""Offline batch script over the raw HM3D scenes. Two subcommands, run from the repo root:

    python scripts/datasets/hm3d.py assemble --scenes <scene_id> ... \
        --from <extracted-habitat-dir> --from <extracted-semantic-annots-dir> \
        --from <extracted-semantic-configs-dir>
    python scripts/datasets/hm3d.py materialize --scene <scene_id>

## assemble

HM3D ships one release tar per asset kind -- habitat stages and navmeshes in one, semantic
annotations in another, the scene-dataset configs in a third -- while habitat-sim opens a scene
through a config that globs its scenes as siblings of itself. `assemble` builds that single tree
under `agent.sim.assets.ASSET_ROOT` as symlinks into the extracted tars, so the
several hundred megabytes stay where they were unpacked.

``--copy`` writes the files themselves instead, and converts a tree already assembled as
links, so the tree resolves once the extracted tars are deleted.

Reads only from the directories named by ``--from``, so nothing here holds a machine's own
paths. ``$HM3D_DOWNLOAD_DIR`` supplies a default for all three.

## materialize

Renders one live scene to the ground-truth documents `agent.sim.world` reads. Needs
habitat-sim.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import a11  # noqa: E402

from agent.sim import assets, materialize as live_materialize  # noqa: E402


# ── assemble ────────────────────────────────────────────────────────────────


def _source_dirs(given: list[str]) -> list[Path]:
    """The directories to scan, from ``--from`` or ``$HM3D_DOWNLOAD_DIR``."""
    if given:
        return [Path(one).expanduser().resolve() for one in given]
    fallback = os.environ.get("HM3D_DOWNLOAD_DIR", "").strip()
    if not fallback:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message=(
                "name at least one extracted release directory with --from, or set"
                " $HM3D_DOWNLOAD_DIR to the directory holding them."
            ),
        ).to_exception()
    root = Path(fallback).expanduser().resolve()
    return [root, *(child for child in sorted(root.iterdir()) if child.is_dir())]


def _find(sources: list[Path], relative: str) -> Path | None:
    """The first source directory holding ``relative``, searched one level of nesting deep.

    A release tar unpacks either as the files themselves or as one directory holding them,
    depending on how it was extracted, so both shapes resolve here.
    """
    for source in sources:
        direct = source / relative
        if direct.exists():
            return direct
        if not source.is_dir():
            continue
        for child in sorted(source.iterdir()):
            nested = child / relative
            if child.is_dir() and nested.exists():
                return nested
    return None


def _place(target: Path, at: Path, force: bool, copy: bool) -> str:
    """Put ``target`` at ``at``, as a copy or a symlink, reporting what happened.

    An entry already holding what was asked for is left alone, so a re-run over an assembled
    tree reports no change. Under ``--copy`` a symlink is a link and is replaced; a real file of
    the same size is taken as the same file, since these releases are immutable.
    """
    at.parent.mkdir(parents=True, exist_ok=True)
    if at.is_symlink() or at.exists():
        if copy and not at.is_symlink() and at.stat().st_size == target.stat().st_size:
            return "kept"
        if not copy and at.is_symlink() and at.resolve() == target.resolve():
            return "kept"
        if not force and not (copy and at.is_symlink()):
            return "exists"
        at.unlink()
    if copy:
        shutil.copyfile(target, at)
        return "copied"
    at.symlink_to(target)
    return "linked"


def assemble(
    sources: list[Path], scenes: list[str], force: bool, copy: bool = False
) -> tuple[int, list[str]]:
    """Build the asset tree out of ``sources``, as symlinks or as copies.

    Returns:
        How many entries were written, and one line per scene or file that could not be
        resolved.
    """
    made = 0
    missing: list[str] = []
    done = ("copied", "linked")
    config = _find(sources, assets.SCENE_DATASET_CONFIG)
    if config is None:
        missing.append(
            f"{assets.SCENE_DATASET_CONFIG} (in the semantic-configs release)"
        )
    else:
        at = assets.ASSET_ROOT / assets.SCENE_DATASET_CONFIG
        made += _place(config, at, force, copy) in done

    for scene_id in scenes:
        name = scene_id.split("-", 1)[1]
        for filename in (
            f"{name}.basis.glb",
            f"{name}.basis.navmesh",
            f"{name}.semantic.glb",
            f"{name}.semantic.txt",
        ):
            found = _find(sources, f"{scene_id}/{filename}")
            if found is None:
                missing.append(f"{scene_id}/{filename}")
                continue
            at = assets.scene_dir(scene_id) / filename
            made += _place(found, at, force, copy) in done
    return made, missing


def _cmd_assemble(args: argparse.Namespace) -> None:
    sources = _source_dirs(args.source)
    print(f"asset root: {assets.ASSET_ROOT}")
    for source in sources:
        print(f"  reading {source}")
    made, missing = assemble(
        sources, args.scenes, args.force, args.copy
    )
    print(f"{made} {'file(s) copied' if args.copy else 'link(s) made'}")
    for line in missing:
        print(f"  missing: {line}")
    ready = assets.available_scenes()
    print(f"scenes ready: {', '.join(ready) if ready else 'none'}")
    if missing and not ready:
        raise SystemExit(1)


# ── materialize ─────────────────────────────────────────────────────────────


def _cmd_materialize(args: argparse.Namespace) -> None:
    index_path = live_materialize.materialize_scene(args.scene, force=args.force)
    print(f"{args.scene}: {index_path}")


# ── CLI ─────────────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_assemble = sub.add_parser("assemble", help="build the asset tree from extracted release tars")
    p_assemble.add_argument(
        "--from", dest="source", action="append", default=[],
        help="an extracted release directory to link from; repeatable",
    )
    p_assemble.add_argument(
        "--scenes", nargs="+", required=True, help="scene ids to link"
    )
    p_assemble.add_argument("--force", action="store_true", help="replace an entry pointing elsewhere")
    p_assemble.add_argument(
        "--copy",
        action="store_true",
        help="write the files themselves rather than symlinks, so the tree outlives the tars",
    )
    p_assemble.set_defaults(func=_cmd_assemble)

    p_materialize = sub.add_parser("materialize", help="render a live scene to ground-truth documents")
    p_materialize.add_argument("--scene", required=True, help="the scene id to render")
    p_materialize.add_argument("--force", action="store_true", help="re-render an already-materialized scene")
    p_materialize.set_defaults(func=_cmd_materialize)

    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

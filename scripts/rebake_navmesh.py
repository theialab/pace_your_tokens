"""Bake every materialized HM3D-Live house's navmesh for each body and rewrite its grids' rasters.

Each house's navmesh is baked once per `agent.sim.BODIES` entry,
`agent.sim.sim.bake_navmesh`, and every grid in its ``index.json`` takes each
body's raster from that body's navmesh at the grid's own cell centres (`Navmesh.walkable_on`):
the ``habitat`` body's as ``blocked``, every other one's under ``blocked_by_body``. Origin, size
and floor heights stay, so cell ids stored in episode records keep their meaning. ``--backup
DIR`` copies each index before it is rewritten.

    python scripts/rebake_navmesh.py --backup /tmp/index-backup [--house <scene_id>]

Restart the serving process afterwards: it caches house indexes and holds a scene loaded
with the navmesh it opened on.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import sim as sim_package, state
from agent.sim import world  # noqa: E402
from agent.sim import sim  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--backup", type=Path, required=True, help="Directory for index copies.")
    parser.add_argument("--house", action="append", default=[], help="Limit to these houses.")
    args = parser.parse_args()
    houses = [
        (dataset, house) for dataset, house in world.materialized_houses()
        if not args.house or house in args.house
    ]
    for count, (dataset, house) in enumerate(houses, start=1):
        index_path = world.GT_DIR / dataset / house / "index.json"
        target = args.backup / dataset / house / "index.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(index_path, target)
        index = json.loads(index_path.read_text())
        changed = {}
        for body in sim_package.BODIES:
            navmesh = sim.Navmesh(dataset, house, body=body)
            changed[body] = 0
            for grid in index.get("live_map_grids", []):
                blocked = [[not cell for cell in row] for row in navmesh.walkable_on(grid)]
                held = (grid["blocked"] if body == sim_package.DEFAULT_BODY
                        else grid.get("blocked_by_body", {}).get(body))
                changed[body] += sum(
                    old != new for old_row, new_row in zip(held or [], blocked)
                    for old, new in zip(old_row, new_row)
                ) if held else sum(map(len, blocked))
                if body == sim_package.DEFAULT_BODY:
                    grid["blocked"] = blocked
                else:
                    grid.setdefault("blocked_by_body", {})[body] = blocked
        state.write_atomic(index_path, json.dumps(index, indent=2))
        print(f"{count}/{len(houses)} {house}: cells changed {changed}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

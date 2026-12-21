"""Render every GOAT-Bench image goal of a split once, as GOAT-Bench defines it.

Each image task names a goal instance and one of its ``image_goals``; this renders that
camera's picture, `agent.sim.sim.goal_pictures`, into `agent.benchmarks.chains.goal_picture_path`,
where `agent.episode.steps` reads it as the task opens. A picture already on disk is kept.

```sh
python scripts/render_goat_goals.py                      # every val_unseen house
python scripts/render_goat_goals.py --house <scene_id>
```
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.sim import world  # noqa: E402
from agent.benchmarks import chains, goat  # noqa: E402
from agent.sim import sim  # noqa: E402
from agent.state import BenchmarkEpisode  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="val_unseen", help="The GOAT-Bench split.")
    parser.add_argument("--house", action="append", default=[], help="Limit to these houses.")
    parser.add_argument("--force", action="store_true", help="Render pictures already on disk.")
    args = parser.parse_args()
    houses = {
        house.split("-", 1)[-1]: (dataset, house)
        for dataset, house in world.materialized_houses()
        if not args.house or house in args.house
    }
    total = 0
    for scene in sorted(goat.scene_hashes(args.split) & houses.keys()):
        dataset, house = houses[scene]
        wanted: dict[tuple[str, int], dict] = {}
        for index, episode in enumerate(goat.scene_file(args.split, house)["episodes"]):
            ref = BenchmarkEpisode(benchmark="goat", split=args.split, index=index)
            for position in range(len(episode["tasks"])):
                found = chains.goal_camera(ref, house, position)
                if found is not None:
                    wanted[found[0], found[1]] = found[2]
        todo = [
            (key, camera) for key, camera in sorted(wanted.items())
            if args.force or not chains.goal_picture_path(args.split, house, *key).exists()
        ]
        if todo:
            pictures = sim.goal_pictures(dataset, house, [camera for _key, camera in todo])
            for (instance, image), picture in zip((key for key, _ in todo), pictures):
                path = chains.goal_picture_path(args.split, house, instance, image)
                path.parent.mkdir(parents=True, exist_ok=True)
                partial = path.with_suffix(".jpg.part")
                partial.write_bytes(picture)
                partial.replace(path)
        total += len(todo)
        print(f"{house}: {len(todo)} rendered, {len(wanted) - len(todo)} kept", flush=True)
    print(f"{total} pictures rendered")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

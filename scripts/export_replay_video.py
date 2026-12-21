"""Export a live episode's replay as an MP4 video: the 2D map beside two cameras.

`agent.mapping.replay_video` draws the frames; the replay bar's video button reads the
same render through `get_replay_video`.

    python scripts/export_replay_video.py <episode_id>
    python scripts/export_replay_video.py <episode> --steps-only --frame-ms 400 --out steps.mp4

Written to ``<episode>/<instruction>_<method>_<model>_<episode>.mp4`` unless ``--out`` names
another path.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent.records import replay
from agent.records import store  # noqa: E402
from agent import state as episode_state  # noqa: E402
from agent.mapping import replay_video  # noqa: E402
from agent.sim import sim  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    """Write the video and print where it went."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("episode", help="Episode id under the data root's episodes.")
    parser.add_argument("--out", type=Path,
                        help="MP4 path. Default: <episode>/<instruction>_<method>_<model>_<episode>.mp4.")
    parser.add_argument("--steps-only", action="store_true",
                        help="One frame per step from archived looks, with no simulator.")
    parser.add_argument("--frame-ms", type=int,
                        help="Milliseconds per frame. Default: 100 in real time, 600 per step.")
    parser.add_argument("--row-px", type=int, default=replay_video.DEFAULT_ROW_PX,
                        help="Height of the map and camera row in pixels.")
    args = parser.parse_args(argv)
    episode = episode_state.load_episode(args.episode)
    tape = replay.build(
        args.episode,
        episode.state,
        calls=asyncio.run(store.EpisodeStore().tool_calls(args.episode)),
    )
    scene = None if args.steps_only else sim.open_scene(
        episode.state.dataset, episode.state.house,
        rig_name=episode.state.live.camera_rig, body_name=episode.state.body,
    )
    try:
        video = replay_video.encode(
            episode.state, tape, scene=scene, frame_ms=args.frame_ms, row_px=args.row_px,
        )
    finally:
        if scene is not None:
            scene.close()
    if not video:
        raise SystemExit(f"{args.episode} has no posed step to draw.")
    model = store.model_of(asyncio.run(store.EpisodeStore().conversation(args.episode)))
    target = args.out or episode_state.episode_dir(args.episode) / replay_video.file_name(
        episode.state, store.episode_type(episode.state), model, args.episode
    )
    target.write_bytes(video)
    print(f"{target}: {len(video)} bytes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""One MP4 per agent of a scene for the supplementary page's Compare section: only that agent's
camera and its map side by side, on the scene's shared 32x clock (each clip holds its last frame
until the scene's last agent is done). Every clip is drawn as one 1610x640 frame (scaled to --width, 1400 px, when encoded): the camera, 640 px square,
with a non-square rig fitted inside it undistorted on white, and the map fitted in a 960 px canvas
with a margin of one star, so a goal at the floor's edge is whole.

Run from the repository root, with the HM3D scenes and the data root (episode records, the episode
table ``episode_rows.json`` and the baked navmeshes):

    export HM3D_ASSET_ROOT=/path/to/HM3D/val
    export PACEDNAV_DATA_ROOT=$PWD/data
    export HM3D_EPISODES_ROOT=/path/to/ovon/hm3d     # HM3D-OVON episode files, for OVON records
    .venv/bin/python scripts/page_clips/render_agents.py OUTDIR --house <scene> \\
        --tasks 5 --episodes episodes.json [--still REAL_S] [--rotate] [--crf 32]

``--episodes`` is a JSON object from each card's name to its episode id, ``null`` for a card with
no run (it is skipped); cards are MSGNav, 3D-Mem, unpaced, map-only (Geometric) and PacedNav:

    {"MSGNav": "<episode id>", "3D-Mem": "<id>", "unpaced": null, "map-only": "<id>", "PacedNav": "<id>"}

``--tasks`` is how many subtasks of each run are drawn (1 for a HM3D-OVON episode). Writes
OUTDIR/agent<K>.mp4 (K: 1 MSGNav, 2 3D-Mem, 3 unpaced, 4 map-only, 5 PacedNav) or, with ``--still
REAL_S``, OUTDIR/agent<K>.png of the frame REAL_S real seconds into the run. Real seconds are the
recorded run's; a clip plays them at ``--speed`` (32) times, so a clip of S seconds shows
(S - 2) * 32 real seconds plus a 2 s hold; the first line printed gives the scene's end.
"""

import argparse
import io
import json
import sys
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(Path(__file__).resolve().parent), str(ROOT)]
import layers as tm
import panel as common
from agent import sim as sim_package
from agent.sim import sim

CAM_PX, GAP_PX = 640, 10
# The camera is drawn at this share of CAM_PX and scaled back up: a softer view keeps each clip about as small as the
# page's earlier clips, while the map stays sharp.
CAM_DETAIL = .5
# Stars, start ring and path widths at one scale in every clip, whatever its map's width: the first
# scene's (00873, a 956 px wide map), so maps of any shape share the same marks relative to the 640 px height.
LOOK_PX = 956
# Every clip's map sits in one canvas this wide (CAM_PX tall), fitted and centred on white, so the
# camera and the map keep the same size from scene to scene.
MAP_W = 960
# The map's body arrow and trail scale, the hold on the last frame in seconds, the frame rate and
# the encoder's preset.
ARROW_SCALE, LINE_SCALE = 1.0, 1.0
HOLD_S = 2.0
VIDEO_FPS, VIDEO_PRESET = 24, "slow"

# The cards left to right, as the paper's figure sets them: prior works first, ours last. Each
# card's short name, and the methods whose views turn at one steady rate (MSGNav).
ORDER = ("MSGNav", "3D-Mem", "unpaced", "map-only", "PacedNav")
POOLED = ("MSGNav",)


def cards(episodes: dict) -> list[tuple[int, str, str, bool] | None]:
    """The card slots in `ORDER`: ``(slot, name, episode id, pooled)``, None for a card with no run."""
    return [(i + 1, label, episodes[label], label in POOLED) if episodes.get(label) else None
            for i, label in enumerate(ORDER)]


def camera_view(scene, eye_y: float, x: float, z: float, heading: float) -> Image.Image:
    """The rig's frame at a body pose, fitted inside CAM_PX square undistorted on white."""
    frames = scene.sensor_frames([x, eye_y, z], sim_package.coeffs_of(heading))
    raw = Image.open(io.BytesIO(frames["colour"])).convert("RGB")
    k = CAM_PX * CAM_DETAIL / max(raw.size)
    if k < 1:   # softened: CAM_DETAIL of the camera's width, then scaled up below
        raw = raw.resize((round(raw.width * k), round(raw.height * k)), Image.BILINEAR)
    if raw.width == raw.height:
        return raw.resize((CAM_PX, CAM_PX), Image.LANCZOS)
    # a non-square rig (Stretch, portrait): fitted inside the square, centred on white
    k = CAM_PX / max(raw.size)
    fit = raw.resize((round(raw.width * k), round(raw.height * k)), Image.LANCZOS)
    camera = Image.new("RGB", (CAM_PX, CAM_PX), "white")
    camera.paste(fit, ((CAM_PX - fit.width) // 2, (CAM_PX - fit.height) // 2))
    return camera


def draw_agent(panel, scene, eye_y, real, rotate=False):
    pixels = panel.draw(real)
    if rotate:   # a tall house turned a quarter, so it fills the canvas better
        pixels = np.ascontiguousarray(np.rot90(pixels, k=1))
    x, z, heading, _, _, _ = panel.timeline.at(real)
    camera = camera_view(scene, eye_y, x, z, heading)
    out = Image.new("RGB", (CAM_PX + GAP_PX + MAP_W, CAM_PX), "white")
    out.paste(camera, (0, 0))
    h, w = pixels.shape[:2]   # the map centred in its canvas
    out.paste(Image.fromarray(pixels), (CAM_PX + GAP_PX + (MAP_W - w) // 2, (CAM_PX - h) // 2))
    return np.asarray(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--house", required=True)
    ap.add_argument("--tasks", type=int, required=True)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--speed", type=float, default=32.0)
    ap.add_argument("--fps", type=int, default=VIDEO_FPS)
    ap.add_argument("--crf", type=int, default=32)
    ap.add_argument("--width", type=int, default=1400, help="Width the encoder scales each clip to (the page's 1400x556).")
    ap.add_argument("--still", type=float)
    ap.add_argument("--rotate", action="store_true", help="Turn the map a quarter, for a tall house.")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    slots = [c for c in cards(json.loads(a.episodes.read_text())) if c]
    shared = common.build_shared(a.house, [eid for _, _, eid, _ in slots], a.tasks, a.speed, 640)
    w0, w1, h0, h1 = shared["window"]
    # A star at the window's edge (the goal at the floor's edge) sits clamped inside the map image, its
    # points touching the canvas edge: keep a margin of one star's size on every side of the map.
    look = 1.45 * LOOK_PX / 100 / 2.2
    margin = tm.MARKER_PT[1] * tm.STAR_SCALE * look * .8 * 100 / 72
    # the map as large as fits the canvas less the margin; a turned map is drawn with its sides swapped
    wide, tall = (h1 - h0, w1 - w0) if a.rotate else (w1 - w0, h1 - h0)
    scale = min((MAP_W - 2 * margin) / wide, (CAM_PX - 2 * margin) / tall)
    shown_w, shown_h = round(wide * scale), round(tall * scale)
    shared["px"], shared["map_px"] = (shown_h, shown_w) if a.rotate else (shown_w, shown_h)
    panels = [common.Panel(name, eid, shared, pooled=pooled, arrow_scale=ARROW_SCALE,
                           line_scale=LINE_SCALE, look_px=LOOK_PX) for _, name, eid, pooled in slots]
    first = panels[0].played
    scene = sim.open_scene(first.dataset, first.house, rig_name=first.live_camera_rig, body_name=first.body)
    eye = [p.played.live_pose_history[0][1] for p in panels]
    last = max(p.timeline.end for p in panels)
    print(f"map {shown_w}x{shown_h} in {MAP_W}x{CAM_PX}; scene end {last / a.speed + HOLD_S:.1f} s", flush=True)
    try:
        if a.still is not None:
            for (k, *_), p, e in zip(slots, panels, eye):
                Image.fromarray(draw_agent(p, scene, e, a.still, a.rotate)).save(a.out / f"agent{k}.png")
            return
        frames = int((last / a.speed + HOLD_S) * a.fps)
        writers = [None] * len(slots); held = [None] * len(slots); keys = [None] * len(slots)
        for n in range(frames):
            real = n / a.fps * a.speed
            for i, ((k, *_), p, e) in enumerate(zip(slots, panels, eye)):
                p.draw(real)
                if p.key != keys[i]:
                    keys[i] = p.key
                    held[i] = np.ascontiguousarray(draw_agent(p, scene, e, real, a.rotate))
                if writers[i] is None:
                    writers[i] = imageio_ffmpeg.write_frames(
                        str(a.out / f"agent{k}.mp4"), (held[i].shape[1], held[i].shape[0]), fps=a.fps,
                        quality=None, macro_block_size=1,
                        output_params=["-vf", f"scale={a.width}:-2:flags=lanczos",
                                       "-crf", str(a.crf), "-preset", VIDEO_PRESET, "-movflags", "+faststart",
                                       *common.COLOUR_TAGS])
                    writers[i].send(None)
                writers[i].send(held[i].tobytes())
            if n % 500 == 0:
                print(f"{n}/{frames}", flush=True)
        for w in writers:
            w.close()
    finally:
        scene.close()


if __name__ == "__main__":
    main()

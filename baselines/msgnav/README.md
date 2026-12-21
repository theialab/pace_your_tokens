# Run the MSGNav baseline

`MSGNav/` is a submodule of the authors' repository
[ylwhxht/MSGNav](https://github.com/ylwhxht/MSGNav), pinned to commit `03681a1`. The changes
this repository needs ship as `msgnav.patch`, applied over that commit. MSGNav is MIT-licensed
(`MSGNav/LICENSE`). `runner.play` runs it on an opened HM3D or GOAT-Bench episode (see
[Run the baselines](../../README.md#run-the-baselines)). The episode's perception setting,
`LiveState.perception`, is `detector`: MSGNav's scene graph reads YOLO-World prompted with
ScanNet-200's class list (`class_set: scannet200`, `container.CLASS_SET`), the vocabulary the
paper starts from, and SAM. Other methods read the same detections through `perception.py`'s
service.

## Set up the host

1. Fetch and patch the source: `python scripts/setup_baselines.py` runs
   `git submodule update --init` for MSGNav and 3D-Mem and applies `msgnav.patch` and
   `3d-mem.patch`. It changes nothing on a second run, and `container.docker_command` and
   `perception._start` apply a missing patch before they mount the source.
2. Install Docker and the NVIDIA Container Toolkit, and add the serving user to the `docker`
   group.
3. Build the image from the repository root:

   ```sh
   docker build -t pacednav/msgnav baselines/msgnav
   ```

4. Point `$HM3D_ASSET_ROOT`, `$HM3D_EPISODES_ROOT` and `$GOAT_ROOT` at the scenes and episodes every other
   method reads.

| variable | default | meaning |
|---|---|---|
| `BASELINE_IMAGE` | `pacednav/msgnav` | image `container.py` and `perception.py` run, for MSGNav and 3D-Mem alike |
| `RUN_GPUS` | every GPU but the perception service's | the MSGNav runs' `docker run --gpus` value |
| `PERCEPTION_GPUS` | the host's last GPU | the perception services' `docker run --gpus` value; service `k` takes its `k`-th device, wrapping around |
| `PERCEPTION_URL` | `http://127.0.0.1:8770` | where `perception.py` reaches perception service 0; service `k` answers `k` ports past it |
| `PERCEPTION_SERVICES` | `1` | perception services a host runs at most; a batch runs one per worker up to it, and worker `i` reads service `i` modulo that number |

The runs and the perception services never share a GPU: `container.gpu_split` refuses a run whose
two settings overlap, or a host with one GPU.

YOLO-World (`yolov8x-world.pt`) and SAM (`sam_l.pt`) download into
`$PACEDNAV_DATA_ROOT/msgnav_cache` on first use.

## One run

`runner.play` runs one episode through `baselines.container.play`, which 3D-Mem
(`baselines/mem3d`) shares:

1. Writes the episode's played subtasks and their goals as MSGNav's test set, `container.test_set`,
   and the settings in `container.overrides`, under `dashboard/msgnav/`.
2. Starts an OpenAI-compatible `/v1/chat/completions` bridge on 127.0.0.1. Each MSGNav model
   call becomes one tool-free provider call under the batch's provider headers (`codex`,
   `claude_code`, or any other `a11.sdk.interact_with_llm` backend), and lands in the episode's
   conversation record.
3. Runs the container with host networking. The source, the HM3D tree and the work directory
   are mounted; CLIP downloads persist in `$PACEDNAV_DATA_ROOT/msgnav_cache`.
   `dashboard/msgnav/msgnav.log` holds its output.
4. Replays each line of `out/trajectory_<scene>_0.jsonl` as MSGNav writes it, through
   `container.stream`, so the dashboard follows the run live. The yaw between headings counts
   as robot actions, which each task reports; the episode plays to MSGNav's own step budget
   (`EpisodeState.actions_unlimited`), and no task stops at `metrics.MAX_ACTIONS`.
5. Finishes the episode with no answer on MSGNav's own stop, a model-confirmed target, and
   `chains.score_episode` scores the final pose. Any other end -- MSGNav's step limit, a failed model
   or planner call -- leaves the episode unfinished, as a model run without
   `finish` is.

A run first takes the `container.DETECTOR_LOCK` of a free run GPU,
`RUN_GPUS`, and plays on that GPU alone, so one MSGNav or 3D-Mem container per GPU holds its
detector, SAM and CLIP, about 9 GB of GPU memory. A run waiting for a GPU stays queued; runs of other methods take no turn.

A run observes a found target from `benchmarks.APPROACH_STANDOFF_M`, 0.5 m, the standoff agent-graph's
approach takes, in place of the planner's own `final_observe_distance` of 1.5 m. A goal's view
points lie within 1 m of its object, so a stop 1.5 m away falls outside every one.

## The episode log

`GraphState.log` records MSGNav's own actions, one group per MSGNav step:

| entry | steps | result |
|---|---|---|
| `msgnav_move` | 1 | geodesic metres from the previous pose on the episode's navmesh; the route's corners extend the trail |
| `msgnav_observe` | 0 | headings captured; the last heading's RGB and depth frames are archived for the replay |
| `msgnav_choose` | 0 | the target its model chose, as the prompt names it: `frontier 3`, `object 12` |

A rig whose view misses the floor under the body, `habitat` and `stretch`, sweeps each step's
headings pitched `sim.LOOK_PITCH_DEGREES` down before the level ones
(`down_view_tilt_deg` in MSGNav's settings). The downward views feed MSGNav's scene graph and
TSDF and stay out of its surrounding-view prompt; the sweep spends one tilt down and one back.

MSGNav's first panorama opens the episode; no shared opening `look` precedes it.

`dashboard/msgnav.json` records the model, the call count, token usage and
MSGNav's own verdict (`success` within `chains.SUCCESS_DISTANCE_M` of a view point, `goal_distance_m`, `stop_reason`).

## Sensors

MSGNav runs with the episode's camera rig, `LiveState.camera_rig`, named by the episode: its height, field of view, resolution and downward tilt.

| rig | height | field of view | resolution | tilt |
|---|---|---|---|---|
| `habitat` | 0.88 m | 79 degrees | 640x480 | level |
| `wide` | 1.5 m | 120 degrees | 1280x1280 | 30 degrees down |

Depth pixels more than the rig's `view_radius_m` (5 m, 3 m on `stretch`) away horizontally are dropped
before the scene graph reads them, the range every other method's captures keep. The TSDF
reads voxels within 3 m and takes the uncut depth. Frames reach the model at most 512 px on
their longer side, in the sensor's own aspect. Its
navmesh is the scene's `.basis.navmesh`; `follow` snaps each pose onto the episode's own
navmesh.

## The perception service

`perception.py` serves YOLO-World + SAM perception, MSGNav's own, to an episode with
`detector` perception. `perception_service.py` in the submodule holds YOLO-World, SAM and CLIP and
one MSGNav scene graph per episode, and runs MSGNav's `Scene.update_scene_graph` and periodic
cleanup on each capture with the settings of `cfg/eval_hm3d.yaml`: detections need confidence
0.4, and objects lie within 5 m of the body, `sim.VIEW_RADIUS_M`, past the config's 3.5 m. It answers each capture with one merged object id
per pixel and each object's raw category, which `sim.Scene.capture` reads. Object node ids carry the service's session for the episode, so a scene graph
rebuilt after a service restart names no object an earlier one named. The first capture starts
the container where nothing answers on its service's port: `pacednav-msgnav-perception` for service
0, `pacednav-msgnav-perception-<k>` for service `k`. A service handles one capture at a time, so a
batch runs one per worker, up to `PERCEPTION_SERVICES`, each worker reading one; the
serving process's own plays read service 0. A batch starting while no other runs removes every
`pacednav-msgnav-perception*` container and starts that many fresh ones, or none where none of its
runs reads the service: MSGNav and 3D-Mem run their own detector. A batch run releases its episode's scene graph
when it ends.

## Patch changes

`msgnav.patch` (`git apply` over `03681a1`) changes:

- `src/const.py` reads the endpoint, key, model, token limit and reasoning effort from
  `MSGNAV_BASE_URL`, `MSGNAV_API_KEY` and `MSGNAV_MODEL`, and every client uses them.
- The new `perception_service.py` serves YOLO-World, SAM and MSGNav's scene graph over HTTP;
  `Scene.update_scene_graph` keeps each kept detection's merged object id and mask as
  `frame_objects` for it.
- The evaluations take `scene_dir`, `navmesh_path` (with `{scene_id}`), `-o` over a second
  config, `view_radius_m`, `down_view_tilt_deg` and `success_distance`, and prompt the detector
  with ScanNet-200.
- A GOAT-Bench run reads goal pictures by instance and image index, names an ObjectNav goal
  by its `object_name`, and stops a task at 500 robot actions (`src/action_budget.py`),
  counted as the replay counts them.
- The evaluation streams each pose, its headings and its decision to
  `trajectory_<key>.jsonl`, a line closing each subtask, and `src/run_record.py` writes
  `trajectory_<key>.json` and a manifest per episode. Objects lie within `obj_include_dist`,
  3.5 m, as played.

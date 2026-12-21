# Run the 3D-Mem baseline

`3D-Mem/` is a submodule of the authors' repository
[UMass-Embodied-AGI/3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem), pinned to commit
`f445e08`. The changes this repository needs ship as `3d-mem.patch`, applied over that commit.
3D-Mem is MIT-licensed (`3D-Mem/LICENSE`). `runner.play` runs it on an opened HM3D or GOAT-Bench episode (see
[Run the baselines](../../README.md#run-the-baselines)).

3D-Mem's memory is a set of snapshots: frames chosen by hierarchical clustering of its 3D
objects, each showing a group of them. Each step its model chooses either a snapshot's object or
a frontier image, and it stops on reaching a chosen snapshot.

## Set up the host

1. Fetch and patch the source: `python scripts/setup_baselines.py`, which also patches MSGNav
   ([the MSGNav setup](../msgnav/README.md#set-up-the-host)); a run applies a missing patch
   itself.
2. Build the MSGNav image, which carries 3D-Mem's runtime as well:
   [the MSGNav setup](../msgnav/README.md#set-up-the-host).

`BASELINE_IMAGE`, `RUN_GPUS` and `PERCEPTION_GPUS` apply to 3D-Mem runs too, and its
YOLO-World, SAM and CLIP weights share `$PACEDNAV_DATA_ROOT/msgnav_cache`.

## One run

`runner.play` runs one episode through `baselines.container.play`, as MSGNav's does
([One run](../msgnav/README.md#one-run)), with these differences:

- The container runs `run_goatbench_evaluation.py` with `cfg/eval_goatbench.yaml` for every
  episode. The test set is `container.test_set`, one memory across the episode's subtasks.
- The model endpoint reaches the container as `MEM3D_BASE_URL`, `MEM3D_API_KEY` and
  `MEM3D_MODEL`. Each step makes one text-only prefiltering call and one to three explore
  calls, which carry the snapshots, their object crops, the frontier images and the forward
  view. 3D-Mem's own answer parsing applies; its sampling settings do not.
- Its own stop is `snapshot reached`. `step budget` closes a task as a budget does, and a failed
  model, planner or step call as a stall.
- `dashboard/mem3d/` holds the work directory and `mem3d.log`, and `dashboard/3d-mem.json` the
  call count, token usage and 3D-Mem's own verdict, `subtasks` included.

`GraphState.log` records 3D-Mem's actions as `mem3d_move`, `mem3d_observe` and `mem3d_choose`,
as [MSGNav's episode log](../msgnav/README.md#the-episode-log) describes. A choice reads
`snapshot <frame> object <id> <class>` or `frontier <i>`.

## Perception and sensors

The episode's perception, `LiveState.perception`, is `detector`: 3D-Mem's own YOLO-World
prompted with ScanNet-200's classes, and SAM, with its own thresholds.

CLIP features, depth lifting, object merging and snapshot clustering run unchanged. A run takes a run GPU's `container.DETECTOR_LOCK`, as an MSGNav run does. It observes
a found target from `benchmarks.APPROACH_STANDOFF_M`, 0.5 m, as MSGNav does.

3D-Mem renders with the episode's camera rig, `LiveState.camera_rig`, as MSGNav does: the
`wide` rig is 3D-Mem's own camera, 1.5 m up, 120 degrees, 1280x1280, 30 degrees down. Frames
reach the model at most 512 px on their longer side, in the sensor's aspect, in place of its
360x360. Depth pixels past the rig's `view_radius_m` are dropped before the scene graph
reads them, and a rig whose view misses the floor sweeps each step's headings pitched down.

## Patch changes

`3d-mem.patch` (`git apply` over `f445e08`) changes:

- `src/const.py` reads the endpoint, key and model from `MEM3D_BASE_URL`, `MEM3D_API_KEY` and
  `MEM3D_MODEL`, and both chat clients use them.
- `scene_dir` names one scene directory, `navmesh_path` a navmesh baked for another body, and
  `-o` merges a second config file.
- `view_radius_m` and `down_view_tilt_deg` act as in MSGNav's patch.
- A GOAT-Bench run reads goal pictures by instance and image index, renders on the
  container's EGL device, names goals by `object_name`, and stops a task at 500 robot actions
  (`src/action_budget.py`), counted as the replay counts them.
- The evaluation streams each pose, its headings and its decision to `trajectory_<key>.jsonl`,
  with a line closing each subtask, and writes `trajectory_<key>.json` per episode. Objects lie
  within `obj_include_dist`, 3.5 m, as played.

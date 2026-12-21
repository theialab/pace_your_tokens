<div align="center">

# Pace Your Token$

***Efficient Embodied Search in Open-world Indoor Scenes***<br>
**Official code for GOAT-Bench and HM3D-OVON**

[Maria Taktasheva](https://mtaktash.github.io)<sup>1</sup>,
[Lily Goli](https://lilygoli.github.io)<sup>2,3</sup>,
[Andrea Tagliasacchi](https://theialab.ca)<sup>1,2,3</sup>,
[Niloy J. Mitra](http://www0.cs.ucl.ac.uk/staff/n.mitra/)<sup>4</sup>

<sub><sup>1</sup>Simon Fraser University &nbsp; <sup>2</sup>Wayve Labs &nbsp; <sup>3</sup>University of Toronto &nbsp; <sup>4</sup>University College London</sub>

[![License](https://img.shields.io/badge/License-Apache_2.0-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11-blue.svg?logo=python&logoColor=white)
![habitat-sim](https://img.shields.io/badge/habitat--sim-0.3.3-green.svg)
[![A11](https://img.shields.io/badge/A11-0.10.1-black.svg?logo=github&logoColor=white)](https://github.com/JetBrains/actionengine)

<a href="page/teaser/teaser_video.mp4"><img src="assets/teaser.jpg" width="100%" alt="Three agents search the same house for nine goals: PacedNav finds 7 of 9 with 121k tokens, the MSGNav agent 5 of 9 with 553k, and a naive unpaced agent 5 of 9 with 1.41 to 2.47M tokens."></a>

▶️ [Watch the teaser video](page/teaser/teaser_video.mp4)

</div>

PacedNav searches HM3D houses for goal objects it cannot see yet. It builds a scene memory from
its own RGB-D captures: a map (an occupancy grid with points and frontiers), a visual memory (the
posed frames it captured) and a semantic layer (rooms from Voronoi segmentation, the links between
them, detected objects, notes, and one note per task). Each model call shows two views of that
memory, a map image (the semantic map) and indented text (the text map). The model acts through
skills that run locally (`move`, `finish`, `path`, `recall`, `note`, `reveal` and `detect`) and
is called again once their results are back.

Python calls, model tools and the browser dashboard share one set of action definitions, built on
[A11](https://github.com/JetBrains/actionengine).

## 🔧 Installation

You need Linux x86-64 (glibc 2.34 or newer), an NVIDIA GPU with its driver, and
[Miniconda](https://www.anaconda.com/docs/getting-started/miniconda/install). The setup also
uses OpenCV development files, `pkg-config` and a C++ compiler for the room segmentation library,
Docker with the NVIDIA Container Toolkit for the object detector and the baselines, and Node 20.9
or later for the dashboard. On Ubuntu:

```bash
sudo apt install libopencv-dev pkg-config g++
```

Create the environment and run the setup from the repository root:

```bash
conda create -y -n pacednav --override-channels -c conda-forge python=3.11 pip
conda activate pacednav
scripts/setup.sh
```

`scripts/setup.sh` installs:

1. the Python dependencies at their tested versions (`requirements.txt`), and this package;
2. habitat-sim 0.3.3 and magnum;
3. the room segmentation library, a pinned build of
   [IPA Voronoi segmentation](https://github.com/ipa320/ipa_coverage_planning/tree/986c18384ed884dadd3bc857cd0c47c13b7d4716/ipa_room_segmentation),
   into `$PACEDNAV_DATA_ROOT/native/`;
4. the MSGNav and 3D-Mem sources at their pinned commits with our patches applied, and the
   Docker image `pacednav/msgnav` that serves the detector and runs the baselines (`git status`
   then lists `baselines/msgnav/MSGNav` and `baselines/mem3d/3D-Mem` as modified: those are the
   patches);
5. the dashboard's Node packages.

It skips steps 4 and 5, and says so at the end, when Docker or npm is missing; run it again once
they are installed. It is safe to rerun.

**habitat-sim.** PyPI has no usable habitat-sim wheels, so the setup builds two with
`scripts/build_habitat_wheel.sh` into `dist/`: habitat-sim 0.3.3, built headless without Bullet,
and its magnum bindings. The build takes a while. To skip it, put wheels built that way, named
`habitat_sim-0.3.3-cp311-cp311-manylinux_2_34_x86_64.whl` and
`magnum-0.0.0-cp311-cp311-manylinux_2_34_x86_64.whl`, in the repository root or in `dist/`
before running the setup. Git ignores both places. The wheels use the host's libGL and libEGL.

**A11.** `a11-kit==0.10.1` is the PyPI build of
[JetBrains/actionengine](https://github.com/JetBrains/actionengine).

**OpenCV.** If `pkg-config` cannot find `opencv4`, set `OPENCV_ROOT` to an extracted Linux
OpenCV installation (holding `usr/include/opencv4` and `usr/lib`) before running the setup.

## 📦 Data

Raw datasets stay outside the repository. You need:

| dataset | where | variable (default) |
| --- | --- | --- |
| [HM3D scenes](https://aihabitat.org/datasets/hm3d-semantics/) (v0.2, [access request and download](https://matterport.com/partners/meta)): the habitat meshes and navmeshes, the semantic annotations and the semantic configs, of the val archives (`val_unseen` scenes) and the train archives (`val_seen` and `val_seen_synonyms` scenes) | extracted, each archive in its own directory | `HM3D_DOWNLOAD_DIR` (none) |
| [GOAT-Bench](https://mukulkhanna.github.io/goat-bench/) episodes | the dataset's `hm3d/v1` directory, holding `val_unseen/content/<scene hash>.json.gz` | `GOAT_ROOT` (`~/data/goat_bench/hm3d/v1`) |
| [HM3D-OVON](http://naoki.io/portfolio/ovon.html) episodes | the extracted `hm3d` directory of the [episode archive](https://huggingface.co/datasets/nyokoyama/hm3d_ovon), holding `val_seen/`, `val_seen_synonyms/` and `val_unseen/`, each with `content/<scene hash>.json.gz` | `HM3D_EPISODES_ROOT` (`~/data/ovon/hm3d`) |

Prepare every scene that has a benchmark episode file:

```bash
HM3D_DOWNLOAD_DIR=<extracted archives> scripts/prepare_data.sh
```

Or only some scenes:

```bash
HM3D_DOWNLOAD_DIR=<extracted archives> scripts/prepare_data.sh 00800-TEEsavR23oF 00802-wcojb4TFT35
```

The script links each scene into the asset tree at `$HM3D_ASSET_ROOT` (default `~/data/HM3D`),
materializes the ground truth the simulator and planner read, and renders the GOAT-Bench
image-goal pictures. Work already done is skipped. habitat-sim prints `No Glob path result found`
warnings for the scenes that are not prepared; they are harmless.

Everything the code generates lives under one root, `$PACEDNAV_DATA_ROOT` (default `data/` in the
repository): houses (`gt/`), navmeshes (`navmesh/`), scene meshes patched with solid back faces
so holes in a scan render as surfaces (`hm3d_backface/`), episode records (`episodes/`), model
conversations (`a11/`), batch job files (`batch_jobs/`), GOAT goal pictures
(`goat_goal_images/`), the segmentation library (`native/`) and detector weights
(`msgnav_cache/`).

A benchmark sweep plays the episodes of the prepared houses. `goat_val_unseen` plays every
episode of each scene; `hm3d_val_seen`, `hm3d_val_seen_synonyms` and `hm3d_val_unseen` each
play the 120 episodes MTU3D's released set lists for that split
(`agent/benchmarks/mtu3d_hm3d_episodes.json`), in the scenes it lists.

## 🔍 Detector

`detector` perception reads objects from MSGNav's YOLO-World and SAM pipeline, served from the
`pacednav/msgnav` image. Nothing needs starting by hand: the first detector capture of a play, or
the start of a batch, starts the container `pacednav-msgnav-perception` on port 8770 and waits for
its models. The weights download into `msgnav_cache/` on first use. Methods without a detector
start no service.

The service takes the host's last GPU and the baseline runs take the others; they never share a
GPU, so a one-GPU host sets `RUN_GPUS` and `PERCEPTION_GPUS` explicitly.

| variable | default | meaning |
| --- | --- | --- |
| `PERCEPTION_GPUS` | the host's last GPU | `docker run --gpus` value of the services |
| `RUN_GPUS` | every other GPU | `docker run --gpus` value of the baseline runs |
| `PERCEPTION_URL` | `http://127.0.0.1:8770` | where service 0 answers; service `k` answers `k` ports past it |
| `PERCEPTION_SERVICES` | `1` | services a batch runs, one per worker up to this number |
| `BASELINE_IMAGE` | `pacednav/msgnav` | the image |

## 🚀 Running benchmarks

`scripts/run_batch.py` plans a split, starts `--workers` worker processes (at most 5, each with
its own simulator and 4 GiB of free GPU memory) and waits for them. Play GOAT-Bench with the
default model, Claude Code with `claude-opus-5-5`:

```bash
python scripts/run_batch.py run1 --split goat_val_unseen --method agent-graph --workers 3
```

Play two methods with a provider that takes a key:

```bash
export A11_LLM_API_KEY=<key>
python scripts/run_batch.py run2 --provider gpt --model <model> \
    --method agent-graph --method agent-geometric --workers 3
```

| option | meaning |
| --- | --- |
| `tag` | batch tag written onto every episode and used as the job name |
| `--provider`, `--model` | the playing model (see Settings); default `claude_code` with `claude-opus-5-5` |
| `--split` | `goat_val_unseen` (default), `hm3d_val_seen`, `hm3d_val_seen_synonyms` or `hm3d_val_unseen` |
| `--method` | `agent-graph`, `agent-geometric` or `agent-unpaced`; repeatable |
| `--perception` | `detector` (default) or `no detector`, for methods whose setting fixes none |
| `--camera-rig` | `habitat`, `wide` or `stretch`; by default the benchmark's own: `wide` for GOAT-Bench, `stretch` (3 m view) for HM3D |
| `--max-tool-calls` | model rounds per task (default 100) |
| `--context-window` | tokens in the model's context window; the play compacts at 85% of it or at 200000 tokens, whichever is smaller (default 200000) |
| `--seeds` | runs of each method on each episode (default 1) |
| `--workers` | worker processes (default 1) |
| `--resume` | play the runs a stopped job of the same tag has not finished |

Each task also ends at 500 robot actions (0.25 m forward steps, 30-degree turns and tilts, and
the stop), counted as GOAT-Bench counts them. When the context reaches 85% of the window, a
tool-free turn summarizes the earlier rounds.

Episode records land in `$PACEDNAV_DATA_ROOT/episodes/<episode id>/dashboard/`, the job in
`batch_jobs/<tag>.json`, and the conversations under `a11/`. A finished episode carries its
score: each subtask succeeds when the final stop is within 0.25 m of a goal view point, and the
record holds SR, SPL, nDTW and the trajectory length. Read scores in the dashboard, or call the
`evaluate` action on an episode id. The script prints `<tag> <state>: <counts>` and exits 0 when
every run is done.

Print the system prompt as sent, or export an episode's replay as an MP4 (`--steps-only` needs
no simulator):

```bash
python scripts/print_prompt.py [--render [<episode id>]]
python scripts/export_replay_video.py <episode id>
```

## 📊 Baselines

[MSGNav](https://github.com/ylwhxht/MSGNav) and
[3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem) run in the baseline container on the same
episodes, from their public repositories with one patch each. After `scripts/setup.sh`, a
baseline plays one opened benchmark episode through its runner (`run_batch.py` launches the agent
methods only):

```python
import asyncio

from a11.sdk import llm

from agent import engine, types
from agent.runs import planning
from baselines.msgnav import runner

planned = next(planning.sweep("goat_val_unseen"))
opened = engine.open_episode(types.NewEpisode(
    dataset=planned.dataset, house=planned.house, seed=planned.dataset_seed,
    instruction=planned.instruction, floor_index=planned.floor_index,
    benchmark_episode=planned.benchmark_episode, tag="msgnav1",
))
headers = {
    llm.LlmHeaders.PROVIDER.value: "gpt",
    llm.LlmHeaders.MODEL.value: "<model>",
    llm.LlmHeaders.API_KEY.value: "<key>",
    llm.LlmHeaders.BASE_URL.value: "",
}
asyncio.run(runner.play(opened.episode_id, headers, msgnav_type="msgnav"))
```

`baselines.mem3d.runner.play(..., mem3d_type="3d-mem")` runs 3D-Mem. Each runner bridges the
baseline's model calls to the provider, replays its trajectory into the episode record and scores
the final pose with the same scorer. See [baselines/msgnav](baselines/msgnav/README.md) and
[baselines/mem3d](baselines/mem3d/README.md).

## 👀 Viewing episodes

Serve the actions, then start the dashboard at http://localhost:3011:

```bash
a11 serve scripts/serve.py --ws --ws-port 8011
npm run dev --prefix frontend
```

Write one self-contained HTML file per episode that opens from `file://`:

```bash
python scripts/export_site.py --out site [--episode <id>] [--dataset <name>] [--limit <n>]
```

See [frontend/README.md](frontend/README.md).

## ⚙️ Settings

**Methods.**

| method | perception | working memory | skills |
| --- | --- | --- | --- |
| `agent-graph` | `detector` | semantic map and text map | `move`, `finish`, `path`, `recall`, `note`, `reveal`, `detect` |
| `agent-geometric` | `no detector`: depth map and frames only | the map without area fills | `move` (points, frontiers), `finish`, `path`, `reveal` |
| `agent-unpaced` | `no detector` | the current camera frame each round, no text | `step` (a turn and a forward walk), `finish`; one conversation per episode |

**Model.** The provider and model are `--provider` and `--model` of `run_batch.py`, or
`$A11_LLM_PROVIDER` and `$A11_LLM_MODEL` for a call that names none. With neither, a play runs
`claude_code` with `claude-opus-5-5`; any other provider needs its model named. Providers are
`codex`, `claude_code`, `claude`, `gpt`, `openai`, `gemini`, `openrouter` and `ollama`.
`codex` and `claude_code` drive the installed Codex and Claude Code command-line tools through
their own login and take no key. `claude` reads `$A11_LLM_API_KEY` or `$ANTHROPIC_API_KEY`, `gpt`
and `openai` read `$A11_LLM_API_KEY` or `$OPENAI_API_KEY`, and `gemini` reads `$A11_LLM_API_KEY`,
`$GEMINI_API_KEY` or `$GOOGLE_API_KEY`. `$A11_LLM_BASE_URL` names a custom endpoint. Reasoning
effort is `medium` for Codex, the OpenAI API, Claude and OpenRouter.

**Environment variables.**

| variable | meaning |
| --- | --- |
| `PACEDNAV_DATA_ROOT` | generated-data root |
| `PACEDNAV_A11_ROOT` | conversation store, default `a11/` under the data root |
| `HM3D_ASSET_ROOT` | HM3D scene tree |
| `HM3D_DOWNLOAD_DIR` | the extracted HM3D archives `prepare_data.sh` reads |
| `HM3D_EPISODES_ROOT` | HM3D-OVON episode files |
| `GOAT_ROOT` | GOAT-Bench episode files |
| `A11_LOG_LEVEL` | log level of `scripts/serve.py`, default `info` |

## 🗂 Repository layout

| path | content |
| --- | --- |
| `agent/` | the importable agent |
| `agent/actions/` | the entry actions and controller loop; `skills/` (the model's tools) and `dashboard/` (reads for the frontend) |
| `agent/episode/` | episode creation, goals, the verbs behind the skills, the text map, evaluation |
| `agent/mapping/` | occupancy and frontiers, Voronoi areas, object groups, the map image, visual memory |
| `agent/sim/` | the habitat-sim session, walker, scene assets and house materialization |
| `agent/benchmarks/` | GOAT-Bench and HM3D episode readers, subtask chains, metrics |
| `agent/records/` | episode and conversation storage, replay |
| `agent/runs/` | batch planning and worker processes |
| `agent/state.py`, `agent/types.py`, `agent/engine.py` | episode state models, shared models, the engine the actions call |
| `scripts/` | `setup.sh`, `prepare_data.sh`, the commands above and `datasets/hm3d.py` |
| `frontend/` | the Next.js dashboard |
| `baselines/` | the MSGNav and 3D-Mem runners, patches and image |
| `tests/` | the pytest suite and the action-schema fixture `tests/actions.json` |

## 🧪 Tests

Run the suite from the repository root:

```bash
pytest
```

The baseline tests read the patched MSGNav and 3D-Mem sources that `scripts/setup.sh` checks out.

## 🙏 Acknowledgements

The simulator is [habitat-sim](https://github.com/facebookresearch/habitat-sim) on the
[HM3D](https://aihabitat.org/datasets/hm3d/) scenes. The tasks come from [GOAT-Bench](https://mukulkhanna.github.io/goat-bench/) and
[HM3D-OVON](http://naoki.io/portfolio/ovon.html), with the
episode lists MTU3D released. The detector service and a baseline come from
[MSGNav](https://github.com/ylwhxht/MSGNav), the other baseline from
[3D-Mem](https://github.com/UMass-Embodied-AGI/3D-Mem). Rooms come from
[IPA room segmentation](https://github.com/ipa320/ipa_coverage_planning), the back-face mesh fix
from [recuriosity](https://github.com/recuriosity/recuriosity), and the actions run on
[A11](https://github.com/JetBrains/actionengine). We thank the authors of these projects for their
code and data.

## 📜 License

PacedNav is licensed under the [Apache License 2.0](LICENSE). The code `scripts/setup.sh` fetches
keeps its own license: MSGNav and 3D-Mem are MIT-licensed, and the IPA room segmentation package
is LGPL for academic and non-commercial use. `agent/sim/backface.py` adapts code from
[recuriosity](https://github.com/recuriosity/recuriosity), also Apache-2.0.

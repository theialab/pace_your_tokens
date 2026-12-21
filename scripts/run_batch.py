"""Run a benchmark split with agent-graph, agent-geometric or agent-unpaced from the command line.

```sh
python scripts/run_batch.py run1 --model gpt-5 --provider gpt --split goat_val_unseen \
    --method agent-graph --method agent-geometric --workers 3
```

The script plans the split as a `types.BatchSweep`, starts `--workers` `agent.runs.batch_worker`
processes through `agent.runs.batch.launch` and stays alive as their parent until the job ends;
the workers end with it. `--resume` plays the runs a stopped job of the same tag has not
finished. Episode records land under `$PACEDNAV_DATA_ROOT` with the tag, and the job
file under ``batch_jobs/``. The provider reads its credentials from the environment.

Run from the repository root; this file adds the root to ``sys.path`` as every script here
does.
"""

from __future__ import annotations

import argparse
import sys
import time
import typing
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from a11.sdk import llm  # noqa: E402

from agent import types
from agent.actions import provider  # noqa: E402
from agent.runs import batch  # noqa: E402

METHODS = typing.get_args(types.LaunchedMethod)

POLL_S = 30


def main(argv: list[str] | None = None) -> int:
    """Launch the sweep and wait for its job; the exit status is 0 when every run is done."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tag", help="Batch tag written onto every episode.")
    parser.add_argument("--provider", default=provider.DEFAULT_PROVIDER)
    parser.add_argument("--model", help="Default: the provider's entry in provider.DEFAULT_MODELS.")
    parser.add_argument("--split", default="goat_val_unseen", choices=typing.get_args(types.BenchmarkSplit))
    parser.add_argument("--method", action="append", choices=METHODS, required=True)
    parser.add_argument("--perception", default="detector", choices=typing.get_args(types.PerceptionName))
    parser.add_argument("--camera-rig", choices=typing.get_args(types.CameraRigName),
                        help="default: the benchmark's own, wide for GOAT-Bench and stretch for HM3D")
    parser.add_argument("--max-tool-calls", type=int, default=types.SWEEP_ROUNDS)
    parser.add_argument("--context-window", type=int,
                        help="tokens in the model's context window; the play compacts at 85%% of"
                             f" it or at {types.COMPACT_TOKENS}, whichever is smaller")
    parser.add_argument("--seeds", type=int, default=1)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    model = args.model or provider.DEFAULT_MODELS.get(args.provider)
    if not model:
        parser.error(f"--model is required for provider {args.provider}")

    sweep = types.BatchSweep(
        split=args.split,
        types=args.method,
        seeds=args.seeds,
        max_tool_calls=args.max_tool_calls,
        context_window=args.context_window,
        camera_rig=args.camera_rig,
        perception=args.perception,
        resume=args.resume,
    )
    headers = {
        llm.LlmHeaders.PROVIDER.value: args.provider,
        llm.LlmHeaders.MODEL.value: model,
        llm.LlmHeaders.API_KEY.value: "",
        llm.LlmHeaders.BASE_URL.value: "",
    }
    batch.launch(types.BatchLaunch(tag=args.tag, sweep=sweep, workers=args.workers), headers)
    while (job := batch.read(args.tag)).state == "running":
        time.sleep(POLL_S)
    counts = {
        state: sum(run.state == state for run in job.runs)
        for state in ("done", "failed", "stopped")
    }
    print(f"{args.tag} {job.state}: {counts}")
    return 0 if job.state == "done" and counts["done"] == len(job.runs) else 1


if __name__ == "__main__":
    sys.exit(main())

"""Run one batch job in a process of its own, with its own simulator.

`agent.runs.batch.launch` starts ``python -m agent.runs.batch_worker`` and writes one
JSON object to its stdin: ``launch``, the `types.BatchLaunch`; ``headers``, the model headers
the job plays with; and ``parent``, the serving process's id. The worker's perception service
number arrives in the ``PERCEPTION_SERVICE`` environment variable. The worker plays its part of
the job through `agent.runs.batch.work` and exits when no run is left for it.
"""

from __future__ import annotations

import asyncio
import json
import logging
import sys

from agent import actions, types
from agent.runs import batch


def main() -> None:
    """Read the launch from stdin and play it."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s batch_worker %(message)s")
    payload = json.loads(sys.stdin.read())
    asyncio.run(batch.work(
        types.BatchLaunch.model_validate(payload["launch"]),
        payload["headers"],
        payload["parent"],
        actions.build_entry_registry(),
    ))


if __name__ == "__main__":
    main()

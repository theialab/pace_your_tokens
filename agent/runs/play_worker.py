"""Run one model play in a process of its own, relaying what it emits to the serving process.

`agent.actions.relay` starts ``python -m agent.runs.play_worker`` and writes one
JSON object to its stdin: ``action``, a name in `agent.actions.ENTRY`; ``request`` and
``house``, the play's inputs as JSON, ``house`` null where the request names an episode; and
``headers``, the model headers. The worker plays through the real handler with its own simulator
and writes one JSON line per event to stdout:

- ``log``: one record of the play's log node, its chunk as base64 MessagePack.
- ``text`` and ``thoughts``: one fragment of that port.
- ``summary``: the `PlaySummary` as JSON.
- ``pose`` and ``capture``: a walk's newest pose or capture for ``episode_id``, pickled and
  base64-encoded, at most every `RELAY_INTERVAL_S`.
- ``status``: the play's failure as ``code`` and ``message``; absent when it succeeds.

SIGTERM cancels the play, which records it as stopped.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import pickle
import signal
import sys
from typing import Any

from a11 import status as a11_status

from agent import actions, types
from agent.actions import play_episode_schema
from agent.sim import runtime

#: Seconds between two reads of this process's pose and capture registry.
RELAY_INTERVAL_S = 0.05


#: The event stream: the process's original stdout. `main` points fd 1 at stderr, so what a
#: library prints reaches the serving process's log and never the stream.
_events = sys.stdout


def _emit(kind: str, **fields: Any) -> None:
    _events.write(json.dumps({"kind": kind, **fields}) + "\n")
    _events.flush()


def _pickled(value: Any) -> str:
    return base64.b64encode(pickle.dumps(value)).decode()


async def _relay_live(sent: dict[tuple[str, str], int]) -> None:
    """Emit each pose and capture whose sequence moved since the last read."""
    for episode_id in runtime.runtimes.held_episodes():
        for kind, held in (
            ("pose", runtime.runtimes.latest_pose(episode_id)),
            ("capture", runtime.runtimes.latest_capture(episode_id)),
        ):
            if held is not None and sent.get((kind, episode_id)) != held.sequence:
                sent[(kind, episode_id)] = held.sequence
                _emit(kind, episode_id=episode_id, value=_pickled(held))


async def play(payload: dict[str, Any]) -> None:
    """Run one `ENTRY` play and emit its events until it ends."""
    action = actions.build_entry_registry().make_action(payload["action"])
    for name, value in payload["headers"].items():
        if value:
            action.set_header(name, value)
    log_node = action.get_log_node()
    action.run()
    await action["request"].finalize(
        play_episode_schema.PlayRequest.model_validate(payload["request"])
    )
    if payload.get("house") is None:
        await action["house"].close()
    else:
        await action["house"].finalize(types.NewEpisode.model_validate(payload["house"]))

    async def logs() -> None:
        async for chunk in log_node.iter_chunks(timeout=None):
            if chunk is None or chunk.is_null():
                continue
            _emit("log", chunk=base64.b64encode(chunk.to_msgpack()).decode())

    async def fragments(name: str) -> None:
        async for value in action[name].iter_values():
            _emit(name, value=str(value))

    async def summary() -> None:
        value = await action["summary"].consume(
            play_episode_schema.PlaySummary, allow_none=True
        )
        if value is not None:
            _emit("summary", value=value.model_dump(mode="json"))

    sent: dict[tuple[str, str], int] = {}

    async def live() -> None:
        while True:
            await _relay_live(sent)
            await asyncio.sleep(RELAY_INTERVAL_S)

    relay = asyncio.create_task(live())
    try:
        await asyncio.gather(logs(), fragments("text"), fragments("thoughts"), summary())
        await action.wait()
    except a11_status.StatusException as exc:
        _emit("status", code=exc.status.code.name, message=exc.status.message)
    finally:
        relay.cancel()
        await _relay_live(sent)
        action.cancel()


def main() -> None:
    """Read the play from stdin and run it, cancelling on SIGTERM."""
    global _events
    _events = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    payload = json.loads(sys.stdin.readline())

    async def run() -> None:
        task = asyncio.current_task()
        assert task is not None
        asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
        await play(payload)

    asyncio.run(run())


if __name__ == "__main__":
    main()

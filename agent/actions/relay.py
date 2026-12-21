"""Serve a model play from a worker process of its own.

`relayed` wraps one `ENTRY` play for the serving process. Its handler starts
``python -m agent.runs.play_worker`` with the play's inputs and model headers, re-emits the
worker's log records, text, thoughts and summary on the action's own ports, and stores relayed
poses and captures in this process's `agent.sim.runtime.runtimes`, which `sync_state`
reads. Each play runs on its own core and simulator; the serving process keeps the dashboard
reads. Cancelling the call terminates the worker, which records the play as stopped.
"""

from __future__ import annotations

import asyncio
import base64
import json
import pickle
import sys
from collections.abc import Awaitable, Callable

import a11

from agent import types
from agent.actions import play_episode_schema, provider
from agent.sim import runtime

#: Longest line one worker event may take; a capture event carries three encoded frames and a capture.
LINE_LIMIT_BYTES = 64 * 1024 * 1024

#: Seconds a terminated worker has to record its stop before it is killed.
STOP_GRACE_S = 10.0


def relayed(name: str) -> Callable[[a11.Action], Awaitable[None]]:
    """A handler playing the `ENTRY` action ``name`` in a `agent.runs.play_worker`."""

    async def handler(action: a11.Action) -> None:
        request = await action["request"].consume(play_episode_schema.PlayRequest)
        house = await action["house"].consume(types.NewEpisode, allow_none=True)
        process = await asyncio.create_subprocess_exec(
            sys.executable, "-m", "agent.runs.play_worker",
            stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
            limit=LINE_LIMIT_BYTES,
        )
        assert process.stdin is not None and process.stdout is not None
        process.stdin.write((json.dumps({
            "action": name,
            "request": request.model_dump(mode="json"),
            "house": house.model_dump(mode="json") if house is not None else None,
            "headers": provider.resolved_headers(action),
        }) + "\n").encode())
        await process.stdin.drain()
        process.stdin.close()
        summary = None
        failure = None
        try:
            async for line in process.stdout:
                event = json.loads(line)
                kind = event["kind"]
                if kind == "log":
                    action.log_chunk(a11.Chunk.from_msgpack(base64.b64decode(event["chunk"])))
                elif kind in ("text", "thoughts"):
                    await action[kind].put(event["value"])
                elif kind == "summary":
                    summary = play_episode_schema.PlaySummary.model_validate(event["value"])
                elif kind == "pose":
                    runtime.runtimes.remember_pose(
                        event["episode_id"], pickle.loads(base64.b64decode(event["value"]))
                    )
                elif kind == "capture":
                    runtime.runtimes.remember_capture(
                        event["episode_id"], pickle.loads(base64.b64decode(event["value"]))
                    )
                elif kind == "status":
                    failure = a11.Status(
                        code=a11.StatusCode[event["code"]], message=event["message"]
                    )
            code = await process.wait()
        except BaseException:
            process.terminate()
            try:
                await asyncio.wait_for(process.wait(), STOP_GRACE_S)
            except TimeoutError:
                process.kill()
            raise
        await asyncio.gather(action["text"].finalize(), action["thoughts"].finalize())
        if failure is not None:
            raise failure.to_exception()
        if summary is None:
            raise a11.Status(
                code=a11.StatusCode.INTERNAL,
                message=f"{name} worker exited with code {code} and no summary",
            ).to_exception()
        await action["summary"].finalize(summary)

    return handler

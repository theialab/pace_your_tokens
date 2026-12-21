"""Watch cancellation, deadlines, and control commands for long-running actions.

Long-running actions support three stop mechanisms:

1. **Cancellation.** A cancelled call aborts.
2. **The deadline.** ``x-a11-deadline`` says when the caller stops waiting, and
   `agent.actions.deadline.remaining` returns the remaining time. A walk that reaches
   the deadline reports its final position and names the deadline as the stop reason.
3. **The control port.** ``{"command": "stop"}`` on ``control_events`` asks the action to
   finish gracefully. ``kControlPort`` and ``StopSignal`` in the A11 standard library
   define this convention: ``stop`` ends a source's stream normally, and other commands
   reach the handler.

`Control` reads the port in a separate task. ``pause`` holds and ``resume`` releases; any other
command lands on `Control.requests` for the action to read. Unread commands are reported.

The reader takes a command string from a plain mapping and serves every action with a control
port. Each port defines its contract: `walk_control_port` declares `WalkCommand`, and
`sync_control_port` declares `SyncCommand`.
"""

from __future__ import annotations

import asyncio
from typing import Literal

import a11
from pydantic import BaseModel, Field

from agent import types
from agent.actions import deadline

class WalkCommand(BaseModel):
    """One command for a walk in progress."""

    model_config = types.STRICT

    command: Literal["stop", "pause", "resume"] = Field(
        description=(
            "``stop`` ends the walk where it stands and reports OK, ``pause`` holds it there,"
            " and ``resume`` releases it."
        )
    )


class SyncCommand(BaseModel):
    """One command for a state stream in progress."""

    model_config = types.STRICT

    command: Literal["stop", "request_state"] = Field(
        description=(
            '``stop`` ends the stream and reports OK. ``request_state`` sends the complete'
            " map state on `states` after a reader falls behind its deltas."
        )
    )


def walk_control_port() -> a11.ActionPortSchema:
    """Define the control port for a walk.

    The port is optional and streaming. An empty stream lets the walk run to completion without
    pausing.
    """
    return a11.ActionPortSchema(
        name="control_events",
        type="agent.actions.control.WalkCommand",
        typeinfo=WalkCommand,
        description=(
            'Control the active walk: {"command": "stop"} finishes where it stands, "pause"'
            ' holds it, and "resume" releases it. An empty stream lets the walk complete.'
        ),
    )


def sync_control_port() -> a11.ActionPortSchema:
    """Define the control port for a state stream."""
    return a11.ActionPortSchema(
        name="control_events",
        type="agent.actions.control.SyncCommand",
        typeinfo=SyncCommand,
        description=(
            'Control the active stream: {"command": "request_state"} sends the complete map'
            ' state on `states`, and {"command": "stop"} ends it. An empty stream runs until'
            " the caller's deadline."
        ),
    )


class Control:
    """Monitor the stop conditions of one long-running call.

    Built with the action, entered as a context manager so the reader task is cancelled
    whatever ends the call:

    ```python
    async with Control(action) as control:
        while not control.stopping:
            await control.wait_while_paused()
            ...
    ```
    """

    def __init__(self, action: a11.Action) -> None:
        self.action = action
        self.stopped_by: str = ""
        self._resumed = asyncio.Event()
        self._resumed.set()
        self._reader: asyncio.Task | None = None
        self._deadline = a11.get_deadline(action)
        #: Unhandled commands in arrival order. Actions read their own commands
        #: here.
        self.requests: asyncio.Queue[str] = asyncio.Queue()

    async def __aenter__(self) -> "Control":
        self._reader = asyncio.create_task(self._read())
        return self

    async def __aexit__(self, *_: object) -> None:
        if self._reader is not None:
            self._reader.cancel()
            # Await cancellation; the reader owns no state after this point.
            await asyncio.gather(self._reader, return_exceptions=True)

    @property
    def paused(self) -> bool:
        """Whether a caller holds the call."""
        return not self._resumed.is_set()

    @property
    def stopping(self) -> bool:
        """Whether anything has asked the call to end.

        Each check reads the wall-clock deadline between walk steps.
        """
        if self.stopped_by:
            return True
        if self._deadline != a11.infinite_future() and a11.now() >= self._deadline:
            self.stopped_by = "deadline"
        return bool(self.stopped_by)

    async def wait_while_paused(self) -> None:
        """Hold while a caller has paused the call, and return when it resumes.

        A pause that outlives the deadline ends the wait: a held walk still has a caller who
        stopped waiting for it.
        """
        left = deadline.remaining(self.action)
        try:
            await asyncio.wait_for(
                self._resumed.wait(), None if left.is_infinite() else left.float_seconds(),
            )
        except TimeoutError:
            pass

    async def _read(self) -> None:
        """Read the control port to its end, acting on each command as it arrives."""
        node = self.action["control_events"]
        node.set_expected_types("application/json", dict)
        async for command in node.iter_with_deadline(self._deadline):
            asked = command.get("command") if isinstance(command, dict) else getattr(
                command, "command", None
            )
            if asked == "stop":
                self.stopped_by = "control"
                self._resumed.set()
                return
            if asked == "pause":
                self.paused = True
                self._resumed.clear()
            elif asked == "resume":
                self.paused = False
                self._resumed.set()
            elif asked:
                await self.requests.put(asked)
            else:
                await self.action.logf("control: %r names no command, ignored", command)

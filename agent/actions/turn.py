"""Run one model turn, and return what the model said and which tools it ran.

A turn is one call to a provider action, fed the conversation so far and one new user
interaction. `run` drains that call's ports, chains what came back onto the history it was
given, and reports the tokens this turn alone spent.

``one_round`` ends the turn on the interaction carrying a round's tool results, whether the
backend publishes them as action outputs or as native content blocks. ``stop_after`` lets a
caller keep that provider loop alive across several tool rounds and select a later result as the
boundary. A provider action loops internally -- it collects the model's tool calls, runs them
against the bound registry, puts the results on ``new_interactions``, and asks again -- so a
caller holds its chosen boundary here and cancels the call.

Codex and Claude Code start each call of a reply as it streams in, so the boundary can arrive
before the reply's later calls. Every backend's round therefore ends at the same point: once the
reply that reached the boundary has settled (`Reported.settled_reply`), with a result for every
call it started and the backend's own mark of the reply's end, Codex's usage report after its
latest call or the Claude Code CLI's result. A Claude Code call runs one model turn
(`provider.thinking_config` sets ``max_turns``) and ends itself there with its usage roll-up, so
a turn lets it end rather than cancelling it (`claude_code_end`). A later turn fed the history
continues that conversation, where a backend resumes its recorded session.

`agent.actions.play_episode` runs every map-agent preset's tool-bearing turns this
way and selects its own observation boundary.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import functools
import json
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

import a11
from a11.sdk import llm
from a11.sdk import usage as a11_usage
# The SDK's registry of running Claude Code CLI children, the processes its transport spawned.
from claude_agent_sdk._internal.transport import subprocess_cli as claude_cli

from agent import engine, types
from agent.episode import text_map
from agent.records import store as episode_store
from agent.benchmarks import metrics
from agent.state import StepRecord

#: How long a turn waits for the run's usage event after its round ends, in seconds.
TERMINAL_USAGE_S = 1.0

#: How long a cancelled Codex turn waits for the usage report of the request in flight, in
#: seconds.
CANCEL_USAGE_S = 5.0

#: How long a finished turn waits for its relayed action logs, in seconds.
LOG_DRAIN_S = 5.0

#: How long a Claude Code turn past its boundary waits while the call publishes nothing new and
#: every tool call it published has its result, before terminating the CLI, and again after
#: that, in seconds. The SDK's own close allows the CLI 5 s to exit after its input closes.
CLAUDE_CODE_END_S = 20.0

#: The Claude Code result subtype of a call that ran its one model turn, a round's normal end.
MAX_TURNS = "error_max_turns"

#: The metadata key carrying a Claude Code roll-up's per-model counters, from which A11
#: measures the next roll-up of the session it resumes.
MODEL_USAGE = "model_usage"

#: One lock per event loop, held by each play verb for its whole run.
_IN_ORDER: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock] = (
    weakref.WeakKeyDictionary()
)


def in_order(
    handler: Callable[[a11.Action], Awaitable[None]],
) -> Callable[[a11.Action], Awaitable[None]]:
    """``handler``, run once every play verb this process started before it has ended.

    A provider starts a reply's calls in the order the model gave them and awaits them
    together, so a `walk` and a `finish` in one reply run in that order and the stop scores
    the pose the walk reached.
    """
    @functools.wraps(handler)
    async def ordered(action: a11.Action) -> None:
        # The lock is the handler's first wait, so verbs take it in the order they started.
        lock = _IN_ORDER.setdefault(asyncio.get_running_loop(), asyncio.Lock())
        async with lock:
            await handler(action)

    return ordered


@dataclass
class TurnResult:
    """What one turn produced."""

    #: Everything the model said in prose.
    text: str = ""
    #: The interactions this turn appended to the conversation.
    interactions: list[llm.Interaction] = field(default_factory=list)
    #: The tool names this turn's round ran, in call order.
    called: list[str] = field(default_factory=list)
    #: The tokens this turn spent, apart from every earlier turn's.
    usage: episode_store.TokenUsage = field(default_factory=episode_store.TokenUsage)

    @property
    def replies(self) -> int:
        """The model replies this turn carried, one per provider request."""
        return replies(self.interactions)


def replies(interactions: list[llm.Interaction]) -> int:
    """The model replies among ``interactions``: each run of assistant interactions carrying
    content is one reply, so a backend splitting a reply's text and calls counts it once."""
    count, previous = 0, None
    for interaction in interactions:
        if not interaction.content:
            continue
        if interaction.role == llm.Role.ASSISTANT and previous != llm.Role.ASSISTANT:
            count += 1
        previous = interaction.role
    return count


def pending_calls(interactions: list[llm.Interaction]) -> set[str]:
    """The ids of the tool calls ``interactions`` name and carry no result for.

    A backend publishing each result of a reply as its own interaction leaves the reply's
    later calls pending after its first result.
    """
    named: dict[str, str] = {}
    completed: set[str] = set()
    for interaction in interactions:
        calls, results = lifecycle(interaction)
        named.update(calls)
        completed |= results
    return set(named) - completed


def charge_next_reply(episode_id: str, before: int, produced: list[llm.Interaction]) -> bool:
    """Count the replies a provider call has made, and return whether the task in play has a
    round left for the reply the provider asks for next, as it always has under no round limit.

    ``before`` is the episode's round count before the call's first reply, and ``produced``
    the interactions the call has added. A round is one model reply, whatever calls it
    carries. While a call ``produced`` names has no result yet, the reply's results are still
    arriving: nothing is recorded and the call continues. Otherwise the count is recorded as
    ``before`` plus the replies made, and, where a round is left, plus the next reply, so a
    `finish` in that reply counts it. Each count is absolute, so a reply whose results
    arrive as several interactions is charged once.
    """
    if pending_calls(produced):
        return True
    state = engine.load_state(episode_id)
    state.model_tool_call_rounds = before + max(replies(produced), 1)
    left = not metrics.rounds_spent(state)
    engine.record_model_tool_call_rounds(episode_id, state.model_tool_call_rounds + left)
    return left


async def relay_logs(source: a11.AsyncNode, action: a11.Action) -> None:
    """Forward a nested model action's raw logs to its parent."""
    async for chunk in source.iter_chunks():
        if chunk is not None and not chunk.is_null():
            await action.log(chunk)


async def report_records(
    action: a11.Action,
    records: list[StepRecord],
    start: int,
    called: list[str] | tuple[str, ...] = (),
) -> list[str]:
    """Give the actions pane one card per `StepRecord`, numbering the first ``start + 1``.

    A card reads the record's `StepRecord.report`, the text the model was given, and its
    `StepRecord.result` where it has none.

    A11 relays a tool call's child logs under that call's name, so a call a runner makes
    outside a model's turn, such as the opening `move`, reaches the pane only this way. A record
    whose action is in ``called`` is already a card and is left out. Returns the actions
    reported.
    """
    names: list[str] = []
    for index, record in enumerate(records, start=start + 1):
        if record.action in called:
            continue
        metadata = {
            "a11-child-action": record.action,
            "a11-child-call-id": f"{record.action}-{index}",
        }
        await action.log(record.report or record.result or record.action, metadata=metadata)
        await action.log("completed", channel="lifecycle", metadata=metadata)
        names.append(record.action)
    return names


async def drain_logs(relay: "asyncio.Task[None]") -> None:
    """Wait briefly for a finished turn's relayed action logs."""
    try:
        await asyncio.wait_for(asyncio.shield(relay), LOG_DRAIN_S)
    except Exception:  # noqa: BLE001 -- a slow log does not hold up the play
        relay.cancel()
        await asyncio.gather(relay, return_exceptions=True)


async def run(
    call: a11.Action,
    *,
    history: list[llm.Interaction],
    question: llm.Interaction | None = None,
    text: a11.AsyncNode | None = None,
    thoughts: a11.AsyncNode | None = None,
    one_round: bool = False,
    on_interaction: Callable[[llm.Interaction], Awaitable[None]] | None = None,
    stop_after: Callable[[llm.Interaction], bool] | None = None,
) -> TurnResult:
    """Feed ``call`` the conversation, read one turn back, and extend ``history`` with it.

    ``call`` is a provider action the caller has already configured and run: its ``config``,
    ``tools`` and headers are set, and its registry is bound where the model may call tools.
    This function owns ``interactions`` and every output port.

    ``history`` is the durable conversation; `provider_context` derives what the provider is
    fed from it: the conversation from the latest turn tagged `OPENS`, summarised where a
    `summary_turn` records a summary.

    ``question`` is the user interaction opening this turn. Left ``None``, the conversation
    continues from the tool results it already ends on.

    ``on_interaction`` is awaited for each interaction as it arrives, the usage-only interaction
    the turn closes on included. ``history`` carries that interaction already, chained onto the
    one before it, so a caller records the conversation as the turn produces it rather than once
    the turn is over.

    A turn cancelled while a Codex call runs waits up to `CANCEL_USAGE_S` for the usage report
    of the request in flight, then records the usage read as it does at a round's end, and
    raises the cancellation.

    ``stop_after`` ends a multi-tool provider loop after a selected interaction. The interaction
    remains recorded before the call is cancelled. A Claude Code call is not cancelled at the
    boundary: the turn records what it publishes until it ends itself (`claude_code_end`).
    """
    before = episode_store.total_usage_of(history)
    spawned = set(claude_cli._ACTIVE_CHILDREN)
    asked = provider_context([*history, *([question] if question is not None else [])])
    for interaction in asked:
        await call["interactions"].put(interaction)
    await call["interactions"].finalize()

    if question is not None:
        chain(history, question)
    produced: list[llm.Interaction] = []
    # The interaction ``one_round`` or ``stop_after`` selects has arrived.
    boundary = asyncio.Event()
    # The reply that reached the boundary has settled.
    round_done = asyncio.Event()
    arrived = asyncio.Event()
    said: list[str] = []

    async def read_text() -> None:
        async for piece in call["text_output"]:
            said.append(str(piece))
            if text is not None:
                await text.put(piece)

    async def read_thoughts() -> None:
        async for piece in call["thoughts"]:
            if thoughts is not None:
                await thoughts.put(piece)

    async def read_interactions() -> None:
        async for interaction in call["new_interactions"]:
            adopt(interaction)
            produced.append(interaction)
            arrived.set()
            chain(history, interaction)
            if on_interaction is not None:
                await on_interaction(interaction)
            completed = lifecycle(interaction)[1]
            if completed and not boundary.is_set() and (
                one_round or (stop_after is not None and stop_after(interaction))
            ):
                boundary.set()
            if settle() and not _is_claude_code(produced):
                return

    def settle() -> bool:
        """Mark the round done once the boundary is in and its reply has settled, and return
        whether it is."""
        if boundary.is_set() and not round_done.is_set() and reported.settled_reply(
            _backend(produced), produced, terminal,
        ):
            round_done.set()
        return round_done.is_set()

    reported = Reported()
    terminal = asyncio.create_task(reported.read(call["event_stream"]))
    readers = [
        asyncio.create_task(reader())
        for reader in (read_text, read_thoughts, read_interactions)
    ]
    bounded = one_round or stop_after is not None
    # A failed call fails every port; each reader still reads what its port holds first.
    draining = asyncio.gather(*readers, return_exceptions=True)
    cut = cancelled = False
    try:
        if bounded:
            # The round ends on its settled reply, or on the call running out of interactions.
            # Ending it on whichever reader finishes first would cut the turn off at the text
            # port's close, which a backend reaches before it publishes the interaction that
            # text belongs to.
            hung = await wait_for_round(
                draining, terminal, reported, produced, arrived, boundary, round_done, settle,
                spawned,
            )
            cut = round_done.is_set() or hung
            if boundary.is_set() and _is_claude_code(produced):
                cut = hung or not await claude_code_end(call, draining, terminal, reported)
            elif round_done.is_set():
                # Settled by an event after the reader's latest interaction: read no further.
                readers[-1].cancel()
                if _backend(produced) == b"codex":
                    # A11 reports the request's usage after the message that settled the round.
                    await reported.codex_update(TERMINAL_USAGE_S)
            if cut or not call.is_done():
                # The round's results are published; the backend would otherwise ask again.
                call.cancel()
        else:
            await asyncio.gather(*readers)
            await call.wait()
    except asyncio.CancelledError:
        cancelled = True
        if _backend(history) == b"codex":
            await reported.next_codex(CANCEL_USAGE_S)
        call.cancel()
        raise
    finally:
        draining.cancel()
        for reader in readers:
            reader.cancel()
        await asyncio.gather(*readers, draining, return_exceptions=True)
        # A cut call leaves its stream open; a later reading of the thread counts anything
        # this one has yet to report.
        if (cut or cancelled) and any(
            update.provider == "codex" for update in reported.ledger.records.values()
        ):
            terminal.cancel()
        await _terminal(terminal)
        counted = reported.interaction([*history, *produced], produced)
        if counted is not None:
            produced.append(counted)
            chain(history, counted)
            if on_interaction is not None:
                await on_interaction(counted)
    return TurnResult(
        text="".join(said).strip(),
        interactions=produced,
        called=[name for name, _ in called_in(produced)],
        usage=episode_store.TokenUsage(**{
            name: value - (getattr(before, name) or 0)
            for name, value in episode_store.total_usage_of(history).model_dump().items()
            if value is not None
        }),
    )


class Reported:
    """The ``a11.usage`` updates a provider's event stream carries while one call runs.

    A11 reports each update as the provider's counters since the session last recorded usage:
    a Codex thread's running total against the snapshot of the thread's latest interaction, and
    a resumed Claude Code session's total against its previous roll-up. `codex` is set by each
    Codex update, and `result` names the subtype of a Claude Code call's result.

    The stream also carries the Codex app-server's own messages, in the order it sent them.
    `calls` counts the MCP tool calls the current Codex turn started, and `settled` is set by a
    ``thread/tokenUsage/updated`` message following the latest of them; that message clears
    `codex` until A11's update for it arrives.
    """

    def __init__(self) -> None:
        self.ledger = a11_usage.UsageLedger()
        #: Set by every event read.
        self.changed = asyncio.Event()
        self.codex = asyncio.Event()
        self.result = ""
        self.calls = 0
        self.settled = asyncio.Event()

    async def read(self, source: AsyncIterator[object]) -> None:
        """Follow ``source`` until it ends."""
        async for event in source:
            self.changed.set()
            if isinstance(event, dict) and event.get("type") == "result_message":
                self.result = str(event.get("subtype") or "")
            if isinstance(event, dict) and "method" in event:
                self._codex_message(event)
            update = a11_usage.parse_update(event)
            if update is not None and self.ledger.observe(update) and update.provider == "codex":
                self.codex.set()

    def _codex_message(self, message: dict[str, Any]) -> None:
        """Follow the turn's MCP tool calls and the usage reports after them."""
        method = message["method"]
        item = (message.get("params") or {}).get("item") or {}
        if method == "turn/started":
            self.calls = 0
            self.settled.clear()
        elif method == "item/started" and item.get("type") == "mcpToolCall":
            self.calls += 1
            self.settled.clear()
        elif method == "thread/tokenUsage/updated":
            self.codex.clear()
            self.settled.set()

    def settled_reply(
        self, backend: bytes | None, produced: list[llm.Interaction], ended: "asyncio.Task[Any]",
    ) -> bool:
        """Whether the latest reply in ``produced`` has ended with a result for every call it
        started.

        Every call ``produced`` names needs its result. Codex starts a reply's calls as their
        items stream in and reports the request's usage once its response completes, so the
        usage report following the latest started call comes after every call that reply
        makes, and the results must cover the calls it counts. The Claude Code CLI runs a
        reply's calls as their blocks stream in too and sends its result once the turn's tool
        results are in. ``ended``, the event stream's reader, ending stands for either mark.
        Other backends publish a reply's calls together.
        """
        if pending_calls(produced):
            return False
        if backend == b"codex":
            results = {
                call_id for interaction in produced for call_id in lifecycle(interaction)[1]
            }
            return (self.settled.is_set() or ended.done()) and len(results) >= self.calls
        if backend == b"claude_code":
            return bool(self.result) or ended.done()
        return True

    async def next_codex(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for the next Codex update."""
        self.codex.clear()
        await self.codex_update(timeout)

    async def codex_update(self, timeout: float) -> None:
        """Wait up to ``timeout`` seconds for the Codex update following the latest
        ``thread/tokenUsage/updated`` message, or the next one where none has arrived."""
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(self.codex.wait(), timeout)

    def interaction(
        self, history: list[llm.Interaction], produced: list[llm.Interaction],
    ) -> llm.Interaction | None:
        """A usage-only interaction carrying the updates read, tagged with the backend and
        session of ``history``'s latest interaction, or None where ``produced`` reports usage
        itself or no update arrived.

        A Claude Code message reading in ``produced`` is no report of the call's usage: a call
        whose last message carried tool calls has its roll-up on the event stream alone. The
        interaction then carries the roll-up's `MODEL_USAGE`, which A11 reads to measure the next
        roll-up of the session.
        """
        usage = self.ledger.totals()
        reporting = [interaction for interaction in produced if interaction.usage_metadata]
        if episode_store.total_usage_of(reporting).reported or (
            usage.input_tokens is None and usage.output_tokens is None
        ):
            return None
        metadata = next(
            (
                interaction.backend_specific_metadata
                for interaction in reversed(history)
                if interaction.backend_specific_metadata.get(llm.BACKEND_METADATA_KEY)
            ),
            {},
        )
        metadata = {
            key: value for key, value in metadata.items() if key != llm.TOOL_LOGS_METADATA_KEY
        }
        metadata[episode_store.PROVIDER_USAGE] = self.source()
        if (model_usage := self.model_usage()) is not None:
            metadata[MODEL_USAGE] = llm.encode_backend_value(model_usage)
        return llm.Interaction(
            role=llm.Role.ASSISTANT, backend_specific_metadata=metadata, usage_metadata=usage,
        )

    def model_usage(self) -> object | None:
        """The per-model counters of the latest Claude Code roll-up read, or None."""
        found = [
            update.source_usage.model_extra.get(MODEL_USAGE)
            for update in self.ledger.records.values()
            if update.provider == "claude_code" and update.source_usage is not None
            and update.source_usage.model_extra
        ]
        return next((value for value in reversed(found) if value), None)

    def source(self) -> bytes:
        """The latest update's provider counters, a Codex thread's snapshot among them."""
        sources = [
            update.source_usage for update in self.ledger.records.values()
            if update.source_usage is not None and update.scope.parent_agent_id is None
        ]
        return sources[-1].model_dump_json().encode() if sources else b"{}"


async def wait_for_round(
    draining: "asyncio.Future[Any]",
    terminal: "asyncio.Task[Any]",
    reported: Reported,
    produced: list[llm.Interaction],
    arrived: asyncio.Event,
    boundary: asyncio.Event,
    round_done: asyncio.Event,
    settle: Callable[[], bool],
    spawned: set[Any],
) -> bool:
    """Wait until the round is done or the call's readers have drained, and return whether a
    Claude Code CLI hung.

    ``draining`` gathers the call's port readers, ``terminal`` is its event-stream reader,
    ``produced`` the interactions the call has published, ``arrived`` is set as each one is,
    ``boundary`` once the round's selected interaction has arrived and ``round_done`` once its
    reply has settled; ``settle`` sets ``round_done`` where the reply has. The interaction
    reader settles a round as each interaction arrives; this settles one whose backend marks
    the reply's end on the event stream after the latest interaction.

    A Claude Code call past its boundary that publishes nothing new for `CLAUDE_CODE_END_S`,
    with a result for every call it published, has the CLI children started since the turn
    took ``spawned`` terminated, as the SDK transport's close escalates, and is hung where it
    stays quiet as long again; a bare cancel leaves the child sampling. A turn running beside this one in
    the process would lose a CLI started meanwhile; a play runs in a worker process of its own.
    """
    terminated = False
    while not draining.done() and not (round_done.is_set() and not _is_claude_code(produced)):
        arrived.clear()
        reported.changed.clear()
        # Only what has yet to happen can wake the wait.
        woken = [
            asyncio.ensure_future(event.wait())
            for event in (arrived, reported.changed, round_done) if not event.is_set()
        ]
        guarded = boundary.is_set() and _is_claude_code(produced)
        done, _ = await asyncio.wait(
            [draining, *([] if terminal.done() else [terminal]), *woken],
            timeout=CLAUDE_CODE_END_S if guarded else None, return_when=asyncio.FIRST_COMPLETED,
        )
        for waiter in woken:
            waiter.cancel()
        settle()
        if done or (not terminated and pending_calls(produced)):
            continue
        if terminated:
            return True
        terminated = True
        for process in claude_cli._ACTIVE_CHILDREN - spawned:
            if process.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    process.terminate()
    return False


async def claude_code_end(
    call: a11.Action,
    draining: "asyncio.Future[Any]",
    terminal: "asyncio.Task[Any]",
    reported: Reported,
) -> bool:
    """Let a Claude Code call past its round's boundary end itself, and return whether it did.

    Under ``max_turns`` the CLI ends the call after the model turn's tool results and sends its
    usage roll-up; A11 fails a call whose result is `MAX_TURNS`, which here is the round's
    normal end. Any other failure is raised. ``draining`` gathers the call's port readers,
    returning their exceptions, and ``terminal`` is its event-stream reader.
    """
    ended, _ = await asyncio.wait([draining], timeout=CLAUDE_CODE_END_S)
    if not ended:
        return False
    await asyncio.wait([terminal], timeout=TERMINAL_USAGE_S)
    done = asyncio.ensure_future(call.done.wait())
    await asyncio.wait([done], timeout=CLAUDE_CODE_END_S)
    done.cancel()
    failure = next(
        (outcome for outcome in draining.result() if isinstance(outcome, BaseException)), None,
    )
    if failure is not None and reported.result != MAX_TURNS:
        raise failure
    return True


def _is_claude_code(interactions: list[llm.Interaction]) -> bool:
    """Whether a Claude Code backend published any of ``interactions``."""
    return any(
        interaction.backend_specific_metadata.get(llm.BACKEND_METADATA_KEY) == b"claude_code"
        for interaction in interactions
    )


def _backend(interactions: list[llm.Interaction]) -> bytes | None:
    """The backend of the latest of ``interactions`` naming one."""
    return next((
        interaction.backend_specific_metadata[llm.BACKEND_METADATA_KEY]
        for interaction in reversed(interactions)
        if interaction.backend_specific_metadata.get(llm.BACKEND_METADATA_KEY)
    ), None)


async def _terminal(reader: "asyncio.Task[Any]") -> None:
    """Let the usage reader reach the end of its stream, for at most `TERMINAL_USAGE_S`.

    A cancelled call leaves the event stream open, so the wait is bounded and a turn keeps
    what the reader had read by then.
    """
    try:
        await asyncio.wait_for(asyncio.shield(reader), TERMINAL_USAGE_S)
    except BaseException:  # noqa: BLE001 -- a turn keeps what the reader read
        reader.cancel()


def adopt(interaction: llm.Interaction) -> None:
    """Carry a backend's own tool calls and results into the structural fields.

    A provider action bound directly leaves both in its native content, where only a loaded
    normalizer reads them. `a11.sdk.presentation` draws a tool run from ``action_calls`` and
    skips an interaction contributing no block, so a conversation recorded without them shows
    the user's turns and none of the model's. `lifecycle` already reads either shape; this
    writes what it found onto the interaction, once, before anything records it.
    """
    calls, completed = lifecycle(interaction)
    if calls and not interaction.action_calls:
        interaction.action_calls = [
            a11.ActionMessage(id=call_id, name=name) for call_id, name in calls.items()
        ]
    if completed and not interaction.action_outputs:
        interaction.action_outputs = {call_id: [] for call_id in sorted(completed)}


def provider_context(history: list[llm.Interaction]) -> list[llm.Interaction]:
    """``history`` as a provider is fed it: summarised, without usage records, with the images
    still in play.

    A usage record carries no content, which a backend refuses; its provider counters and
    `MODEL_USAGE` move onto the interaction kept before it, where Codex reads the thread snapshot
    its next turn counts from and A11 the Claude Code roll-up the session's next one counts from.
    A `SUMMARY_EXCHANGE` exchange is fed while it is in progress, at the end of ``history``, and never
    again.

    The feed starts at the latest turn tagged `OPENS`, a subtask's turn opening a conversation
    of its own; its copy carries the system prompt, and nothing before it is fed, so the
    provider resumes no session an earlier subtask opened. Where a later `summary_turn` records
    a summary, the feed starts at the round turn it keeps from instead: that turn's copy opens
    with the summary, and closes with the task turn's text and goal picture where the task in
    play opened earlier. Every copy from before the summary leaves its backend session behind,
    so the provider opens a session on the summarised conversation.

    Every image in the fed interactions reaches the provider, as a resumed Codex thread holds
    every image it was sent: each round turn's map or frame, the task turn's goal picture and
    the frames tool results return. A round turn whose map was unchanged carries none. Each fed
    interaction is a copy chained onto the one fed before it.
    """
    opened = opening_index(history)
    marker = next(
        (index for index in range(len(history) - 1, opened - 1, -1)
         if _tag(history[index], SUMMARY) is not None),
        None,
    )
    task = next(
        (index for index in range(len(history) - 1, -1, -1) if _is_task_turn(history[index])),
        None,
    )
    start = opened if marker is None else int(_tag(history[marker], SUMMARY) or b"0")
    exchange = len(history)
    while exchange and _tag(history[exchange - 1], SUMMARY_EXCHANGE) is not None:
        exchange -= 1
    instructions = next(
        (interaction.system_instructions for interaction in history
         if interaction.system_instructions),
        [],
    )
    fed: list[llm.Interaction] = []
    for index, interaction in enumerate(history):
        if not interaction.content:
            counters = {
                key: value for key, value in interaction.backend_specific_metadata.items()
                if key in (episode_store.PROVIDER_USAGE, MODEL_USAGE)
            }
            if fed and counters:
                fed[-1].backend_specific_metadata = {
                    **fed[-1].backend_specific_metadata, **counters,
                }
            continue
        if (index < start or (index < exchange and _tag(interaction, SUMMARY_EXCHANGE) is not None)
                or _tag(interaction, SUMMARY) is not None):
            continue
        copied = interaction.model_copy()
        if not fed and not copied.system_instructions:
            copied.system_instructions = list(instructions)
        if marker is not None and index < marker:
            copied.backend_specific_metadata = {
                key: value for key, value in interaction.backend_specific_metadata.items()
                if key not in SESSION_KEYS
            }
        if marker is not None and not fed:
            earlier = history[task] if task is not None and task < index else None
            copied = _opened_with(copied, history[marker], earlier)
            copied.system_instructions = list(instructions)
        copied.previous_interaction_id = fed[-1].id if fed else ""
        fed.append(copied)
    return _without_nameless(_without_repeats(fed))


def _call_identity(call: dict[str, Any]) -> str:
    """A native tool call's identity as `engine.call_key` reads it: its name and arguments but
    the episode and the reason; arguments that are no JSON object stand as they came."""
    function = call.get("function") or {}
    try:
        arguments = json.loads(function.get("arguments") or "{}")
    except (TypeError, ValueError):
        arguments = function.get("arguments")
    if isinstance(arguments, dict):
        arguments = {key: value for key, value in arguments.items()
                     if key not in ("episode_id", "reason")}
    return f"{function.get('name')}{json.dumps(arguments, sort_keys=True)}"


def _without_repeats(fed: list[llm.Interaction]) -> list[llm.Interaction]:
    """``fed`` with each native reply's tool calls cut at its first call repeating an earlier one
    of the reply, and the results of the calls cut, which `engine.count_tool_call` refused."""
    dropped: set[str] = set()
    for index, interaction in enumerate(fed):
        if not interaction.content:
            continue
        value = a11.from_chunk(interaction.content[0])
        if not isinstance(value, dict):
            continue
        if isinstance(calls := value.get("tool_calls"), list):
            seen: set[str] = set()
            for at, call in enumerate(calls):
                identity = _call_identity(call) if isinstance(call, dict) else str(call)
                if identity in seen:
                    dropped.update(str(one.get("id")) for one in calls[at:] if isinstance(one, dict))
                    value = {**value, "tool_calls": calls[:at]}
                    break
                seen.add(identity)
            else:
                continue
        elif dropped and isinstance(messages := value.get("messages"), list):
            value = {**value, "messages": [
                message for message in messages
                if not (isinstance(message, dict) and str(message.get("tool_call_id")) in dropped)
            ]}
        else:
            continue
        copied = interaction.model_copy()
        copied.content = [a11.to_chunk(value), *interaction.content[1:]]
        fed[index] = copied
    return fed


def _without_nameless(fed: list[llm.Interaction]) -> list[llm.Interaction]:
    """``fed`` without the native tool calls that name no function, and without their results:
    a provider refuses a request carrying one, and no tool ran it."""
    dropped: set[str] = set()
    for index, interaction in enumerate(fed):
        if not interaction.content:
            continue
        value = a11.from_chunk(interaction.content[0])
        if not isinstance(value, dict):
            continue
        if isinstance(calls := value.get("tool_calls"), list):
            kept = [call for call in calls if isinstance(call, dict)
                    and isinstance(name := (call.get("function") or {}).get("name"), str) and name]
            if len(kept) == len(calls):
                continue
            dropped.update(str(call.get("id")) for call in calls
                           if isinstance(call, dict) and call not in kept)
            value = {key: one for key, one in value.items() if key != "tool_calls"}
            if kept:
                value["tool_calls"] = kept
        elif dropped and isinstance(messages := value.get("messages"), list):
            value = {**value, "messages": [
                message for message in messages
                if not (isinstance(message, dict) and str(message.get("tool_call_id")) in dropped)
            ]}
        else:
            continue
        copied = interaction.model_copy()
        copied.content = [a11.to_chunk(value), *interaction.content[1:]]
        fed[index] = copied
    return fed


def _opened_with(
    first: llm.Interaction, summary: llm.Interaction, task: llm.Interaction | None,
) -> llm.Interaction:
    """``first``, the round turn a summarised feed starts at, opening with ``summary``'s text
    and closing with ``task``'s blocks, the task in play's text and goal picture, where that
    task opened before it: the task turn's map is left behind, and its last image stays where
    `with_goal_image` tagged it."""
    value = a11.from_chunk(first.content[-1])
    tail = content_blocks(task) if task is not None else []
    images = [index for index, block in enumerate(tail) if block.get("type") in _IMAGE_BLOCKS]
    goal = images[-1:] if task is not None and _tag(task, GOAL_IMAGE) else []
    tail = [block for index, block in enumerate(tail)
            if block.get("type") not in _IMAGE_BLOCKS or index in goal]
    value["content"] = [*content_blocks(summary), *value["content"], *tail]
    copied = first.model_copy()
    copied.content = [*first.content[:-1], a11.to_chunk(value)]
    if task is not None:
        copied.backend_specific_metadata = {
            **copied.backend_specific_metadata,
            **{key: held for key, held in task.backend_specific_metadata.items()
               if key in (TASK, GOAL_IMAGE)},
        }
    return copied


#: The metadata key tagging the user turn that carries a task's goal picture.
GOAL_IMAGE = "scene-explorer-goal-image"

#: The metadata key tagging the user turn that opens a task.
TASK = "scene-explorer-task"

#: The metadata key tagging a round turn, whose image is the map or the latest frame.
ROUND = "scene-explorer-round"

#: The metadata key tagging a round turn that sent no map, its map matching the last one sent.
MAP_UNCHANGED = "scene-explorer-map-unchanged"

#: The metadata key tagging a tool-free exchange no provider is fed again: the request for a
#: summary or a task note, and its reply.
SUMMARY_EXCHANGE = "scene-explorer-compaction"

#: The metadata key tagging a task note exchange beside `SUMMARY_EXCHANGE`.
TASK_NOTE = "scene-explorer-task-note"

#: The metadata key tagging the turn that opens a subtask's conversation of its own.
OPENS = "scene-explorer-opens"

#: The metadata key of a summary record; its value is the history index the feed keeps from.
SUMMARY = "scene-explorer-summary"

#: Backend metadata naming a provider session a later call would resume.
SESSION_KEYS = frozenset({"thread_id", "session_id"})

#: The share of the playing model's context window a round's context reaches before the
#: conversation is summarised.
SUMMARY_SHARE = 0.85

#: Round turns a summarised conversation keeps, the latest included.
KEEP_ROUNDS = 4

#: Estimated tokens a fed image costs, and UTF-8 bytes per text token.
IMAGE_TOKENS = 400
BYTES_PER_TOKEN = 4

#: The tool-free request a summary turn sends.
SUMMARY_REQUEST = (
    "The conversation is about to be shortened. Without calling a tool, summarise for"
    " yourself what you have searched, what you have ruled out, your candidates with their"
    " object tokens or points, and your plan. The summary replaces the rounds before the"
    " latest few."
)

#: The tool-free request a closing subtask's task note turn sends.
TASK_NOTE_REQUEST = (
    "This task has closed, and the next task starts in a new conversation that sees none of"
    " this one. Without calling a tool, write a short note for it: the areas you searched,"
    " the dead ends you found and anything else that may matter later. The engine appends"
    " every observed object to the note."
)


def tagged(interaction: llm.Interaction, key: str, value: bytes = b"1") -> llm.Interaction:
    """``interaction`` with metadata ``key`` set to ``value``."""
    interaction.backend_specific_metadata = {
        **interaction.backend_specific_metadata, key: value,
    }
    return interaction


def _tag(interaction: llm.Interaction, key: str) -> bytes | None:
    return (interaction.backend_specific_metadata or {}).get(key)


def _is_task_turn(interaction: llm.Interaction) -> bool:
    """Whether ``interaction`` opens a task."""
    return bool(_tag(interaction, TASK))


def _is_round_turn(interaction: llm.Interaction) -> bool:
    """Whether ``interaction`` is a round turn."""
    return bool(_tag(interaction, ROUND))


#: What `marks` names a tagged interaction, the first tag it carries deciding.
MARKS = (
    (TASK_NOTE, "task_note"), (SUMMARY_EXCHANGE, "compaction"), (SUMMARY, "summary"),
    (TASK, "task"), (ROUND, "round"),
)


def marks(history: list[llm.Interaction]) -> dict[str, str]:
    """Each tagged interaction's id and what it is: ``compaction`` for a summary request and
    its reply, which no provider is fed again, ``task_note`` for a task note request and its
    reply, which open the next subtask's conversation, ``summary`` for the summary record fed
    in place of earlier rounds, ``task`` for a round turn opening a task and ``round`` for any
    other round turn."""
    out: dict[str, str] = {}
    for interaction in history:
        mark = next((name for key, name in MARKS if _tag(interaction, key) is not None), None)
        if mark is not None:
            out[interaction.id] = mark
    return out


def result_images(history: list[llm.Interaction], call_id: str) -> list[tuple[str, bytes]]:
    """The images tool call ``call_id``'s result carried to the model, as ``(media type,
    bytes)`` in order; empty where the result is not in ``history`` or carried none."""
    for interaction in history:
        if call_id not in interaction.action_outputs:
            continue
        found: list[tuple[str, bytes]] = []
        for block in content_blocks(interaction):
            if block.get("tool_use_id", call_id) == call_id:
                _collect_images(block, found)
        return found
    return []


def _collect_images(value: Any, found: list[tuple[str, bytes]]) -> None:
    """Append each base64 image block or ``data:`` URL inside ``value`` to ``found``."""
    if isinstance(value, list):
        for item in value:
            _collect_images(item, found)
        return
    if not isinstance(value, dict):
        return
    source = value.get("source")
    if value.get("type") == "image" and isinstance(source, dict) and source.get("data"):
        found.append((str(source.get("media_type") or "image/jpeg"),
                      base64.b64decode(source["data"])))
        return
    if value.get("type") == "image" and isinstance(value.get("data"), str):
        found.append((str(value.get("mime_type") or "image/jpeg"), base64.b64decode(value["data"])))
        return
    url = value.get("image_url")
    url = url.get("url") if isinstance(url, dict) else url
    if value.get("type") in _IMAGE_BLOCKS and isinstance(url, str) and url.startswith("data:"):
        head, _, data = url.partition(",")
        found.append((head[len("data:"):].split(";", 1)[0] or "image/jpeg", base64.b64decode(data)))
        return
    for item in value.values():
        _collect_images(item, found)


def context_tokens(history: list[llm.Interaction]) -> int:
    """The tokens `provider_context` of ``history`` is estimated to cost: its text at
    `BYTES_PER_TOKEN`, and each image it keeps at `IMAGE_TOKENS`."""
    fed = provider_context(history)
    images = sum(_image_count(_decoded(chunk)) for item in fed for chunk in item.content)
    return sum(text_estimate(item) for item in fed) // BYTES_PER_TOKEN + images * IMAGE_TOKENS


def summary_at(context_window: int | None) -> int:
    """The context size, in tokens, at which a play summarises: `types.COMPACT_TOKENS`, or
    `SUMMARY_SHARE` of the playing model's ``context_window`` where that is smaller."""
    if context_window is None:
        return types.COMPACT_TOKENS
    return min(types.COMPACT_TOKENS, int(SUMMARY_SHARE * context_window))


def context_size(history: list[llm.Interaction], result: TurnResult) -> tuple[int, bool]:
    """The context a round's pass read, in tokens, and whether its provider reported it.

    A pass making one request reads the input tokens its provider reported for it, cache reads
    included. A pass making several reads its last reply's, where every reply reports its own:
    the last request carries the whole context. A pass reporting neither reads `context_tokens`
    of ``history``, the estimate.
    """
    if result.replies <= 1 and result.usage.input_tokens:
        return result.usage.input_tokens, True
    reports = [one for one in result.interactions if one.usage_metadata is not None]
    if result.replies > 1 and len(reports) == result.replies:
        latest = episode_store.total_usage_of(reports[-1:]).input_tokens
        if latest:
            return latest, True
    return context_tokens(history), False


def opening_index(history: list[llm.Interaction]) -> int:
    """The history index of the latest turn tagged `OPENS`, where the provider's conversation
    starts, or 0."""
    return next(
        (index for index in range(len(history) - 1, -1, -1) if _tag(history[index], OPENS)), 0,
    )


def summary_point(history: list[llm.Interaction]) -> int | None:
    """The history index a summary keeps from, the `KEEP_ROUNDS`-th latest round turn of the
    conversation `opening_index` starts; None where it has no more round turns than that, or
    the latest summary keeps from there on."""
    opened = opening_index(history)
    rounds = [
        index for index, interaction in enumerate(history)
        if index >= opened and _is_round_turn(interaction)
    ]
    if len(rounds) <= KEEP_ROUNDS:
        return None
    point = rounds[-KEEP_ROUNDS]
    marker = next(
        (_tag(item, SUMMARY) for item in reversed(history) if _tag(item, SUMMARY) is not None),
        None,
    )
    return point if marker is None or point > int(marker) else None


def summary_request() -> llm.Interaction:
    """The user turn asking for a summary, tagged `SUMMARY_EXCHANGE`."""
    return tagged(llm.Interaction(
        role=llm.Role.USER,
        content=[a11.to_chunk({
            "role": "user", "content": [{"type": "text", "text": SUMMARY_REQUEST}],
        })],
    ), SUMMARY_EXCHANGE)


def task_note_request() -> llm.Interaction:
    """The user turn asking a closing subtask for its task note, tagged `SUMMARY_EXCHANGE` and
    `TASK_NOTE`."""
    return tagged(tagged(llm.Interaction(
        role=llm.Role.USER,
        content=[a11.to_chunk({
            "role": "user", "content": [{"type": "text", "text": TASK_NOTE_REQUEST}],
        })],
    ), SUMMARY_EXCHANGE), TASK_NOTE)


def summary_turn(text: str, kept_from: int) -> llm.Interaction:
    """The record of a summary: the model's summary, and the history index of the round
    turn the provider is fed from on."""
    return tagged(llm.Interaction(
        role=llm.Role.USER,
        content=[a11.to_chunk({"role": "user", "content": [
            {"type": "text", "text": f"summary of earlier rounds:\n{text.strip()}\n\n"},
        ]})],
    ), SUMMARY, str(kept_from).encode())


def with_goal_image(interaction: llm.Interaction, image: bytes) -> llm.Interaction:
    """``interaction``, a user turn, with the JPEG ``image`` appended as the task's goal
    picture and tagged `GOAL_IMAGE`, so `provider_context` keeps it while the task is in play.
    """
    if not image:
        return interaction
    blocks = [{"type": "text", "text": "\n\nreference image:"}, image_block("image/jpeg", image)]
    value = a11.from_chunk(interaction.content[-1])
    value["content"] = [*value["content"], *blocks]
    interaction.content = [*interaction.content[:-1], a11.to_chunk(value)]
    return tagged(interaction, GOAL_IMAGE)


def image_block(media_type: str, data: bytes) -> dict[str, Any]:
    """``data`` as A11's neutral image part, which every backend reads; the OpenAI route drops
    an Anthropic ``source`` block."""
    return {"type": "image", "data": base64.b64encode(data).decode(), "mime_type": media_type}


_IMAGE_BLOCKS = frozenset({"image", "image_url", "input_image"})


def _decoded(chunk: a11.Chunk) -> Any:
    """A content chunk's decoded value, or ``None`` where it decodes to no JSON shape."""
    try:
        value = a11.from_chunk(chunk)
    except Exception:  # noqa: BLE001 -- an undecodable chunk carries no image block
        return None
    return value if isinstance(value, (dict, list)) else None


def _image_count(value: Any) -> int:
    """The image blocks and Ollama ``images`` lists in ``value``, one image each."""
    if isinstance(value, list):
        return sum(_image_count(item) for item in value)
    if not isinstance(value, dict):
        return 0
    if value.get("type") in _IMAGE_BLOCKS:
        return 1
    return sum(
        1 if key == "images" and isinstance(item, list) and item else _image_count(item)
        for key, item in value.items()
    )


def text_estimate(interaction: llm.Interaction) -> int:
    """Count text wrappers and tool content without counting encoded image bytes."""
    def textual(value: Any) -> Any:
        if isinstance(value, list):
            return [textual(item) for item in value]
        if isinstance(value, dict):
            if value.get("type") in _IMAGE_BLOCKS:
                return {"type": "image"}
            return {key: textual(item) for key, item in value.items() if key != "images"}
        return value
    count = 0
    for chunk in interaction.content:
        try:
            count += text_map.estimate(str(textual(a11.from_chunk(chunk))))
        except Exception:
            continue
    return count


def chain(history: list[llm.Interaction], interaction: llm.Interaction) -> None:
    """Append one interaction to ``history``, naming the one it follows."""
    interaction.previous_interaction_id = history[-1].id if history else ""
    history.append(interaction)


def called_in(interactions: list[llm.Interaction]) -> list[tuple[str, str]]:
    """The tool calls a turn's interactions carry, as ``(name, call id)`` in call order."""
    found: list[tuple[str, str]] = []
    for interaction in interactions:
        calls, _completed = lifecycle(interaction)
        found.extend((name, call_id) for call_id, name in calls.items())
    return found


def lifecycle(interaction: llm.Interaction) -> tuple[dict[str, str], set[str]]:
    """Tool calls and results carried structurally or in Claude Code content."""
    calls = {call.id: call.name for call in interaction.action_calls}
    completed = set(interaction.action_outputs)
    try:
        parts = llm.normalize_interaction(interaction).parts
    except Exception:  # noqa: BLE001 -- malformed content must not stop episode recording
        parts = []
    for part in parts:
        if part.type == llm.NormalizedContentType.TOOL_CALL and part.id and part.name:
            calls[part.id] = part.name
        elif part.type == llm.NormalizedContentType.TOOL_RESULT and part.call_id:
            completed.add(part.call_id)
    for block in content_blocks(interaction):
        if (
            block.get("type") == "tool_use"
            and isinstance(block.get("id"), str)
            and isinstance(block.get("name"), str)
        ):
            calls[block["id"]] = block["name"]
        elif block.get("type") == "tool_result" and isinstance(
            block.get("tool_use_id"), str
        ):
            completed.add(block["tool_use_id"])
    return calls, completed


def content_blocks(interaction: llm.Interaction) -> list[dict[str, Any]]:
    """Native message blocks where no loaded normalizer exposes them."""
    blocks: list[dict[str, Any]] = []
    for chunk in interaction.content:
        try:
            value = a11.from_chunk(chunk)
        except Exception:  # noqa: BLE001 -- unknown provider content is not lifecycle data
            continue
        content = value.get("content") if isinstance(value, dict) else None
        if isinstance(content, list):
            blocks.extend(block for block in content if isinstance(block, dict))
    return blocks

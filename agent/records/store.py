"""Persist an episode's native model interactions through A11.

``episode#<episode_id>#<run>`` is one model run, held by
  `a11.gateway.conversations.ConversationStore`, which appends by interaction id and is
  therefore idempotent under a replayed history. One node per run: a second play of the same
  episode opens its own, so a conversation and its token usage cover one play. `runs` lists
  an episode's nodes newest first and `conversation` reads the newest by default.

`dashboard` assembles the durable record and native conversation for the frontend. Archived
transcript rows remain readable from their episode directory but are never replicated.
"""

from __future__ import annotations

import io
import json
import os
import time
from pathlib import Path
from collections.abc import Sequence
from typing import Literal

import a11
from a11 import status as a11_status
from a11.data.serialization import get_global_serialization_registry
from a11.gateway import conversations
from a11.sdk import llm, presentation
from a11.sdk import interact_with_llm as llm_router
from a11.stores import sqlite_chunk_store
from PIL import Image
from pydantic import BaseModel, Field

from agent import types
from agent.records import repository
from agent import state as episode_state
from agent.benchmarks import chains, metrics
from agent.state import BenchmarkEpisode, Episode

_ROWS: dict[str, tuple[tuple[int, int] | None, "EpisodeRow"]] = {}
"""Index rows of episodes no run is writing, keyed by the stamp of the record each reads."""

_UNREADABLE: dict[str, tuple[int, int]] = {}
"""The stamp of each episode record that failed to load, so a listing skips it until it changes."""

ROWS_PATH = episode_state.DATA_ROOT / "episode_rows.json"
"""`_ROWS` and `_UNREADABLE` as `SavedRows`, so a new process starts from what an earlier one
built."""

ROWS_VERSION = 11
"""Raised when `EpisodeStore._row` derives a row differently, which discards `ROWS_PATH`."""

_rows_loaded = False


def _stamp(path: Path) -> tuple[int, int] | None:
    """``path``'s modification time and size, or None when it is absent."""
    try:
        stat = path.stat()
    except OSError:
        return None
    return stat.st_mtime_ns, stat.st_size


def _run_state(
    episode_id: str, finished: bool
) -> Literal["running", "finished", "abrupted"]:
    """``finished``, ``running`` while a run holds the episode, else ``abrupted``."""
    if finished:
        return "finished"
    return "running" if repository.episodes.is_running(episode_id) else "abrupted"


def _goal_categories(state: episode_state.EpisodeState) -> str | None:
    """The goal category, or a chained episode's played subtasks' joined by ``' → '``."""
    subtasks = state.subtasks
    mission = state.mission
    missions = (
        [subtask.mission for subtask in subtasks if not subtask.unplayed]
        if subtasks else [mission] if mission else []
    )
    categories = [
        one.goal.category for one in missions if one.goal is not None
    ]
    return " → ".join(categories) if categories else None


def _reasoning(interaction: llm.Interaction) -> str:
    """The reasoning one interaction carries in its backend's own content.

    `a11.sdk.presentation` builds a thought block from a live stream, and a normalized
    interaction has no reasoning part, so a stored turn whose only content is reasoning draws
    as nothing. The text is in the record either way.
    """
    said: list[str] = []
    for block in presentation_blocks(interaction):
        if block.get("type") in ("thinking", "reasoning"):
            text = block.get("thinking") or block.get("text") or ""
            if isinstance(text, str) and text.strip():
                said.append(text.strip())
    return "\n\n".join(said)


#: The longest side, in pixels, of each conversation image `EpisodeStore.dashboard` sends. A
#: baseline's model reads several full frames a request, so the conversation outgrows a page
#: load; the recorded conversation keeps each image as the model read it.
DASHBOARD_IMAGE_SIDE = 256


def _dashboard_image(block: presentation.PresentationBlock) -> presentation.PresentationBlock:
    """``block``, an image re-encoded as a JPEG at most `DASHBOARD_IMAGE_SIDE` pixels long where
    that is smaller, any other block as it is."""
    if block.kind != presentation.BlockKind.IMAGE or not block.data:
        return block
    try:
        picture = Image.open(io.BytesIO(block.data)).convert("RGB")
    except Exception:  # noqa: BLE001 -- an undecodable image is sent as recorded
        return block
    picture.thumbnail((DASHBOARD_IMAGE_SIDE, DASHBOARD_IMAGE_SIDE))
    out = io.BytesIO()
    picture.save(out, format="JPEG", quality=80)
    if out.tell() >= len(block.data):
        return block
    return block.model_copy(update={"data": out.getvalue(), "mime_type": "image/jpeg"})


def presentation_blocks(interaction: llm.Interaction) -> list[dict]:
    """Native message blocks an interaction's content carries."""
    blocks: list[dict] = []
    for chunk in interaction.content:
        try:
            value = a11.from_chunk(chunk)
        except Exception:  # noqa: BLE001 -- unknown provider content draws nothing
            continue
        content = value.get("content") if isinstance(value, dict) else None
        if isinstance(content, list):
            blocks.extend(block for block in content if isinstance(block, dict))
    return blocks


def _with_reasoning(
    history: Sequence[llm.Interaction], turns: list[presentation.PresentationTurn]
) -> list[presentation.PresentationTurn]:
    """``turns``, each carrying the reasoning its own interaction recorded.

    Reasoning is drawn ahead of the turn it belongs to, and an interaction carrying nothing
    else becomes a turn of its own -- what a model that reasons before every call spends most
    of its turns on.
    """
    drawn = {
        interaction_id: turn for turn in turns for interaction_id in turn.interaction_ids
    }
    ordered: list[presentation.PresentationTurn] = []
    placed: set[int] = set()
    for interaction in history:
        thought = _reasoning(interaction)
        turn = drawn.get(interaction.id)
        results = _tool_results(interaction)
        if thought:
            block = presentation.PresentationBlock(
                kind=presentation.BlockKind.THOUGHT,
                interaction_id=interaction.id,
                role=interaction.role,
                text=thought,
            )
            if turn is not None:
                turn.blocks.insert(0, block)
            else:
                ordered.append(presentation.PresentationTurn(
                    role=interaction.role,
                    interaction_ids=[interaction.id],
                    blocks=[block],
                ))
        if turn is None and results:
            turn = presentation.PresentationTurn(
                role=interaction.role,
                interaction_ids=[interaction.id],
                blocks=[
                    presentation.PresentationBlock(
                        kind=presentation.BlockKind.TOOL_RESULT,
                        id=call_id,
                        interaction_id=interaction.id,
                        role=interaction.role,
                        text=text,
                    )
                    for call_id, text in results
                ],
            )
        if turn is not None and id(turn) not in placed:
            ordered.append(turn)
            placed.add(id(turn))
    ordered.extend(turn for turn in turns if id(turn) not in placed)
    return ordered


def _tool_results(interaction: llm.Interaction) -> list[tuple[str, str]]:
    """Tool results omitted by presentation, as ``(call id, text the model read)`` pairs.

    A result sits in nested provider content, or, as Codex records one call's result, in the
    text of a user interaction holding that call's outputs.
    """
    results = []
    for block in presentation_blocks(interaction):
        call_id = block.get("tool_use_id")
        if block.get("type") == "tool_result" and isinstance(call_id, str):
            results.append((call_id, llm.stringify_content(block.get("content"))))
            continue
        call_id = block.get("tool_call_id")
        if (
            block.get("role") == "tool"
            and isinstance(call_id, str)
            and isinstance(block.get("content"), str)
        ):
            results.append((call_id, block["content"]))
    if not results and _carries_results(interaction):
        text = presentation.plain_text(interaction)
        results = [(call_id, text) for call_id in interaction.action_outputs]
    return results


def _carries_results(interaction: llm.Interaction) -> bool:
    """Whether ``interaction`` is a user turn holding tool outputs, drawn as their results."""
    return interaction.role == llm.Role.USER and bool(interaction.action_outputs)


def _as_results(interaction: llm.Interaction) -> llm.Interaction:
    """``interaction``, its text emptied where it carries tool results beside that text.

    Presentation skips a carrier without text, and `_with_reasoning` draws its text as the
    results of the calls it answers instead of as a user turn.
    """
    if not _carries_results(interaction) or presentation.is_tool_result_carrier(interaction):
        return interaction
    return interaction.model_copy(
        update={"content": [a11.to_chunk({"role": "user", "content": ""})]},
    )


def _present(history: list[llm.Interaction]) -> list[presentation.PresentationTurn]:
    """``history`` as renderer-agnostic blocks, each tool run carrying its arguments."""
    for backend in {llm.interaction_backend(item) for item in history} - {None}:
        try:
            llm_router.load_provider(backend)
        except a11_status.StatusException:
            continue
    # A running turn is stored before its content arrives; it has nothing to present yet.
    presentable = [
        shown for shown in (
            _as_results(item) for item in history
            if item.content or item.action_calls or item.action_outputs
        ) if shown.content
    ]
    arguments = {
        part.id: part.arguments
        for item in presentable
        for part in llm.normalize_interaction(item).parts
        if part.type == llm.NormalizedContentType.TOOL_CALL and part.arguments
    }
    failed = {
        block["tool_use_id"]
        for item in history
        for block in presentation_blocks(item)
        if block.get("type") == "tool_result" and block.get("is_error") is True
        and isinstance(block.get("tool_use_id"), str)
    } | {
        call_id
        for item in history
        for call_id, status in presentation.tool_statuses(item).items()
        if not status.is_ok()
    }
    turns = _with_reasoning(history, presentation.present_conversation(presentable))
    for turn in turns:
        for block in turn.blocks:
            if block.kind == presentation.BlockKind.TOOL_RUN:
                block.tool_arguments = arguments.get(block.id)
            elif block.kind == presentation.BlockKind.TOOL_RESULT and block.id in failed:
                block.kind = presentation.BlockKind.ERROR
                block.status = _result_status(block.text)
    return turns


def _result_status(text: str) -> a11.Status:
    """The status a failed tool result's ``CODE: message`` text names, ``UNKNOWN`` otherwise.

    The message keeps the whole text, code prefix included, as the chat renders it.
    """
    name = text.partition(":")[0].strip()
    code = a11.StatusCode.__members__.get(name, a11.StatusCode.UNKNOWN)
    return a11.Status(code=code, message=text)


def _report_text(text: str) -> str:
    """The prose a tool output carries under ``report``, ``view`` or ``result``, else ``text``."""
    try:
        value = json.loads(text)
    except ValueError:
        return text
    if isinstance(value, dict):
        for name in ("report", "view", "result"):
            if isinstance(value.get(name), str):
                return value[name]
    return text


def default_root() -> Path:
    """Where the nodes live: ``$PACEDNAV_A11_ROOT``, or ``a11/`` under the data root.

    The data root is `agent.state.DATA_ROOT`, so ``$PACEDNAV_DATA_ROOT`` alone moves
    the nodes along with the episodes they are about.
    """
    override = os.environ.get("PACEDNAV_A11_ROOT", "")
    return Path(override).expanduser() if override else episode_state.DATA_ROOT / "a11"


def conversation_id(episode_id: str, run: str) -> str:
    """The conversation node one run of an episode files its interactions onto.

    `ConversationStore` keys a conversation by its first interaction's id, so the entry point
    stamps that id on its opening turn and every later interaction of the same run lands on the
    same node. A node name admits ``[a-zA-Z0-9-_#]``, so the separator is ``#``.

    ``run`` scopes the node to one play, which is what keeps a replayed episode's second run off
    the first one's node: the two are separate conversations, each carrying its own history and
    its own token usage.
    """
    return f"episode#{episode_id}#{run}"


def new_run_id() -> str:
    """A run token that sorts by when the run started: milliseconds since the epoch."""
    return str(int(time.time() * 1000))


def is_conversation_of(conversation: str, episode_id: str) -> bool:
    """Whether a conversation node belongs to this episode.

    An episode id carries no ``#``, so the boundary is unambiguous.
    """
    return conversation.startswith(f"episode#{episode_id}#")


class TokenUsage(BaseModel):
    """What the model itself charged, with the two sides kept apart.

    Input and output are priced differently by every provider, so a run's cost is two numbers
    rather than one. ``total`` is what the provider reported as a total where it reported one,
    which can exceed ``input + output``: a cache read lands there without appearing on either
    side.

    ``cached_input_tokens`` and ``cache_write_tokens`` are the parts of ``input_tokens`` a
    provider served from its cache and wrote to it. Both are already counted in
    ``input_tokens``, and each carries its own price: a cache read is a fraction of fresh
    input, a cache write a premium over it. ``reasoning_tokens`` is the part of
    ``output_tokens`` the model spent thinking, priced as output.

    ``output_missing_calls`` counts the provider calls whose output no reading reports: a
    Claude Code call that left no roll-up. Such a call adds its input and none of its output.
    """

    input_tokens: int | None = Field(default=None, exclude_if=lambda v: v is None)
    output_tokens: int | None = Field(default=None, exclude_if=lambda v: v is None)
    total_tokens: int | None = Field(default=None, exclude_if=lambda v: v is None)
    cached_input_tokens: int | None = Field(default=None, exclude_if=lambda v: v is None)
    cache_write_tokens: int | None = Field(default=None, exclude_if=lambda v: v is None)
    reasoning_tokens: int | None = Field(default=None, exclude_if=lambda v: v is None)
    output_missing_calls: int | None = Field(default=None, exclude_if=lambda v: v is None)

    @property
    def reported(self) -> bool:
        """Whether any provider reported anything at all."""
        return any(
            value is not None
            for value in (self.input_tokens, self.output_tokens, self.total_tokens)
        )


def total_usage_of(interactions: Sequence[llm.Interaction]) -> TokenUsage:
    """What a whole conversation was actually billed for, across every call a provider made.

    Every call is its own charge: a provider bills each call in full regardless of what an
    earlier call already sent, so every reading is summed. Missing usage remains unset.

    A finished Claude Code provider action reports twice: one ``message_usage`` per assistant
    message, taken as the message starts, and a closing roll-up carrying that call's totals,
    thinking included, in ``usage_metadata``. `_claude_code_usages` uses the roll-up for each
    call, and the messages' input alone for a call that has none.
    """
    usages: list[TokenUsage] = []
    for interaction in interactions:
        metadata = interaction.backend_specific_metadata or {}
        if metadata.get(llm.BACKEND_METADATA_KEY) == b"claude_code":
            continue
        if interaction.usage_metadata is not None:
            usages.append(_folded(interaction.usage_metadata))
    return sum_usage([*usages, *_claude_code_usages(interactions)])


def _claude_code_usages(interactions: Sequence[llm.Interaction]) -> list[TokenUsage]:
    """One usage reading per Claude Code provider call.

    Every round resumes its session in a call of its own. A roll-up covers its session since the
    session's previous roll-up, as A11 0.7.8 subtracts that roll-up's totals, and replaces the
    message readings since then. A roll-up A11 marks incomplete, one resuming a session no
    earlier roll-up measured, gives way to those readings. A call with no complete roll-up, an
    incomplete one or a call cancelled before its roll-up, reads its input from its message
    readings, one per message id, and counts one `TokenUsage.output_missing_calls`.
    """
    pending: dict[object, dict[object, TokenUsage]] = {}
    readings: list[TokenUsage] = []
    for interaction in interactions:
        metadata = interaction.backend_specific_metadata or {}
        if metadata.get(llm.BACKEND_METADATA_KEY) != b"claude_code":
            continue
        session = metadata.get("session_id")
        usage = interaction.usage_metadata
        if usage is not None:
            messages = pending.pop(session, {})
            if usage.complete or not messages:
                readings.append(_folded(usage))
            else:
                readings.append(_without_roll_up(messages))
        else:
            parsed = _claude_code_message_usage(metadata)
            if parsed is not None:
                pending.setdefault(session, {})[
                    metadata.get("message_id", interaction.id)
                ] = parsed
    readings.extend(_without_roll_up(messages) for messages in pending.values())
    return readings


def _without_roll_up(messages: dict[object, TokenUsage]) -> TokenUsage:
    """One Claude Code call read from its message readings alone: its input, no output, and
    one `TokenUsage.output_missing_calls`."""
    return sum_usage([*messages.values(), TokenUsage(output_missing_calls=1)])


#: The metadata key A11 stores a reading's raw provider counters under.
PROVIDER_USAGE = "provider_usage"


def _folded(usage: llm.UsageMetadata) -> TokenUsage:
    """One reading with its cache counters folded into the input side.

    Its ``input_tokens`` is the fresh part alone, the cache read and the cache write reported
    beside it. `TokenUsage.input_tokens` counts every token a call read, so the three are added.
    """
    return TokenUsage(
        input_tokens=sum(
            value or 0
            for value in (
                usage.input_tokens, usage.cached_input_tokens, usage.cache_write_tokens
            )
        ) or None,
        output_tokens=usage.output_tokens,
        total_tokens=usage.total_tokens,
        cached_input_tokens=usage.cached_input_tokens,
        cache_write_tokens=usage.cache_write_tokens,
        reasoning_tokens=usage.reasoning_tokens,
    )


def _claude_code_message_usage(metadata: dict[str, object]) -> TokenUsage | None:
    """Read one Claude Code interaction's ``message_usage`` input counters, if any.

    The CLI takes the reading as the message starts: its input and cache counters are the
    request's, and its ``output_tokens`` is the few tokens generated by then, without
    thinking, so the output side stays unset. Anthropic reports cache reads and writes apart
    from ``input_tokens``; they are folded in, so ``TokenUsage.input_tokens`` counts every
    token the request read, as for every provider, and also stay on their own fields.
    """
    raw = metadata.get("message_usage")
    if not raw:
        return None
    try:
        payload = json.loads(raw)
    except (ValueError, TypeError):
        return None
    if not isinstance(payload, dict):
        return None
    cache_read = payload.get("cache_read_input_tokens")
    cache_write = payload.get("cache_creation_input_tokens")
    combined_input = sum(
        value or 0 for value in (payload.get("input_tokens"), cache_read, cache_write)
    )
    return TokenUsage(
        input_tokens=combined_input or None,
        cached_input_tokens=cache_read,
        cache_write_tokens=cache_write,
    )


def sum_usage(usages: Sequence[llm.UsageMetadata | TokenUsage | None]) -> TokenUsage:
    """Sum reported counters, giving every reading a total where possible.

    A counter no reading reports stays unset. A reading with no total contributes its input
    and output sides to the total.
    """
    sides: dict[str, list[int]] = {name: [] for name in TokenUsage.model_fields}
    for usage in usages:
        if usage is None:
            continue
        for name in TokenUsage.model_fields:
            value = getattr(usage, name, None)
            if value is not None and name != "total_tokens":
                sides[name].append(value)
        total = usage.total_tokens
        if total is None and (
            usage.input_tokens is not None or usage.output_tokens is not None
        ):
            total = (usage.input_tokens or 0) + (usage.output_tokens or 0)
        if total is not None:
            sides["total_tokens"].append(total)
    return TokenUsage(**{name: sum(values) for name, values in sides.items() if values})


def calls_of(history: Sequence[llm.Interaction]) -> list[types.ToolCallRecord]:
    """Every model tool call in ``history`` whose request carries a time, in call order.

    A call with no recorded output keeps its request time as ``ended_at``.
    """
    history = list(history)
    created = {item.id: item.created_at_millis for item in history}
    calls: dict[str, types.ToolCallRecord] = {}
    for turn in _present(history):
        for block in turn.blocks:
            if block.kind == presentation.BlockKind.TOOL_RUN:
                started = created.get(block.interaction_id)
                if started is None:
                    continue
                reason = types.call_fields(block.tool_arguments).get("reason")
                calls[block.id] = types.ToolCallRecord(
                    id=block.id, name=block.tool_name,
                    reason=reason if isinstance(reason, str) else "",
                    started_at=started / 1000, ended_at=started / 1000,
                )
                continue
            call = calls.get(block.id)
            ended = created.get(block.interaction_id)
            if call is None or ended is None or block.kind not in {
                presentation.BlockKind.TOOL_RESULT, presentation.BlockKind.ERROR,
            }:
                continue
            call.failed = block.kind == presentation.BlockKind.ERROR
            call.result = (
                block.status.message if call.failed and block.status is not None
                else _report_text(block.text)
            )
            call.ended_at = ended / 1000
    return list(calls.values())


def episode_type(state: episode_state.EpisodeState) -> str:
    """The preset an episode's `EpisodeState.settings` names, or ``agent-graph`` for an
    episode no run has played yet."""
    return state.setting.method


def model_of(interactions: Sequence[llm.Interaction]) -> str | None:
    """The model reported by the latest interaction that names one."""
    return next(
        (interaction.model for interaction in reversed(interactions) if interaction.model), None
    )


def _elapsed_of(log: Sequence[episode_state.StepRecord]) -> float | None:
    """Wall clock from the first recorded call to the last, in seconds.

    The span counts the model's own thinking between calls, which is most of it. ``None`` for
    an episode of one call.
    """
    stamped = [entry.at for entry in log if entry.at]
    return stamped[-1] - stamped[0] if len(stamped) > 1 else None


def _benchmark_of(state: Episode) -> types.Benchmark | None:
    """The benchmark ``state``'s episode was drawn from, or None for a generated one."""
    played = state.benchmark_episode
    return played.benchmark if played is not None else None


class SubtaskScore(BaseModel):
    """One subtask of a chained episode, as the episode table and batch figures read it."""

    episode: int = Field(description="Position in the HM3D scene file's episode list.")
    instruction: str
    kind: Literal["object", "description", "image"] = Field(
        default="object", exclude_if=lambda v: v == "object",
        description="How the goal was given, `Subtask.task`.",
    )
    category: str | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="The goal category; None where the subtask bound no goal.",
    )
    sr: float | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Success within `chains.SUCCESS_DISTANCE_M` of a goal view point, the score the record stores.",
    )
    spl: float | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="SPL with success within `chains.SUCCESS_DISTANCE_M`.",
    )
    sr_1m: float | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Success within `chains.REPORTED_SUCCESS_DISTANCE_M` of a goal view point.",
    )
    spl_1m: float | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="SPL with success within `chains.REPORTED_SUCCESS_DISTANCE_M`.",
    )
    tl: float | None = Field(default=None, exclude_if=lambda v: v is None)
    skipped: Literal["other_floor", "unreachable"] | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Why the subtask was never played; it scores 0 in SR and SPL.",
    )
    actions: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Robot actions from its start to its stop, the stop included; None while open.",
    )
    rounds: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Model tool-call rounds from its start to its end, or to now while open.",
    )
    tool_calls: int | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="Tool calls the model requested in the subtask's own conversation.",
    )
    usage: TokenUsage | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="What the subtask's own conversation was billed, as `total_usage_of` reads it.",
    )


def subtask_score(
    state: episode_state.EpisodeState,
    subtask: episode_state.Subtask,
    interactions: Sequence[llm.Interaction],
) -> SubtaskScore:
    """``subtask``'s scores, and what it spent between its start and end counters.

    Rounds and robot actions read the counters. Tool calls and tokens read the slice of the
    play's conversation the counters' ``interactions`` bound; a subtask whose start marks none
    reports neither.
    """
    start, end = subtask.start, subtask.end
    navigation = subtask.navigation_metrics
    rounds = state.model_tool_call_rounds or 0
    rescored = (
        chains.scored_within(
            state, subtask, navigation.goal_distance_m, navigation.shortest_path_m,
            navigation.tl, chains.REPORTED_SUCCESS_DISTANCE_M,
        )
        if navigation and start and end and navigation.goal_distance_m is not None
        else (navigation.sr, navigation.spl) if navigation
        else (None, None)
    )
    own = (
        interactions[start.interactions:end.interactions if end is not None else None]
        if start is not None and start.interactions is not None
        else None
    )
    return SubtaskScore(
        episode=subtask.episode,
        instruction=subtask.mission.instruction,
        kind=subtask.task,
        category=subtask.mission.goal.category if subtask.mission.goal else None,
        sr=navigation.sr if navigation else None,
        spl=navigation.spl if navigation else None,
        sr_1m=rescored[0],
        spl_1m=rescored[1],
        tl=navigation.tl if navigation else None,
        skipped=subtask.skipped,
        actions=end.actions - start.actions + 1 if start and end else None,
        rounds=(end.rounds if end else rounds) - start.rounds if start else None,
        tool_calls=(
            sum(len(interaction.action_calls) for interaction in own)
            if own is not None else None
        ),
        usage=(
            total_usage_of(own) if own is not None else None
        ),
    )


class EpisodeRow(BaseModel):
    """One line of the episode list."""

    episode_id: str
    dataset: str
    house: str
    type: types.MethodType = Field(
        description="The environment and model-input contract used for this run."
    )
    name: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description="The name the run reads as, `AgentSettings.name`.",
    )
    model: str | None = Field(
        default=None,
        description="The model reported by the latest interaction that names one.",
        exclude_if=lambda v: v is None,
    )
    seed: int = Field(description="Seed that chose this episode's reveal order and spawn.")
    tag: str | None = Field(
        default=None,
        description="Batch identifier stored when this episode opened.",
        exclude_if=lambda v: v is None,
    )
    batch_seed: int | None = Field(
        default=None,
        description="Global seed that composed the tagged batch.",
        exclude_if=lambda v: v is None,
    )
    difficulty: Literal[
        "same_room", "next_room", "distant_room", "different_room"
    ] | None = Field(
        default=None,
        description="Generated target class within the batch.",
        exclude_if=lambda v: v is None,
    )
    steps: int = Field(
        description=(
            "Robot actions for a live episode, the stop included once finished;"
            " gameplay steps for a graph episode."
        )
    )
    tool_calls: int = Field(
        description=(
            "Tool calls requested by the model in its latest run, including refused and"
            " read-only calls."
        )
    )
    rounds: int = Field(
        description="Model tool-call rounds the run's controller loop played."
    )
    finished: bool = Field(description="The saved state records a successful finish.")
    run_state: Literal["running", "finished", "abrupted"] = Field(
        description=(
            "Running while the saved status is active, finished after `finish`, "
            "or abrupted when inactive without `finish`."
        )
    )
    evaluation_outcome: Literal["completed", "model_failed", "invalid"] = Field(
        description=(
            "Completed and model-failed runs contribute to evaluation; invalid runs do not."
        )
    )
    code_commit: str | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description="The git commit the episode was opened on, `EpisodeState.code_commit`.",
    )
    max_tool_calls: int | None = Field(
        default=None,
        description="Model tool-call round budget recorded for this run.",
        exclude_if=lambda v: v is None,
    )
    persistent_conversation: bool = Field(
        default=False,
        description="Whether the model played in one conversation across rounds.",
        exclude_if=lambda v: not v,
    )
    instruction: str | None = Field(default=None, exclude_if=lambda v: v is None)
    goal: str | None = Field(
        default=None, exclude_if=lambda v: v is None,
        description=(
            "The goal category, or a chained episode's in play order joined by ' → ';"
            " None with no goal."
        ),
    )
    answer: list[str] = Field(
        default_factory=list,
        description="What `finish` named as satisfying the instruction, by category text.",
        exclude_if=lambda v: not v,
    )
    answered_step: int | None = Field(
        default=None,
        description="Steps spent when the answer was named.",
        exclude_if=lambda v: v is None,
    )
    updated_at: float = Field(
        default=0.0,
        description=(
            "When the record was last written, in seconds since the epoch. The listing is"
            " newest first by this."
        ),
    )
    elapsed_s: float | None = Field(
        default=None,
        description="Wall clock from the first turn's start to the last turn's end, in seconds.",
        exclude_if=lambda v: v is None,
    )
    input_tokens: int | None = Field(
        default=None,
        description="Input tokens the model reported, summed over the episode's interactions.",
        exclude_if=lambda v: v is None,
    )
    output_tokens: int | None = Field(
        default=None,
        description="Output tokens it reported, which every provider prices differently.",
        exclude_if=lambda v: v is None,
    )
    cached_input_tokens: int | None = Field(
        default=None,
        description=(
            "The part of ``input_tokens`` served from the provider's cache, priced at a"
            " fraction of fresh input. Unset where the provider reports no cache counters."
        ),
        exclude_if=lambda v: v is None,
    )
    cache_write_tokens: int | None = Field(
        default=None,
        description=(
            "The part of ``input_tokens`` written to the provider's cache, priced above fresh"
            " input. Unset where the provider reports no cache counters."
        ),
        exclude_if=lambda v: v is None,
    )
    reasoning_tokens: int | None = Field(
        default=None,
        description=(
            "The part of ``output_tokens`` the model spent thinking. Unset where the provider"
            " reports no reasoning counter."
        ),
        exclude_if=lambda v: v is None,
    )
    output_missing_calls: int | None = Field(
        default=None,
        description=(
            "Provider calls whose output no reading reports, which ``output_tokens`` leaves"
            " out: a Claude Code call that left no roll-up."
        ),
        exclude_if=lambda v: v is None,
    )
    total_tokens: int | None = Field(
        default=None,
        description=(
            "The total it reported, or the two sides added where it reported no total. A cache"
            " read can put it above their sum."
        ),
        exclude_if=lambda v: v is None,
    )
    sr: float | None = Field(
        default=None,
        description="Success at any acceptable target.",
        exclude_if=lambda v: v is None,
    )
    spl: float | None = Field(
        default=None,
        description="SPL using the closest acceptable target as the optimal-path reference.",
        exclude_if=lambda v: v is None,
    )
    ndtw: float | None = Field(
        default=None,
        description="nDTW against the route to the closest acceptable target.",
        exclude_if=lambda v: v is None,
    )
    tl: float | None = Field(
        default=None,
        description="Total live navigation length in metres.",
        exclude_if=lambda v: v is None,
    )
    perception: types.PerceptionName = Field(
        default="detector",
        description="Where the episode's objects came from; see `LiveState.perception`.",
        exclude_if=lambda v: v == "detector",
    )
    camera_rig: types.CameraRigName = Field(
        default="habitat",
        description="The camera a live episode was played with; see `LiveState.camera_rig`.",
        exclude_if=lambda v: v == "habitat",
    )
    off_benchmark_rig: bool = Field(
        default=False,
        description=(
            "Whether a benchmark episode was played with a camera other than"
            " `EpisodeState.benchmark_camera_rig`, the benchmark's own."
        ),
        exclude_if=lambda v: not v,
    )
    benchmark: types.Benchmark | None = Field(
        default=None,
        description="The benchmark the episode was drawn from; None for a generated episode.",
        exclude_if=lambda v: v is None,
    )
    benchmark_episode: BenchmarkEpisode | None = Field(
        default=None,
        description="The benchmark episode the record plays; ``sr`` and ``spl`` average its tasks.",
        exclude_if=lambda v: v is None,
    )
    subtasks: list[SubtaskScore] = Field(
        default_factory=list,
        description="A chained episode's subtasks in play order, closed ones scored.",
        exclude_if=lambda v: not v,
    )


def episode_key(row: EpisodeRow) -> str:
    """Which benchmark episode ``row`` plays, the same for every method and seed: its house
    and its benchmark episode, or its spawn seed and instruction where it plays none."""
    if row.benchmark_episode is not None:
        played = row.benchmark_episode.model_dump_json()
    else:
        played = json.dumps([row.seed, row.instruction])
    return json.dumps([row.dataset, row.house, played])


class SavedRow(BaseModel):
    """One `_ROWS` entry: the record stamps a row was built from, and the row."""

    key: tuple[int, int] | None
    row: EpisodeRow


class SavedRows(BaseModel):
    """The contents of `ROWS_PATH`."""

    version: int
    rows: dict[str, SavedRow]
    unreadable: dict[str, tuple[int, int]] = Field(default_factory=dict)


def _load_rows() -> None:
    """Fill `_ROWS` and `_UNREADABLE` from `ROWS_PATH` once per process; an unreadable or older
    file adds none.

    Entries are validated one at a time, so a row this code no longer reads (a method id that
    has since changed, say) drops alone and is rebuilt from its record, rather than discarding
    the file and re-reading every record on the next listing.
    """
    global _rows_loaded
    if _rows_loaded:
        return
    _rows_loaded = True
    try:
        saved = json.loads(ROWS_PATH.read_text())
    except (OSError, ValueError):
        return
    if not isinstance(saved, dict) or saved.get("version") != ROWS_VERSION:
        return
    for episode_id, entry in (saved.get("rows") or {}).items():
        try:
            kept = SavedRow.model_validate_json(json.dumps(entry))
        except ValueError:
            continue
        _ROWS.setdefault(episode_id, (kept.key, kept.row))
    for episode_id, key in (saved.get("unreadable") or {}).items():
        if isinstance(key, list) and len(key) == 2 and all(isinstance(v, int) for v in key):
            _UNREADABLE.setdefault(episode_id, (key[0], key[1]))


def _save_rows() -> None:
    saved = SavedRows(
        version=ROWS_VERSION,
        rows={episode_id: SavedRow(key=key, row=row) for episode_id, (key, row) in _ROWS.items()},
        unreadable=_UNREADABLE,
    )
    episode_state.write_atomic(ROWS_PATH, saved.model_dump_json())


class Dashboard(BaseModel):
    """One complete episode in the form a frontend draws.

    ``conversation`` is empty for an episode played without a model.
    """

    episode: Episode
    conversation: list[presentation.PresentationTurn] = Field(default_factory=list)
    marks: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Interaction id to what `agent.actions.turn.marks` names it: ``compaction``,"
            " ``task_note``, ``summary``, ``task`` or ``round``. Empty where the dashboard was read without it."
        ),
    )


class EpisodeStore:
    """Durable nodes for every episode under one root.

    One factory per root, so every node opened here shares the root's database, connection
    set and worker pool.
    """

    def __init__(self, root: Path | str | None = None) -> None:
        self.root = Path(root or default_root()).expanduser()
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            self.conversations = conversations.ConversationStore(self.root / "conversations")
        except Exception as exc:
            raise a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION,
                message=f"cannot open the episode store at {self.root}: {exc}",
            ).to_exception() from exc
        #: Per conversation node, the fragments `accounted` has read and its interactions by
        #: id without their content.
        self._accounted: dict[str, tuple[int, dict[str, llm.Interaction]]] = {}
    # ── the model conversation ──────────────────────────────────────────────

    async def record_conversation(self, episode_id: str, interactions: Sequence[llm.Interaction]) -> str | None:
        """Append this run's new interactions. Replaying the whole history adds only
        what is new, by interaction id.

        The opening interaction names the run's own node, so which run this is comes from the
        interactions themselves rather than from a second argument.
        """
        if not interactions:
            return None
        if not is_conversation_of(interactions[0].id, episode_id):
            raise a11.Status(
                code=a11.StatusCode.INVALID_ARGUMENT,
                message=(
                    f"the first interaction of {episode_id!r} must be identified"
                    f" {conversation_id(episode_id, '<run>')!r}, not {interactions[0].id!r}"
                ),
            ).to_exception()
        try:
            return await self.conversations.record(list(interactions))
        except Exception as exc:
            raise a11.Status(
                code=a11.StatusCode.UNAVAILABLE,
                message=f"cannot record the conversation for {episode_id!r}: {exc}",
            ).to_exception() from exc

    async def runs(self, episode_id: str) -> list[str]:
        """This episode's conversation nodes, newest run first."""
        listed = await self.conversations.list()
        return [row["id"] for row in listed if is_conversation_of(row["id"], episode_id)]

    async def conversation(self, episode_id: str, run: str | None = None) -> list[llm.Interaction]:
        """Every interaction of one run's conversation, in order.

        The newest run answers by default, so a replayed episode reads as the play that just
        happened rather than as every play concatenated. ``run`` names an earlier node from
        `runs`. An episode with no conversation answers empty.
        """
        node = run if run is not None else next(iter(await self.runs(episode_id)), None)
        if node is None:
            return []
        try:
            return await self.conversations.read(node)
        except Exception as exc:
            raise a11.Status(
                code=a11.StatusCode.UNAVAILABLE,
                message=f"cannot read the conversation for {episode_id!r}: {exc}",
            ).to_exception() from exc

    async def accounted(self, episode_id: str) -> list[llm.Interaction]:
        """The newest run's interactions as `conversation` reads them, each without its
        content, system instructions, action configs, inputs or outputs.

        Only the fragments appended since the previous call are decoded, so a running
        conversation's row reads its growth alone. Model, usage and action calls remain.
        """
        node = next(iter(await self.runs(episode_id)), None)
        if node is None:
            return []
        read, held = self._accounted.get(node, (0, {}))
        store = sqlite_chunk_store.SQLiteChunkStore(
            node, str(self.conversations.root / "conversations")
        )
        size = await store.size()
        registry = get_global_serialization_registry()
        for seq in range(read, size):
            chunk = (await store.get(seq)).get_chunk()
            if chunk is None or chunk.is_null():
                continue
            try:
                interaction = registry.from_chunk(chunk, "", llm.Interaction)
            except Exception:  # noqa: BLE001
                continue
            held[interaction.id] = interaction.model_copy(update={
                "content": [], "system_instructions": [], "action_configs": {},
                "action_inputs": {}, "action_outputs": {},
            })
        self._accounted[node] = (size, held)
        return list(held.values())

    async def presentation_turns(self, episode_id: str) -> list[presentation.PresentationTurn]:
        """The model exchanges as renderer-agnostic blocks."""
        return _present(await self.conversation(episode_id))

    async def tool_calls(self, episode_id: str) -> list[types.ToolCallRecord]:
        """Every model tool call of the newest run whose request carries a time, `calls_of`."""
        return calls_of(await self.conversation(episode_id))

    # ── the whole thing ─────────────────────────────────────────────────────

    async def dashboard(
        self, episode_id: str, history: Sequence[llm.Interaction] | None = None,
    ) -> Dashboard:
        """One episode's record, view, steps and conversation, ready to serialise.

        ``history`` is the `conversation` the caller already read; absent, it is read here.
        """
        try:
            episode = episode_state.load_episode(episode_id)
        except Exception as exc:
            raise a11.Status(
                code=a11.StatusCode.NOT_FOUND, message=f"no episode {episode_id!r}: {exc}"
            ).to_exception() from exc
        turns = _present(
            list(await self.conversation(episode_id) if history is None else history)
        )
        for turn in turns:
            turn.blocks = [_dashboard_image(block) for block in turn.blocks]
        return Dashboard(episode=episode, conversation=turns)

    async def list_episodes(self) -> list[EpisodeRow]:
        """Saved episodes, newest record first.

        An unreadable state is skipped, and is not read again until its record changes. Each
        row includes its model usage. A row whose records are unchanged since an earlier process
        built it comes from `ROWS_PATH`; a row whose conversation could not be read is rebuilt on
        the next listing.
        """
        _load_rows()
        built = False
        rows: list[EpisodeRow] = []
        for episode_id in episode_state.list_episodes():
            key = _stamp(episode_state.episode_dir(episode_id) / "dashboard" / "state.json")
            if key is not None and _UNREADABLE.get(episode_id) == key:
                continue
            hit = _ROWS.get(episode_id)
            if hit is not None and hit[0] == key:
                row = hit[1]
                if not row.finished:
                    row = row.model_copy(
                        update={"run_state": _run_state(episode_id, row.finished)}
                    )
            else:
                built_row = await self._row(episode_id, key)
                if built_row is None:
                    if key is not None:
                        _UNREADABLE[episode_id] = key
                        built = True
                    continue
                row, accounted = built_row
                if accounted and key is not None and row.run_state != "running":
                    _ROWS[episode_id] = (key, row)
                    built = True
            rows.append(row)
        # Newest first: the record's own mtime, since an episode carries no start time and an
        # id minted before the timestamped form sorts by nothing useful.
        rows.sort(key=lambda row: row.updated_at, reverse=True)
        if built:
            _save_rows()
        return rows

    async def _row(
        self, episode_id: str, stamp: tuple[int, int] | None,
    ) -> tuple[EpisodeRow, bool] | None:
        """One episode's index row from the record stamped ``stamp``, and whether its
        conversation was read; None where its state is unreadable."""
        try:
            state = episode_state.load_episode_state(episode_id)
        except Exception:  # noqa: BLE001
            return None
        mission = state.mission
        navigation = state.navigation_metrics
        elapsed = _elapsed_of(state.graph.log)
        try:
            interactions = await self.accounted(episode_id)
            model = model_of(interactions)
            usage = total_usage_of(interactions)
            tool_calls = sum(len(interaction.action_calls) for interaction in interactions)
            accounted = True
        except Exception:  # noqa: BLE001
            accounted = False
            interactions = []
            model = None
            usage = TokenUsage()
            tool_calls = 0
        row = EpisodeRow(
            episode_id=episode_id,
            dataset=state.dataset,
            house=state.house,
            type=episode_type(state),
            name=state.settings.name if state.settings else "",
            model=model,
            seed=state.seed,
            tag=state.tag,
            batch_seed=state.batch_seed,
            difficulty=state.difficulty,
            steps=metrics.steps(state),
            tool_calls=tool_calls,
            rounds=state.model_tool_call_rounds or 0,
            finished=state.finished,
            run_state=_run_state(episode_id, state.finished),
            evaluation_outcome=(
                "completed" if state.finished
                else state.evaluation_outcome or "invalid"
            ),
            code_commit=state.code_commit,
            max_tool_calls=state.max_tool_calls,
            persistent_conversation=state.persistent_conversation,
            # A chained episode reads, and is keyed, as its tasks in play order.
            instruction=(
                state.instruction
                if state.benchmark_episode is not None
                else mission.instruction if mission else None
            ),
            goal=_goal_categories(state),
            answer=[one.label for one in mission.answer] if mission else [],
            answered_step=mission.answered_step if mission else None,
            updated_at=stamp[0] / 1e9 if stamp else 0.0,
            elapsed_s=elapsed,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            total_tokens=usage.total_tokens,
            cached_input_tokens=usage.cached_input_tokens,
            cache_write_tokens=usage.cache_write_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            output_missing_calls=usage.output_missing_calls,
            sr=navigation.sr if navigation else None,
            spl=navigation.spl if navigation else None,
            ndtw=navigation.ndtw if navigation else None,
            tl=(
                navigation.tl
                if navigation
                else state.graph.metres
            ),
            perception=state.live.perception,
            camera_rig=state.live.camera_rig,
            off_benchmark_rig=state.benchmark_camera_rig not in (None, state.live.camera_rig),
            benchmark=_benchmark_of(state),
            benchmark_episode=state.benchmark_episode,
            subtasks=[
                subtask_score(state, subtask, interactions)
                for subtask in state.subtasks
            ],
        )
        return row, accounted

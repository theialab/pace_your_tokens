'use client';

/**
 * Draw recorded model actions through the selected replay position, grouped by the model
 * tool-call round that made them, the newest round first. Each round opens with the round
 * turn it answered, then its calls, and the scrubbed round scrolls into view. A runner's own
 * call, such as the opening look, which no model call made, shows as a card of its round too.
 * The task note a closing `finish` led to shows as a `note` card after that round's calls,
 * and counts as an action of that round.
 */

import {useEffect, useRef, useState} from 'react';

import {RoundTurnBody, carriesMap, roundTurnText, useRoundMaps} from '@/components/RoundTurn';
import {CARD_TOOLS, FRAME_TOOLS, ToolCardBody, useCallFrames} from '@/components/ToolCard';
import {actionRequest, actionRequestSummary} from '@/lib/action-card';
import {
    BlockKind,
    type PresentationBlock,
    type PresentationTurn,
    type ReplayStep,
    type Subtask,
    type TurnMark,
} from '@/lib/a11/types';
import {roundOfStep, type Rounds} from '@/lib/replay';

interface RecordedAction {
    id: string;
    name: string;
    arguments: Record<string, unknown> | null;
    result: PresentationBlock | null;
    step: number;
    /** The model tool-call round the call ran in; 0 where the replay has no rounds. */
    round: number;
    mutating: boolean;
}

const SHOWN = new Set(['recall', 'path', 'move', 'reveal', 'label', 'note', 'detect', 'finish', 'step', 'stop']);

export function ReplayActionLog({
    episodeId,
    turns,
    through,
    calls,
    rounds,
    steps,
    records,
    marks = {},
    subtasks = [],
}: {
    /** The episode replayed, whose conversation a `reveal` card reads its frames from. */
    episodeId: string;
    turns: PresentationTurn[];
    /** The last replay step shown, the scrubbed round's last where `rounds` is given. */
    through: number;
    /** Each tool call id mapped to its replay step, from `callSteps`. */
    calls: ReadonlyMap<string, number>;
    /** The replay's rounds, from `replayRounds`; null lists the calls ungrouped. */
    rounds: Rounds | null;
    /** The replay's steps, whose captures name the camera frame a round turn carried; null
        where the round turns carried none. */
    steps: readonly ReplayStep[] | null;
    /** Every replay step, whose steps no model call made show as runner cards. */
    records: readonly ReplayStep[];
    /** What `agent.actions.turn.marks` names each interaction, which finds the task note turns;
        none shows no note card. */
    marks?: Readonly<Record<string, TurnMark>>;
    /** The episode's subtasks, whose closed ones carry the full stored task note. */
    subtasks?: readonly Subtask[];
}) {
    const actions = loggedActions(turns, through, calls, rounds, records);
    const notes = rounds === null ? new Map<number, TaskNote>()
        : taskNotes(turns, marks, subtasks, rounds, actions);
    const maps = useRoundMaps(episodeId);
    const [open, setOpen] = useState<Record<string, boolean>>({});
    const newest = useRef<HTMLLIElement | null>(null);
    const last = rounds === null ? 0 : roundOfStep(rounds, through);
    useEffect(() => {
        newest.current?.scrollIntoView({block: 'nearest'});
    }, [last]);
    if (rounds === null) {
        if (actions.length === 0) {
            return <p className="text-muted">no recorded actions through this step.</p>;
        }
        return (
            <ActionCards
                episodeId={episodeId}
                actions={[...actions].reverse()}
                latest={(_action, index) => index === 0}
                open={open}
                setOpen={setOpen}
            />
        );
    }
    const mapOf = mapIndices(rounds);
    const groups = Array.from({length: last + 1}, (_, back) => last - back)
        .map((round) => ({
            round,
            asked: rounds.asked.get(round),
            actions: actions.filter((action) => action.round === round),
        }))
        .filter((group) => group.asked !== undefined || group.actions.length > 0);
    if (groups.length === 0) {
        return <p className="text-muted">no recorded actions through this step.</p>;
    }
    return (
        <ol className="space-y-3">
            {groups.map((group, index) => {
                const key = `turn:${group.round}`;
                const expanded = open[key] ?? group.round === last;
                const asked = group.asked;
                const mapAt = mapOf.get(group.round);
                return (
                    <li
                        key={group.round}
                        ref={index === 0 ? newest : undefined}
                        className="space-y-2"
                    >
                        <p className="ct tabular-nums">
                            {group.round === 0 ? 'opening' : `round ${group.round}`}
                            <span className="ml-1.5 text-dim">
                                {actionCount(group.actions, notes.has(group.round))}
                            </span>
                        </p>
                        {asked !== undefined ? (
                            <div className="overflow-hidden border border-rule bg-panel">
                                <button
                                    type="button"
                                    aria-expanded={expanded}
                                    onClick={() =>
                                        setOpen((current) => ({...current, [key]: !expanded}))}
                                    className={
                                        'flex w-full items-center gap-2 px-2.5 py-1.5 text-left' +
                                        (expanded ? ' border-b border-rule' : '')
                                    }
                                >
                                    <span className="text-dim">{expanded ? '▾' : '▸'}</span>
                                    <span className="font-mono text-[12px] text-muted">turn</span>
                                    <span className="min-w-0 flex-1 truncate text-tiny text-muted">
                                        {poseLine(asked)}
                                    </span>
                                </button>
                                {expanded ? (
                                    <RoundTurnBody
                                        episodeId={episodeId}
                                        turn={asked}
                                        map={mapAt === undefined ? undefined : maps?.[mapAt]}
                                        capture={steps === null
                                            ? null
                                            : captureBefore(steps, rounds, group.round)}
                                    />
                                ) : null}
                            </div>
                        ) : null}
                        <ActionCards
                            episodeId={episodeId}
                            actions={group.actions}
                            latest={(action) => action.round === last}
                            open={open}
                            setOpen={setOpen}
                        />
                        {notes.has(group.round) ? (
                            <NoteCard
                                note={notes.get(group.round)!}
                                expanded={open[`note:${group.round}`] ?? group.round === last}
                                toggle={() => setOpen((current) => ({
                                    ...current,
                                    [`note:${group.round}`]:
                                        !(current[`note:${group.round}`] ?? group.round === last),
                                }))}
                            />
                        ) : null}
                    </li>
                );
            })}
        </ol>
    );
}

interface TaskNote {
    /** The note's text: the stored task note where a subtask carries it, else the reply's. */
    text: string;
}

/**
 * The task note of each round whose `finish` closed a subtask, by round. The model's
 * reply `marks` names `task_note` follows the `finish` it answered; the stored task note of the
 * same position among the subtasks that carry one replaces its text, adding the object list.
 * A note shows once its `finish` is among `actions`, the calls shown through the replay.
 */
function taskNotes(
    turns: readonly PresentationTurn[],
    marks: Readonly<Record<string, TurnMark>>,
    subtasks: readonly Subtask[],
    rounds: Rounds,
    actions: readonly RecordedAction[],
): Map<number, TaskNote> {
    const shown = new Set(actions.map((action) => action.id));
    const stored = subtasks.flatMap((subtask) =>
        subtask.task_note ? [{text: subtask.task_note}] : []);
    const notes = new Map<number, TaskNote>();
    let finish: string | null = null;
    let seen = 0;
    for (const turn of turns) {
        const noted = turn.interaction_ids.some((id) => marks[id] === 'task_note');
        if (noted && turn.role !== 'user') {
            const kept = stored[seen];
            seen += 1;
            const round = finish === null ? undefined : rounds.ofCall.get(finish);
            if (finish !== null && round !== undefined && shown.has(finish)) {
                notes.set(round, kept ?? {text: roundTurnText(turn)});
            }
            continue;
        }
        if (noted) continue;
        for (const block of turn.blocks) {
            if (block.kind === BlockKind.TOOL_RUN && block.tool_name === 'finish') {
                finish = block.id;
            }
        }
    }
    return notes;
}

/** The task note as a `note` card of the tool style, which a `finish` led to. */
function NoteCard({note, expanded, toggle}: {
    note: TaskNote;
    expanded: boolean;
    toggle: () => void;
}) {
    const summary = note.text.split('\n')[0] ?? '';
    return (
        <ol className="space-y-2">
            <li className="tool" style={toolStyle('note')}>
                <button
                    type="button"
                    aria-expanded={expanded}
                    onClick={toggle}
                    className={
                        'flex w-full items-center gap-2 px-2.5 py-2 text-left' +
                        (expanded ? ' border-b border-rule' : '')
                    }
                >
                    <span className="tool-mark" />
                    <span className="text-[13px] font-semibold" style={{color: 'var(--c)'}}>note</span>
                    <span className="min-w-0 flex-1 truncate text-tiny text-muted" title={summary}>
                        {summary}
                    </span>
                </button>
                {expanded ? (
                    <div className="px-2.5 py-2 text-tiny">
                        <p className="whitespace-pre-wrap">{note.text}</p>
                    </div>
                ) : null}
            </li>
        </ol>
    );
}

/** Each round's index among the round turns carrying a map, which archived maps pair with. */
function mapIndices(rounds: Rounds): Map<number, number> {
    const out = new Map<number, number>();
    const ordered = [...rounds.asked.entries()].sort(([one], [other]) => one - other);
    for (const [round, turn] of ordered) {
        if (carriesMap(turn)) out.set(round, out.size);
    }
    return out;
}

/** The captures the rounds before `round` had taken, which its turn was built on. */
function captureBefore(steps: readonly ReplayStep[], rounds: Rounds, round: number): number {
    const end = rounds.ends[Math.max(round - 1, 0)] ?? 0;
    return steps.reduce(
        (most, step) => (step.step <= end ? Math.max(most, step.capture ?? 0) : most), 0,
    );
}

/** A round turn's pose line, or its first line where it has none. */
function poseLine(turn: PresentationTurn): string {
    const lines = roundTurnText(turn).split('\n');
    return lines.find((line) => line.startsWith('@')) ?? lines[0] ?? '';
}

function ActionCards({
    episodeId,
    actions,
    latest,
    open,
    setOpen,
}: {
    episodeId: string;
    actions: readonly RecordedAction[];
    /** Whether a card opens expanded before the reader toggles it. */
    latest: (action: RecordedAction, index: number) => boolean;
    open: Record<string, boolean>;
    setOpen: (update: (current: Record<string, boolean>) => Record<string, boolean>) => void;
}) {
    return (
        <ol className="space-y-2">
            {actions.flatMap((action, index) => {
                const parts = callParts(action);
                // A packaged call, `step`, reads as a card per tool it ran.
                if (parts !== null) {
                    return parts.map((part, at) => {
                        const key = `${action.id}:${at}`;
                        const expanded = open[key] ?? latest(action, index);
                        return (
                            <PartCard
                                key={key}
                                episodeId={episodeId}
                                action={action}
                                part={part}
                                first={at === 0}
                                expanded={expanded}
                                toggle={() => setOpen((current) => ({...current, [key]: !expanded}))}
                            />
                        );
                    });
                }
                const expanded = open[action.id] ?? latest(action, index);
                const summary = actionSummary(action);
                const failed = action.result?.kind === BlockKind.ERROR;
                return [
                    <li key={action.id} className="tool" style={toolStyle(action.name)}>
                        <button
                            type="button"
                            aria-expanded={expanded}
                            onClick={() => setOpen((current) => ({...current, [action.id]: !expanded}))}
                            className={
                                'flex w-full items-center gap-2 px-2.5 py-2 text-left' +
                                (expanded ? ' border-b border-rule' : '')
                            }
                        >
                            <span className="tool-mark" />
                            <span className="text-[13px] font-semibold" style={{color: 'var(--c)'}}>{action.name}</span>
                            <span className="min-w-0 flex-1 truncate text-tiny text-muted" title={summary}>
                                {summary}
                            </span>
                            {failed ? <span className="text-declined">× failed</span> : null}
                        </button>
                        {expanded ? <ActionBody episodeId={episodeId} action={action} /> : null}
                    </li>,
                ];
            })}
        </ol>
    );
}

/** How many actions ``actions`` ran: one per tool a packaged call ran, one per other call,
    and one for the task note where ``noted``. */
function actionCount(actions: readonly RecordedAction[], noted: boolean): string {
    const count = actions.reduce((sum, action) => sum + (callParts(action)?.length ?? 1), 0)
        + (noted ? 1 : 0);
    return `${count === 1 ? 'action' : 'actions'} ${count}`;
}

interface CallPart {
    tool: string;
    /** The fields the model sent the tool, as the tool's own request names them. */
    request: Record<string, unknown>;
    /** The tool's part of the report the model read. */
    result: string;
}

/**
 * A `step` call's tools, each with the fields the model sent it and its part of the report,
 * in the order `step` runs them and joins their reports; null for any other call, or where
 * the report does not split into those parts.
 */
function callParts(action: RecordedAction): CallPart[] | null {
    if (action.name !== 'step' || action.result?.kind === BlockKind.ERROR) return null;
    const request = actionRequest(action.arguments) ?? {};
    const sent = (name: string) => {
        const value = request[name];
        return Array.isArray(value) ? value.length > 0 : Boolean(value);
    };
    const tools: [string, Record<string, unknown>][] = [
        ['move', {to: request['to'], face: request['face'], notes: request['notes']}],
    ];
    if (sent('detect')) tools.unshift(['detect', {words: request['detect']}]);
    if (sent('path')) tools.push(['path', {to: request['path']}]);
    if (sent('recall')) tools.push(['recall', {of: request['recall']}]);
    if (sent('reveal')) tools.push(['reveal', {targets: request['reveal']}]);
    const reports = resultText(action.result).split('\n\n');
    if (reports.length < tools.length) return null;
    return tools.map(([tool, fields], at) => ({
        tool,
        request: fields,
        result: at === tools.length - 1 ? reports.slice(at).join('\n\n') : reports[at],
    }));
}

/**
 * One tool's part of a packaged call, as a card of its own named after the tool: the fields
 * the model sent it and its part of the report, the call's reason on its first card.
 */
function PartCard({episodeId, action, part, first, expanded, toggle}: {
    episodeId: string;
    action: RecordedAction;
    part: CallPart;
    first: boolean;
    expanded: boolean;
    toggle: () => void;
}) {
    const request = actionRequest(action.arguments);
    const reason = first && typeof request?.['reason'] === 'string' ? request['reason'] : '';
    const summary = actionRequestSummary(part.tool, part.request);
    const frames = useCallFrames(episodeId, action.id, expanded && part.tool === 'reveal');
    return (
        <li className="tool" style={toolStyle(part.tool)}>
            <button
                type="button"
                aria-expanded={expanded}
                onClick={toggle}
                className={'flex w-full items-center gap-2 px-2.5 py-2 text-left' + (expanded ? ' border-b border-rule' : '')}
            >
                <span className="tool-mark" />
                <span className="text-[13px] font-semibold" style={{color: 'var(--c)'}}>{part.tool}</span>
                <span className="min-w-0 flex-1 truncate text-tiny text-muted" title={summary}>
                    {summary}
                </span>
                <span className="shrink-0 font-mono text-micro text-dim">{action.name}</span>
            </button>
            {expanded ? (
                <div className="space-y-2 px-2.5 py-2 text-tiny">
                    {reason ? <p className="text-muted">{reason}</p> : null}
                    <ToolCardBody name={part.tool} request={part.request} result={part.result} frames={frames} />
                </div>
            ) : null}
        </li>
    );
}

/** The shown calls through `through`, with a task note each where `marks` names them. */
export function replayActionCount(
    turns: PresentationTurn[],
    through: number,
    calls: ReadonlyMap<string, number>,
    rounds: Rounds | null,
    records: readonly ReplayStep[],
    marks: Readonly<Record<string, TurnMark>> = {},
): number {
    const actions = loggedActions(turns, through, calls, rounds, records);
    const notes = rounds === null ? 0 : taskNotes(turns, marks, [], rounds, actions).size;
    return actions.length + notes;
}

/** The page's three tool kinds, by what a tool does: moving, reading the memory, looking. */
const TOOL_KIND: Record<string, string> = {
    move: 'var(--color-act-move)',
    finish: 'var(--color-act-move)',
    step: 'var(--color-act-move)',
    stop: 'var(--color-act-move)',
    reveal: 'var(--color-act-look)',
    detect: 'var(--color-act-look)',
    label: 'var(--color-act-identify)',
    recall: 'var(--color-act-identify)',
    path: 'var(--color-act-identify)',
    note: 'var(--color-act-identify)',
};

/** The colour of a tool's kind; a tool outside the three reads muted. */
export function toolColour(tool: string): string {
    return TOOL_KIND[tool] ?? 'var(--color-muted)';
}

/** The `--c` a tool's card and square read. */
function toolStyle(tool: string): React.CSSProperties {
    return {'--c': toolColour(tool)} as React.CSSProperties;
}

/**
 * The shown tools each of `length` positions ran, by position: a round's calls given `rounds`,
 * else a step's. A round whose `finish` led to a task note, which `marks` names, ends with
 * a `note`.
 */
export function positionTools(
    turns: PresentationTurn[],
    calls: ReadonlyMap<string, number>,
    rounds: Rounds | null,
    records: readonly ReplayStep[],
    length: number,
    marks: Readonly<Record<string, TurnMark>> = {},
): string[][] {
    const tools = Array.from({length}, (): string[] => []);
    const actions = loggedActions(turns, Number.MAX_SAFE_INTEGER, calls, rounds, records);
    for (const action of actions) {
        tools[rounds === null ? action.step : action.round]?.push(action.name);
    }
    if (rounds !== null) {
        for (const round of taskNotes(turns, marks, [], rounds, actions).keys()) {
            tools[round]?.push('note');
        }
    }
    return tools;
}

function ActionBody({episodeId, action}: {episodeId: string; action: RecordedAction}) {
    const request = actionRequest(action.arguments);
    const reason = typeof request?.['reason'] === 'string' ? request['reason'] : '';
    const fields = request === null
        ? []
        : Object.entries(request).filter(([name]) => name !== 'episode_id' && name !== 'reason');
    const result = resultText(action.result);
    const carded = CARD_TOOLS.has(action.name) && action.result?.kind !== BlockKind.ERROR;
    const frames = useCallFrames(
        episodeId, action.id, carded && FRAME_TOOLS.has(action.name),
    );
    if (carded) {
        return (
            <div className="space-y-2 px-2.5 py-2 text-tiny">
                {reason ? <p className="text-muted">{reason}</p> : null}
                <ToolCardBody name={action.name} request={request} result={result} frames={frames} />
            </div>
        );
    }
    return (
        <div className="space-y-2 px-2.5 py-2 text-tiny">
            {reason ? <p className="text-muted">{reason}</p> : null}
            {fields.length > 0 ? (
                <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
                    {fields.map(([name, value]) => (
                        <div key={name} className="contents">
                            <dt className="text-muted">{name.replaceAll('_', ' ')}</dt>
                            <dd className="min-w-0 break-words font-mono">{shortValue(value)}</dd>
                        </div>
                    ))}
                </dl>
            ) : null}
            {result ? (
                <pre className="max-h-64 overflow-auto whitespace-pre-wrap bg-ground/50 p-2 text-muted">
                    {result}
                </pre>
            ) : null}
        </div>
    );
}

/**
 * The model's shown tool calls through replay step `through`.
 *
 * Given `rounds`, a call is shown through the round of `through`, so a read-only call of a
 * later round, which ends on an earlier step, waits for its own round.
 */
function loggedActions(
    turns: PresentationTurn[],
    through: number,
    calls: ReadonlyMap<string, number>,
    rounds: Rounds | null = null,
    records: readonly ReplayStep[] = [],
): RecordedAction[] {
    const actions = [...recordedActions(turns, through, calls), ...runnerActions(records, through)]
        .sort((one, other) => one.step - other.step);
    if (rounds === null) return actions;
    const last = roundOfStep(rounds, through);
    for (const action of actions) {
        action.round = rounds.ofCall.get(action.id) ?? roundOfStep(rounds, action.step);
    }
    return actions.filter((action) => action.round <= last);
}

/**
 * Every shown tool call through replay step `through`.
 *
 * A call takes its step from `calls`. A replay without call ids counts a step per completed
 * movement instead, and an unmapped call in a mapped replay takes the step before it.
 */
function recordedActions(
    turns: PresentationTurn[], through: number, calls: ReadonlyMap<string, number>,
): RecordedAction[] {
    const actions: RecordedAction[] = [];
    const byId = new Map<string, RecordedAction>();
    let step = 0;
    let mapped = 0;
    for (const turn of turns) {
        for (const block of turn.blocks) {
            if (block.kind === BlockKind.TOOL_RUN) {
                mapped = calls.get(block.id) ?? mapped;
                if (!SHOWN.has(block.tool_name)) continue;
                const mutating = block.tool_name === 'move';
                const action = {
                    id: block.id || `${block.interaction_id}-${actions.length}`,
                    name: block.tool_name,
                    arguments: block.tool_arguments ?? null,
                    result: null,
                    step: calls.size > 0 ? mapped : mutating ? step + 1 : step,
                    round: 0,
                    mutating,
                };
                actions.push(action);
                byId.set(block.id, action);
                continue;
            }
            if (block.kind !== BlockKind.TOOL_RESULT && block.kind !== BlockKind.ERROR) continue;
            const action = byId.get(block.id) ?? [...actions].reverse().find((item) => item.result === null);
            if (action !== undefined) {
                action.result = block;
                if (action.mutating && block.kind !== BlockKind.ERROR) step += 1;
            }
        }
    }
    return actions.filter((action) => action.step <= through);
}

/** A card for each shown step through `through` that no model call made, from its record. */
function runnerActions(records: readonly ReplayStep[], through: number): RecordedAction[] {
    return records
        .filter((record) => !record.call_id && record.step <= through
            && record.action != null && SHOWN.has(record.action))
        .map((record) => ({
            id: `runner-${record.step}`,
            name: record.action ?? '',
            arguments: null,
            result: {
                kind: BlockKind.TOOL_RESULT, id: `runner-${record.step}`, text: record.result ?? '',
                tool_name: record.action ?? '', mime_type: 'text/plain', partial: false,
                interaction_id: '', role: 'tool',
            },
            step: record.step,
            round: 0,
            mutating: record.action === 'move',
        }));
}

function actionSummary(action: RecordedAction): string {
    const summary = actionRequestSummary(action.name, action.arguments);
    return summary || resultText(action.result).split('\n')[0] || '';
}

function resultText(block: PresentationBlock | null): string {
    if (block === null) return '';
    if (block.kind === BlockKind.ERROR) return block.status?.message ?? block.text;
    try {
        const value: unknown = JSON.parse(block.text);
        const object = objectValue(value);
        if (object !== null) {
            for (const name of ['report', 'view', 'result']) {
                if (typeof object[name] === 'string') return object[name];
            }
        }
    } catch {
        return block.text;
    }
    return block.text;
}

function shortValue(value: unknown): string {
    if (typeof value === 'string' || typeof value === 'number' || typeof value === 'boolean') {
        return String(value);
    }
    return JSON.stringify(value);
}

function objectValue(value: unknown): Record<string, unknown> | null {
    return typeof value === 'object' && value !== null && !Array.isArray(value)
        ? value as Record<string, unknown>
        : null;
}

'use client';

/**
 * Scrub an episode one `unit` at a time, as the supplementary page's Example draws its timeline:
 * a model tool-call round, or a step where no model call drove the episode.
 *
 * Above the track, the play box and each task's number over the run of positions it played; the
 * current task's number is the trail red, the others link blue, and a solved task's carries a
 * gold star once the scrubbed position has passed its end. The track holds one column per
 * position, a square for each tool call coloured by its kind, grey once past the scrubbed
 * position, the positions of one task grouped together; round 0, the episode start, has no
 * column unless a call ran in it, and the previous button or Home seeks to it. Under it, the position, the metres
 * walked, and the key. A click on a column or a number seeks to it; the arrow keys step. Autoplay
 * advances one position every `PLAY_INTERVAL_MS` and stops at the last one.
 *
 * `VideoButton` renders the replay on the backend and downloads it, showing the frames drawn and
 * the time left at the rate drawn so far; the page sets it in its topbar.
 */

import {useEffect, useLayoutEffect, useRef, useState} from 'react';

import {positionTools, toolColour} from '@/components/ReplayActionLog';
import type {PresentationTurn, ReplayStep, Subtask, TurnMark} from '@/lib/a11/types';
import {unplayed} from '@/lib/batch-summary';
import type {Rounds} from '@/lib/replay';
import type {RenderProgress, RenderedFile} from '@/lib/source';

type VideoRender = (onProgress: (progress: RenderProgress) => void) => Promise<RenderedFile>;

/** How long autoplay holds each position on screen. */
const PLAY_INTERVAL_MS = 900;

/** The page's largest square, and the gap between two tasks' runs. */
const MAX_SQUARE = 9;
const TASK_GAP = 6;

/** One position of the track: the tools its calls ran, and the subtask it played. */
export interface TimelineCell {
    tools: readonly string[];
    /** Index into the episode's subtasks; null on a single-task episode. */
    task: number | null;
}

/** A task the ticks name: its index into the subtasks, the goal its title reads, and whether
    it was solved. */
export interface TimelineTask {
    index: number;
    label: string;
    solved: boolean;
}

export function ReplayBar({
    position,
    length,
    unit,
    playing,
    onSeek,
    onPlaying,
    cells = [],
    tasks = [],
    walked = null,
}: {
    position: number;
    /** How many positions the track holds, the episode start included. */
    length: number;
    unit: 'round' | 'step';
    playing: boolean;
    onSeek: (position: number) => void;
    onPlaying: (playing: boolean) => void;
    /** Each position's tools and task, by position. */
    cells?: readonly TimelineCell[];
    /** The played tasks in play order, which numbers them from 1. */
    tasks?: readonly TimelineTask[];
    /** Metres walked through the scrubbed position; null hides the count. */
    walked?: number | null;
}) {
    useEffect(() => {
        if (!playing) return;
        if (position >= length - 1) {
            onPlaying(false);
            return;
        }
        const timer = setTimeout(() => onSeek(position + 1), PLAY_INTERVAL_MS);
        return () => clearTimeout(timer);
    }, [playing, position, length, onSeek, onPlaying]);

    // Round 0 is the episode start; with no call in it, it would be an empty grey square.
    const first = unit === 'round' && length > 1 && !cells[0]?.tools.length ? 1 : 0;
    const runs = taskRuns(cells, first, length);
    const numbers = new Map(tasks.map((task, order) => [task.index, order + 1]));
    const current = runs.findIndex((run) => position >= run.from && position < run.from + run.count);
    const named = new Set<number>();

    const track = useRef<HTMLDivElement | null>(null);
    const ticks = useRef<HTMLSpanElement | null>(null);
    const [fit, setFit] = useState({square: MAX_SQUARE, gap: 2});
    const [lefts, setLefts] = useState<readonly number[]>([]);
    const shape = runs.map((run) => run.count).join(',');
    useLayoutEffect(() => {
        const element = track.current;
        if (element === null) return;
        const measure = () => {
            const wanted = squareFor(element.clientWidth, length - first, runs.length);
            setFit((held) => held.square === wanted.square && held.gap === wanted.gap ? held : wanted);
            const origin = (ticks.current ?? element).getBoundingClientRect().left;
            const found = [...element.children].map((run) => run.getBoundingClientRect().left - origin);
            setLefts((held) => held.length === found.length && held.every((x, i) => x === found[i])
                ? held
                : found);
        };
        measure();
        const observer = new ResizeObserver(measure);
        observer.observe(element);
        return () => observer.disconnect();
        // `shape` stands for `runs`, rebuilt on every render.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [length, first, shape, fit.square, fit.gap]);

    const go = (at: number) => {
        onPlaying(false);
        onSeek(Math.max(0, Math.min(at, length - 1)));
    };
    const last = Math.max(length - 1, 0);
    const label = unit === 'round' ? 'Round' : 'Step';

    return (
        <div
            className="timeline-bar"
            style={{'--s': `${fit.square}px`, '--g': `${fit.gap}px`} as React.CSSProperties}
        >
            {tasks.length > 1 ? <div className="tl-cap">Select a search task</div> : null}
            <div className="tl-tasks">
                <button
                    type="button"
                    className="tl-box"
                    onClick={() => onPlaying(!playing)}
                    aria-label={playing ? 'pause' : 'play'}
                >
                    <Mark name={playing ? 'pause' : 'play'} />
                </button>
                {tasks.length > 1 ? (
                    <span className="tl-ticks" ref={ticks}>
                        {runs.map((run, at) => {
                            if (run.task === null || named.has(run.task)) return null;
                            named.add(run.task);
                            const number = numbers.get(run.task);
                            if (number === undefined) return null;
                            const now = at === current;
                            const ended = [...runs].reverse().find((other) => other.task === run.task) ?? run;
                            const solved = tasks[number - 1]?.solved
                                && position >= ended.from + ended.count - 1;
                            return (
                                <button
                                    key={run.task}
                                    type="button"
                                    className={'tl-tick' + (now ? ' now' : '')}
                                    style={{left: `${lefts[at] ?? 0}px`}}
                                    aria-current={now ? 'step' : undefined}
                                    aria-label={`task ${number}`}
                                    title={tasks[number - 1]?.label}
                                    onClick={() => go(run.from)}
                                >
                                    {number}
                                    {solved ? <span className="tl-star" aria-label="solved">&#9733;</span> : null}
                                </button>
                            );
                        })}
                    </span>
                ) : null}
            </div>
            <div className="tl-bar">
                <button
                    type="button"
                    className="tl-box"
                    disabled={position <= 0}
                    onClick={() => go(position - 1)}
                    aria-label={`previous ${unit}`}
                >
                    &lsaquo;
                </button>
                <div
                    ref={track}
                    className="tl-track"
                    role="slider"
                    tabIndex={0}
                    aria-label={unit}
                    aria-valuemin={0}
                    aria-valuemax={last}
                    aria-valuenow={position}
                    onKeyDown={(event) => {
                        const step = {ArrowLeft: -1, ArrowRight: 1, Home: -position, End: last - position}[
                            event.key
                        ];
                        if (step === undefined) return;
                        event.preventDefault();
                        go(position + step);
                    }}
                >
                    {runs.map((run) => (
                        <div
                            key={run.from}
                            className="tl-run"
                            title={run.task !== null && numbers.has(run.task)
                                ? `Task ${numbers.get(run.task)}: ${tasks[numbers.get(run.task)! - 1]?.label ?? ''}`
                                : undefined}
                        >
                            {Array.from({length: run.count}, (_, offset) => {
                                const at = run.from + offset;
                                const tools = cells[at]?.tools ?? [];
                                return (
                                    <span
                                        key={at}
                                        className={'tl-cell' + (at > position ? ' todo' : '')}
                                        onClick={() => go(at)}
                                    >
                                        {(tools.length ? tools : [null]).map((tool, index) => (
                                            <i
                                                key={index}
                                                style={{'--c': tool === null
                                                    ? 'var(--color-faintest)'
                                                    : toolColour(tool)} as React.CSSProperties}
                                            />
                                        ))}
                                    </span>
                                );
                            })}
                        </div>
                    ))}
                </div>
                <button
                    type="button"
                    className="tl-box"
                    disabled={position >= last}
                    onClick={() => go(position + 1)}
                    aria-label={`next ${unit}`}
                >
                    &rsaquo;
                </button>
            </div>
            <div className="tl-under">
                <span>{label} <b>{position}</b> of {last}</span>
                {walked !== null ? <span>{walked.toFixed(1)}&nbsp;m walked</span> : null}
            </div>
            <div className="tl-key">
                <span><i style={{'--c': 'var(--color-act-move)'} as React.CSSProperties} />Moving</span>
                <span><i style={{'--c': 'var(--color-act-identify)'} as React.CSSProperties} />Memory</span>
                <span><i style={{'--c': 'var(--color-act-look)'} as React.CSSProperties} />Perception</span>
            </div>
        </div>
    );
}

/** Each position's cell: the tools its calls ran and the subtask its last step played. */
export function timelineCells(
    turns: PresentationTurn[],
    calls: ReadonlyMap<string, number>,
    rounds: Rounds | null,
    steps: readonly ReplayStep[],
    positions: readonly number[],
    marks: Readonly<Record<string, TurnMark>> = {},
): TimelineCell[] {
    const tools = positionTools(turns, calls, rounds, steps, positions.length, marks);
    const byStep = new Map(steps.map((record) => [record.step, record]));
    return positions.map((step, at) => ({tools: tools[at], task: byStep.get(step)?.subtask ?? null}));
}

/** The played subtasks in play order, as the ticks name them. */
export function timelineTasks(subtasks: readonly Subtask[]): TimelineTask[] {
    return subtasks.flatMap((subtask, index) => unplayed(subtask)
        ? []
        : [{
            index,
            label: subtask.mission.goal?.category ?? subtask.mission.instruction,
            solved: subtask.navigation_metrics?.sr === 1,
        }]);
}

/** Metres walked along `trail`, over the floor. */
export function walkedMetres(trail: readonly number[][]): number {
    let total = 0;
    for (let at = 1; at < trail.length; at += 1) {
        total += Math.hypot(trail[at][0] - trail[at - 1][0], trail[at][2] - trail[at - 1][2]);
    }
    return total;
}

/** A run of consecutive positions that played one task. */
interface TaskRun {
    task: number | null;
    from: number;
    count: number;
}

/** `cells` from position `first` cut into runs of one task; a position with no task joins the
    run before it. */
function taskRuns(cells: readonly TimelineCell[], first: number, length: number): TaskRun[] {
    const runs: TaskRun[] = [];
    for (let at = first; at < length; at += 1) {
        const task = cells[at]?.task ?? null;
        const run = runs.at(-1);
        if (run !== undefined && (task === null || task === run.task || run.task === null)) {
            run.task ??= task;
            run.count += 1;
        } else {
            runs.push({task, from: at, count: 1});
        }
    }
    return runs;
}

/** The largest square, up to the page's, that fits `count` columns in `runs` runs into `width`. */
function squareFor(width: number, count: number, runs: number): {square: number; gap: number} {
    const room = (gap: number) => (width - (runs - 1) * TASK_GAP - (count - runs) * gap) / Math.max(count, 1);
    const gap = room(2) >= 3 ? 2 : 1;
    return {square: Math.max(1, Math.min(MAX_SQUARE, Math.floor(room(gap)))), gap};
}

/** Render the replay video and save it under its own name, reporting a failure in the title. */
export function VideoButton({render}: {render: VideoRender}) {
    const [busy, setBusy] = useState(false);
    const [status, setStatus] = useState('rendering…');
    const [failure, setFailure] = useState<string | null>(null);

    const run = async () => {
        setBusy(true);
        setStatus('rendering…');
        setFailure(null);
        const started = performance.now();
        try {
            const {name, bytes} = await render(({drawn, total}) => {
                setStatus(renderStatus(drawn, total, performance.now() - started));
            });
            const url = URL.createObjectURL(new Blob([new Uint8Array(bytes)], {type: 'video/mp4'}));
            const link = document.createElement('a');
            link.href = url;
            link.download = name;
            link.click();
            URL.revokeObjectURL(url);
        } catch (thrown: unknown) {
            setFailure(thrown instanceof Error ? thrown.message : String(thrown));
        } finally {
            setBusy(false);
        }
    };

    return (
        <button
            type="button"
            className="tb-btn tabular-nums"
            disabled={busy}
            onClick={() => void run()}
            title={failure ?? 'download the replay as an MP4: map and colour camera in real time'}
            style={failure ? {color: 'var(--color-declined)'} : undefined}
        >
            {busy ? status : '⤓ download MP4'}
        </button>
    );
}


/** `drawn/total` frames and the time left at the rate so far, or `encoding…` once all are drawn. */
function renderStatus(drawn: number, total: number, elapsedMs: number): string {
    if (drawn >= total) return 'encoding…';
    if (drawn === 0) return `0/${total}`;
    const left = Math.round((elapsedMs * (total - drawn)) / drawn / 1000);
    const clock = `${Math.floor(left / 60)}:${String(left % 60).padStart(2, '0')}`;
    return `${drawn}/${total}, ${clock} left`;
}


/** The page's hand-drawn play and pause marks. */
function Mark({name}: {name: 'play' | 'pause'}) {
    return (
        <svg viewBox="0 0 18 20" aria-hidden="true">
            {name === 'play' ? (
                <path className="hd" d="M3.4 2.6C3 6.5 3.3 12.2 3.6 17.3 7.4 15.3 11.6 12.4 15.4 10 11.8 7.6 7.4 4.9 3.4 2.6Z" />
            ) : (
                <path className="hd" fill="none" d="M5.2 4.3C5.4 8.1 5 11.9 5.3 15.7M12.8 4.2C13 8 12.7 12 12.9 15.8" />
            )}
        </svg>
    );
}

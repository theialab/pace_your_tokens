'use client';

/**
 * A chained episode's tasks as the supplementary page's Example draws its task card, one card per
 * subtask played on the start floor, the last first: the number, the goal in the serif, its kind
 * under it, then the description task's instruction or the goal picture. Only the subtasks begun
 * by the scrubbed step show, and the number of the one in play is the trail red. Once the
 * scrubbed step has reached a scored subtask's last step, its card carries whether it was solved,
 * its SPL and the colour frame that step held. A click seeks to its first step.
 */

import {useEffect, useState} from 'react';

import {dataUrl} from '@/components/SensorPane';
import {useClient} from '@/lib/a11/provider';
import type {Subtask} from '@/lib/a11/types';
import {unplayed} from '@/lib/batch-summary';
import {readFrames} from '@/lib/live/client';
import {loadGoalImage} from '@/lib/source';

/** How the page names a goal's kind. */
const KIND_LABELS = {object: 'category', description: 'description', image: 'image'};

export function GoalRow({
    episodeId,
    subtasks,
    current,
    step,
    firstSteps,
    lastSteps,
    lastCaptures,
    onSeek,
}: {
    episodeId: string;
    subtasks: readonly Subtask[];
    /** The subtask in play at the scrubbed step. */
    current: number | null;
    /** The scrubbed replay step. */
    step: number;
    /** Each subtask's first replay step, by index into `subtasks`. */
    firstSteps: ReadonlyMap<number, number>;
    /** Each subtask's last replay step; reaching it closes a scored subtask. */
    lastSteps: ReadonlyMap<number, number>;
    /** The capture each subtask's last step ended on, by index into `subtasks`. */
    lastCaptures: ReadonlyMap<number, number>;
    onSeek: (step: number) => void;
}) {
    const played = subtasks.flatMap((subtask, index) => unplayed(subtask) ? [] : [index]);
    const begun = played.filter((index, position) => current === null ? position === 0 : index <= current);
    return (
        <ol className="flex flex-col gap-4" aria-label="tasks">
            {begun.map((index, position) => ({index, position})).reverse().map(({index, position}) => {
                const subtask = subtasks[index];
                const closed = subtask.navigation_metrics != null
                    && step >= (lastSteps.get(index) ?? Infinity);
                return (
                    <li key={index}>
                        <TaskCard
                            episodeId={episodeId}
                            subtask={subtask}
                            index={index}
                            number={position + 1}
                            now={index === current}
                            closed={closed}
                            first={firstSteps.get(index)}
                            capture={closed ? lastCaptures.get(index) ?? 0 : 0}
                            onSeek={onSeek}
                        />
                    </li>
                );
            })}
        </ol>
    );
}

/** One task's card, as the page's Example draws it. */
function TaskCard({
    episodeId,
    subtask,
    index,
    number,
    now,
    closed,
    first,
    capture,
    onSeek,
}: {
    episodeId: string;
    subtask: Subtask;
    index: number;
    number: number;
    now: boolean;
    closed: boolean;
    first: number | undefined;
    /** The capture whose colour frame the card shows; 0 for none. */
    capture: number;
    onSeek: (step: number) => void;
}) {
    const kind = subtask.task ?? 'object';
    const score = closed ? subtask.navigation_metrics : null;
    const goal = useBytes(
        `${episodeId}/goal/${index}`,
        kind === 'image' && Boolean(subtask.goal_image),
        (client) => loadGoalImage(client, episodeId, index),
    );
    const finish = useBytes(
        `${episodeId}/frame/${capture}`,
        capture > 0,
        async (client) => client === null
            ? null
            : (await readFrames(client, episodeId, capture)).colour ?? null,
    );
    const category = subtask.mission.goal?.category ?? subtask.mission.instruction;
    return (
        <button
            type="button"
            disabled={first === undefined}
            onClick={() => first !== undefined && onSeek(first)}
            title={`${subtask.mission.instruction}${subtask.skipped ? ', actions ran out' : ''}`}
            className={'task-card' + (now ? ' now' : '')}
            aria-current={now ? 'step' : undefined}
        >
            <h3><span className="tn">{number}.</span> {category}</h3>
            <div className="kind">{KIND_LABELS[kind]}</div>
            {score ? (
                <p className={'badge tabular-nums' + (score.sr === 1 ? ' ok' : '')}>
                    {score.sr === 1 ? 'solved' : 'not solved'}, spl {(score.spl ?? 0).toFixed(2)}
                </p>
            ) : null}
            {kind === 'description' && subtask.mission.goal?.category ? (
                <p className="ask">{subtask.mission.instruction}</p>
            ) : null}
            {goal !== null ? (
                /* eslint-disable-next-line @next/next/no-img-element -- a data URI */
                <img src={dataUrl(goal)} alt={`the goal picture of task ${number}`} />
            ) : null}
            {finish !== null ? (
                /* eslint-disable-next-line @next/next/no-img-element -- a data URI */
                <img className="finish" src={dataUrl(finish)} alt={`where task ${number} finished`} />
            ) : null}
        </button>
    );
}

/** Bytes `load` answers for `key` while `wanted`; null while loading, missing or unwanted. */
function useBytes(
    key: string,
    wanted: boolean,
    load: (client: ReturnType<typeof useClient>['client']) => Promise<Uint8Array | null>,
): Uint8Array | null {
    const {client} = useClient();
    const [held, setHeld] = useState<{key: string; bytes: Uint8Array | null} | null>(null);
    useEffect(() => {
        if (!wanted) return;
        let live = true;
        load(client)
            .then((bytes) => {
                if (live) setHeld({key, bytes});
            })
            .catch(() => {
                if (live) setHeld({key, bytes: null});
            });
        return () => {
            live = false;
        };
        // `load` closes over `key`'s own inputs.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [client, key, wanted]);
    return wanted && held?.key === key ? held.bytes : null;
}

/** Each subtask's first step in `steps`, the subtask a replay step carries. */
export function subtaskFirstSteps(
    steps: readonly {step: number; subtask?: number | null}[],
): Map<number, number> {
    const first = new Map<number, number>();
    for (const step of steps) {
        if (step.subtask != null && !first.has(step.subtask)) first.set(step.subtask, step.step);
    }
    return first;
}

/** The capture each subtask's last step in `steps` ended on. */
export function subtaskLastCaptures(
    steps: readonly {subtask?: number | null; capture?: number | null}[],
): Map<number, number> {
    const last = new Map<number, number>();
    for (const step of steps) {
        if (step.subtask != null && (step.capture ?? 0) > 0) last.set(step.subtask, step.capture!);
    }
    return last;
}

/** Each subtask's last step in `steps`. */
export function subtaskLastSteps(
    steps: readonly {step: number; subtask?: number | null}[],
): Map<number, number> {
    const last = new Map<number, number>();
    for (const step of steps) {
        if (step.subtask != null) last.set(step.subtask, step.step);
    }
    return last;
}

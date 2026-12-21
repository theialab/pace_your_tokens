'use client';

/**
 * Draw one episode as a timeline over four columns: the task, the robot camera, the map, and
 * the tool calls.
 *
 * A chained episode's task column is `GoalRow`, a card per task begun so far, the last first.
 *
 * The columns scroll independently. The scrubber moves one model tool-call round at a time,
 * or one step where no model call drove the episode. The tool-calls column selects the actions
 * through the scrubbed round, each round opening with the turn it answered, or the model
 * conversation.
 *
 * `get_episode` returns the record, steps, and conversation. Mount reads the replay.
 *
 * `LivePanes` draws the camera and floorplan columns against one scrubber.
 *
 * `@/lib/source` supports both a running backend and baked page data.
 */

import Link from 'next/link';
import {useCallback, useEffect, useRef, useState} from 'react';

import {ConversationView} from '@/components/ConversationView';
import {LivePanes} from '@/components/LivePanes';
import {PaneStrip, type Pane as PaneButton} from '@/components/play/PaneStrip';
import {PlayShell} from '@/components/play/PlayShell';
import {ReplayBar, VideoButton, timelineCells, timelineTasks, walkedMetres} from '@/components/ReplayBar';
import {GoalRow, subtaskFirstSteps, subtaskLastCaptures, subtaskLastSteps} from '@/components/GoalRow';
import {ReplayActionLog, replayActionCount} from '@/components/ReplayActionLog';
import {useClient} from '@/lib/a11/provider';
import {ReplayTape, callSteps, replayRounds, roundOfStep, type ReplayFrame} from '@/lib/replay';
import {
    indexHref,
    isBaked,
    loadDashboard,
    loadReplay,
    loadReplayVideo,
} from '@/lib/source';
import type {Dashboard, Replay} from '@/lib/a11/types';
import {unplayed} from '@/lib/batch-summary';

type Pane = 'actions' | 'chat';

const NO_CALLS: ReadonlyMap<string, number> = new Map();

const PANES: PaneButton<Pane>[] = [
    {
        name: 'actions',
        label: '▤ actions',
        title: 'each round through the selected one: the turn it answered and its calls',
    },
    {name: 'chat', label: '❝ chat', title: 'the model conversation behind those actions'},
];


export function EpisodeView({episodeId}: {episodeId: string}) {
    const {client, error} = useClient();
    const ready = isBaked() || client !== null;
    const [dashboard, setDashboard] = useState<Dashboard | null>(null);
    const [failure, setFailure] = useState<string | null>(null);
    const [pane, setPane] = useState<Pane>('actions');
    const [replay, setReplay] = useState<Replay | null>(null);
    const [frame, setFrame] = useState<ReplayFrame | null>(null);
    const [playing, setPlaying] = useState(false);
    const tape = useRef<ReplayTape | null>(null);

    useEffect(() => {
        if (!ready) return;
        let live = true;
        loadDashboard(client, episodeId)
            .then((loaded) => {
                if (live) setDashboard(loaded);
            })
            .catch((thrown: unknown) => {
                if (live) setFailure(thrown instanceof Error ? thrown.message : String(thrown));
            });
        return () => {
            live = false;
        };
    }, [client, ready, episodeId]);

    useEffect(() => {
        if (!ready) return;
        let live = true;
        loadReplay(client, episodeId)
            .then((loaded) => {
                if (live) setReplay(loaded);
            })
            .catch((thrown: unknown) => {
                if (live) setFailure(thrown instanceof Error ? thrown.message : String(thrown));
            });
        return () => {
            live = false;
        };
    }, [client, ready, episodeId]);

    useEffect(() => {
        if (replay === null) return;
        tape.current = new ReplayTape(replay);
        setFrame(tape.current.seek(0));
    }, [replay]);

    const seekStep = useCallback((step: number) => {
        if (tape.current === null) return;
        setFrame(tape.current.seek(step));
    }, []);

    const problem = (isBaked() ? null : error) ?? failure;
    if (problem !== null) {
        return (
            <main className="paper mx-auto min-h-screen max-w-6xl px-6 py-8">
                <Back />
                <p
                    className="border border-declined/40 bg-panel px-3 py-2 text-declined"
                    role="alert"
                >
                    {problem}
                </p>
            </main>
        );
    }
    if (dashboard === null) {
        return (
            <main className="paper mx-auto min-h-screen max-w-6xl px-6 py-8">
                <Back />
                <p className="text-muted">loading {episodeId}...</p>
            </main>
        );
    }

    const {episode, conversation} = dashboard;
    const marks = dashboard.marks;
    const calls = replay === null ? NO_CALLS : callSteps(replay);
    const rounds = replay === null ? null : replayRounds(conversation, replay, marks);
    const unit = rounds === null ? 'step' : 'round';
    const positions = rounds?.ends ?? replay?.steps.map((step) => step.step) ?? [];
    const position = frame === null ? 0 : rounds === null ? frame.step : roundOfStep(rounds, frame.step);
    const seek = (wanted: number) => {
        const clamped = Math.max(0, Math.min(wanted, positions.length - 1));
        seekStep(positions[clamped] ?? 0);
    };
    const subtasks = episode.state.subtasks ?? [];
    const lastStep = frame !== null && replay !== null && frame.step === replay.steps.length - 1;
    const instruction = subtasks.length
        ? subtasks.filter((one) => !unplayed(one))
            .map((one) => one.mission.instruction).join(' → ')
        : episode.state.mission?.instruction;
    const goal = episode.state.mission?.goal?.category ?? instruction;
    return (
        <PlayShell
            title="Episode log"
            actions={client !== null && !isBaked() && replay !== null ? (
                <VideoButton render={(onProgress) => loadReplayVideo(client, episodeId, onProgress)} />
            ) : undefined}
            timeline={
                frame !== null && replay !== null ? (
                    <ReplayBar
                        cells={timelineCells(conversation, calls, rounds, replay.steps, positions, marks)}
                        tasks={timelineTasks(subtasks)}
                        walked={walkedMetres(frame.trail)}
                        position={position}
                        length={positions.length}
                        unit={unit}
                        playing={playing}
                        onSeek={seek}
                        onPlaying={setPlaying}
                    />
                ) : undefined
            }
            columns={
                <>
                    <section className="col">
                        <h2 className="colh"><span>Task</span></h2>
                        <div className="body">
                            {subtasks.length ? (
                                <GoalRow
                                    episodeId={episodeId}
                                    subtasks={subtasks}
                                    current={frame?.subtask ?? null}
                                    step={frame?.step ?? 0}
                                    lastSteps={subtaskLastSteps(replay?.steps ?? [])}
                                    firstSteps={subtaskFirstSteps(replay?.steps ?? [])}
                                    lastCaptures={subtaskLastCaptures(replay?.steps ?? [])}
                                    onSeek={(step) => seek(rounds === null ? step : roundOfStep(rounds, step))}
                                />
                            ) : (
                                <div className="task-card">
                                    <h3>{goal || 'free exploration'}</h3>
                                    {instruction && instruction !== goal ? (
                                        <p className="ask">{instruction}</p>
                                    ) : null}
                                </div>
                            )}
                        </div>
                    </section>
                    {frame !== null ? (
                        <LivePanes
                            episodeId={episodeId}
                            frame={frame}
                            subtasks={subtasks}
                            lastStep={lastStep}
                        />
                    ) : (
                        <p className="text-muted">reading the house...</p>
                    )}
                    <section className="col">
                        <h2 className="colh">
                            <span>Tool calls</span>
                            <PaneStrip
                                panes={PANES.map((item) => item.name === 'actions' ? {
                                    ...item,
                                    count: frame === null ? 0 : replayActionCount(
                                        conversation, frame.step, calls, rounds, replay?.steps ?? [],
                                        marks,
                                    ),
                                } : item)}
                                chosen={pane}
                                onChoose={setPane}
                            />
                        </h2>
                        <div className="body gap-3">
                            {pane === 'actions' && frame !== null ? (
                                <ReplayActionLog
                                    episodeId={episodeId}
                                    turns={conversation}
                                    through={frame.step}
                                    calls={calls}
                                    rounds={rounds}
                                    steps={episode.state.settings?.view?.frame
                                        ? replay?.steps ?? null
                                        : null}
                                    records={replay?.steps ?? []}
                                    marks={marks}
                                    subtasks={subtasks}
                                />
                            ) : null}
                            {pane === 'chat' ? (
                                <ConversationView turns={conversation} marks={marks} />
                            ) : null}
                        </div>
                    </section>
                </>
            }
        />
    );
}

function Back() {
    return (
        <p className="mb-4">
            <Link className="text-muted underline-offset-2 hover:underline" href={indexHref()}>
                ← episodes index
            </Link>
        </p>
    );
}

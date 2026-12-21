'use client';

/**
 * Launch one episode of a release method and watch it as it plays.
 *
 * The page is drawn as `EpisodeView` draws a saved episode: the same frame and the same four
 * columns. Setup sits above the columns. The play call streams only its log and a closing
 * summary, so the run is read as the episode log is: the dashboard and replay the backend
 * writes as each round lands are re-read while the call runs, and the scrubber follows the
 * newest round until the viewer moves it.
 *
 * The method fixes the action it plays and the perception it plays on. The API key stays in
 * component state and never reaches browser storage.
 */

import Link from 'next/link';
import {useCallback, useEffect, useRef, useState} from 'react';

import {isEpisodeType, type EpisodeType} from '@/components/Badges';
import {CAMERA_RIGS, type CameraChoice} from '@/components/CameraParameters';
import {ConversationView} from '@/components/ConversationView';
import {GoalRow, subtaskFirstSteps, subtaskLastCaptures, subtaskLastSteps} from '@/components/GoalRow';
import {LivePanes} from '@/components/LivePanes';
import {PlayMark} from '@/components/PlayMark';
import {PaneStrip, type Pane as PaneButton} from '@/components/play/PaneStrip';
import {PlayShell} from '@/components/play/PlayShell';
import {usePlayStream} from '@/components/play/usePlayStream';
import {ReplayActionLog, replayActionCount} from '@/components/ReplayActionLog';
import {ReplayBar, timelineCells, timelineTasks, walkedMetres} from '@/components/ReplayBar';
import {useClient} from '@/lib/a11/provider';
import type {LlmChoice} from '@/lib/a11/client';
import type {BenchmarkHouse, Dashboard, NewEpisode, Replay} from '@/lib/a11/types';
import {unplayed} from '@/lib/batch-summary';
import {ReplayTape, callSteps, replayRounds, roundOfStep, type ReplayFrame} from '@/lib/replay';
import {episodeHref, isBaked, loadBenchmarkHouses, loadDashboard, loadReplay} from '@/lib/source';

/** The live-house dataset, matching `agent.sim.DATASET`. */
const DATASET = 'HM3D-Live';

/** The action each method plays, as `agent.actions` registers them. */
const ACTIONS: Record<EpisodeType, string> = {
    'agent-graph': 'play_episode',
    'agent-geometric': 'play_agent_geometric',
    'agent-unpaced': 'play_agent_unpaced',
};

/** The providers `a11.sdk.llm` serves. */
const PROVIDERS = ['codex', 'claude_code', 'claude', 'gemini', 'ollama'];

/** The models offered for the two command-line agents; any other provider takes a model name
    as typed. */
const MODELS: Readonly<Record<string, readonly string[]>> = {
    codex: ['gpt-6.1-sol', 'gpt-6.1-terra', 'gpt-6-luna'],
    claude_code: ['claude-opus-5', 'claude-opus-5-5'],
};

/** Providers that read an API key, and the one that reads a base url. */
const KEYED = new Set(['claude', 'gemini', 'ollama']);
const URLED = new Set(['ollama']);

/** Each benchmark's `types.BenchmarkSplit`, which names the episode files it plays. */
const SPLITS = {GOAT: 'goat_val_unseen', HM3D: 'hm3d_val_unseen'} as const;
const BENCHMARKS = {GOAT: 'goat', HM3D: 'hm3d'} as const;
type BenchmarkName = keyof typeof BENCHMARKS;

/** Milliseconds between re-reads of the record while a run plays. */
const READ_MS = 2000;

type Pane = 'actions' | 'chat';

const PANES: PaneButton<Pane>[] = [
    {
        name: 'actions',
        label: '▤ actions',
        title: 'each round through the selected one: the turn it answered and its calls',
    },
    {name: 'chat', label: '❝ chat', title: 'the model conversation behind those actions'},
];

const NO_CALLS: ReadonlyMap<string, number> = new Map();

const FIELD = 'border border-border bg-raised px-2 py-1 text-ink disabled:text-muted';

/** The live page of `method`, a route segment that names one of the release methods. */
export function LivePlay({method}: {method: string}) {
    if (!isEpisodeType(method)) {
        return (
            <PlayShell
                title={`Live, ${method}`}
                alerts={[`${method} is not a method this page plays`]}
                columns={null}
            />
        );
    }
    return <LiveRun method={method} />;
}

function LiveRun({method}: {method: EpisodeType}) {
    const {client, error} = useClient();
    const play = usePlayStream();
    // Null until the server answers; then the houses with episodes, by split.
    const [houses, setHouses] = useState<Record<string, BenchmarkHouse[]> | null>(null);

    const [benchmark, setBenchmark] = useState<BenchmarkName>('GOAT');
    const [house, setHouse] = useState('');
    const [index, setIndex] = useState('0');
    const [camera, setCamera] = useState<CameraChoice | ''>('');
    const [provider, setProvider] = useState('claude_code');
    const [model, setModel] = useState('claude-opus-5-5');
    const [apiKey, setApiKey] = useState('');
    const [baseUrl, setBaseUrl] = useState('');
    const [rounds, setRounds] = useState('100');

    const [dashboard, setDashboard] = useState<Dashboard | null>(null);
    const [replay, setReplay] = useState<Replay | null>(null);
    const [frame, setFrame] = useState<ReplayFrame | null>(null);
    const [follow, setFollow] = useState(true);
    const [playing, setPlaying] = useState(false);
    const [pane, setPane] = useState<Pane>('actions');
    const [readFailure, setReadFailure] = useState<string | null>(null);
    const tape = useRef<ReplayTape | null>(null);

    useEffect(() => {
        if (client === null) return;
        let live = true;
        loadBenchmarkHouses(client)
            .then((read) => {
                if (live) setHouses(read.splits);
            })
            .catch(() => {
                if (live) setHouses({});
            });
        return () => {
            live = false;
        };
    }, [client]);

    // Re-read the record while the call runs, and once more as it ends.
    const watching = play.episodeId;
    useEffect(() => {
        if (client === null || watching === null) return;
        let live = true;
        let timer: ReturnType<typeof setTimeout> | undefined;
        const read = (): void => {
            Promise.all([loadDashboard(client, watching), loadReplay(client, watching)])
                .then(([nextDashboard, nextReplay]) => {
                    if (!live) return;
                    setReadFailure(null);
                    setDashboard(nextDashboard);
                    setReplay(nextReplay);
                })
                .catch((thrown: unknown) => {
                    if (live) setReadFailure(thrown instanceof Error ? thrown.message : String(thrown));
                })
                .finally(() => {
                    if (live && play.running) timer = setTimeout(read, READ_MS);
                });
        };
        read();
        return () => {
            live = false;
            clearTimeout(timer);
        };
    }, [client, watching, play.running]);

    useEffect(() => {
        if (replay === null) return;
        tape.current = new ReplayTape(replay);
        setFrame(tape.current.seek(follow ? replay.steps.length - 1 : frame?.step ?? 0));
        // The scrubber's own position is read, not depended on: a seek must not re-fold the tape.
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [replay]);

    const seekStep = useCallback((step: number) => {
        if (tape.current !== null) setFrame(tape.current.seek(step));
    }, []);

    const choices = houses === null ? null : houses[SPLITS[benchmark]] ?? [];
    const count = choices?.find((one) => one.house === house)?.episodes ?? 0;
    const launching =
        house !== '' && Number.isInteger(Number(index)) && Number(index) >= 0 && Number(index) < count;
    const canLaunch =
        client !== null && !play.running && launching && provider !== '' && model.trim() !== '';

    function launch(): void {
        const opening: NewEpisode = {
            dataset: DATASET,
            house,
            // A benchmark episode starts at its own pose, so the seed places nothing.
            seed: 0,
            // No choice plays the benchmark's own camera.
            ...(camera === '' ? {} : {camera_rig: camera}),
            benchmark_episode: {
                benchmark: BENCHMARKS[benchmark],
                split: 'val_unseen',
                index: Number(index) || 0,
            },
            // agent-graph is the one method that plays on the detector.
            ...(method === 'agent-graph' ? {} : {perception: 'no detector' as const}),
        };
        const llm: LlmChoice = {
            provider,
            model: model.trim(),
            apiKey: KEYED.has(provider) ? apiKey : undefined,
            baseUrl: URLED.has(provider) ? baseUrl : undefined,
        };
        const limit = Number(rounds);
        setDashboard(null);
        setReplay(null);
        setFrame(null);
        setFollow(true);
        void play.start(
            ACTIONS[method],
            {episode_id: null, ...(limit >= 1 ? {max_tool_calls: limit} : {})},
            opening,
            llm,
        );
    }

    const title = `Live, ${method}`;
    if (isBaked()) {
        return (
            <PlayShell
                title={title}
                titleType={method}
                columns={
                    <p className="text-muted">
                        This is an exported page: it carries saved episodes and opens no socket,
                        so playing needs the action server.
                    </p>
                }
            />
        );
    }

    const conversation = dashboard?.conversation ?? [];
    const marks = dashboard?.marks ?? {};
    const calls = replay === null ? NO_CALLS : callSteps(replay);
    const played = replay === null ? null : replayRounds(conversation, replay, marks);
    const unit = played === null ? 'step' : 'round';
    const positions = played?.ends ?? replay?.steps.map((step) => step.step) ?? [];
    const position = frame === null ? 0 : played === null ? frame.step : roundOfStep(played, frame.step);
    const seek = (wanted: number) => {
        const clamped = Math.max(0, Math.min(wanted, positions.length - 1));
        setFollow(clamped === positions.length - 1);
        seekStep(positions[clamped] ?? 0);
    };
    const state = dashboard?.episode.state;
    const subtasks = state?.subtasks ?? [];
    const lastStep =
        !play.running && frame !== null && replay !== null && frame.step === replay.steps.length - 1;
    const instruction = subtasks.length
        ? subtasks.filter((one) => !unplayed(one)).map((one) => one.mission.instruction).join(' → ')
        : state?.mission?.instruction;
    const goal = state?.mission?.goal?.category ?? instruction;

    const setup = (
        <form
            className="mb-3 flex items-end gap-x-3"
            onSubmit={(event) => {
                event.preventDefault();
                if (canLaunch) launch();
            }}
        >
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '28 1 0px'}}>
                <span className="ct truncate">benchmark</span>
                <select
                    className={`${FIELD} w-full`}
                    value={benchmark}
                    disabled={play.running}
                    onChange={(event) => {
                        setBenchmark(event.target.value as BenchmarkName);
                        setHouse('');
                        setIndex('0');
                    }}
                >
                    {Object.keys(BENCHMARKS).map((name) => (
                        <option key={name}>{name}</option>
                    ))}
                </select>
            </label>
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '52 1 0px'}}>
                <span className="ct truncate">house</span>
                <select
                    className={`${FIELD} w-full`}
                    value={house}
                    disabled={play.running || choices === null || choices.length === 0}
                    onChange={(event) => {
                        setHouse(event.target.value);
                        setIndex('0');
                    }}
                >
                    {choices === null ? (
                        <option value="">reading houses...</option>
                    ) : (
                        <>
                            <option value="" disabled>
                                choose a house
                            </option>
                            {choices.map((one) => (
                                <option key={one.house} value={one.house}>
                                    {one.house}
                                </option>
                            ))}
                        </>
                    )}
                </select>
            </label>
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '24 1 0px'}} title="position in the house's episode file">
                <span className="ct truncate">{count > 0 ? `episode (of ${count})` : 'episode'}</span>
                <input
                    className={`${FIELD} w-full`}
                    type="number"
                    min="0"
                    max={Math.max(count - 1, 0)}
                    value={index}
                    disabled={play.running || count === 0}
                    onChange={(event) => setIndex(event.target.value)}
                />
            </label>
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '44 1 0px'}}>
                <span className="ct truncate">camera</span>
                <select
                    className={`${FIELD} w-full`}
                    value={camera}
                    disabled={play.running}
                    onChange={(event) => setCamera(event.target.value as CameraChoice | '')}
                >
                    <option value="" title="Wide for GOAT, Stretch for HM3D">Benchmark camera</option>
                    {(Object.keys(CAMERA_RIGS) as CameraChoice[]).map((rig) => (
                        <option key={rig} value={rig} title={CAMERA_RIGS[rig].note}>
                            {CAMERA_RIGS[rig].label}
                        </option>
                    ))}
                </select>
            </label>
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '32 1 0px'}}>
                <span className="ct truncate">provider</span>
                <select
                    className={`${FIELD} w-full`}
                    value={provider}
                    disabled={play.running}
                    onChange={(event) => {
                        setProvider(event.target.value);
                        setModel(MODELS[event.target.value]?.[0] ?? '');
                    }}
                >
                    {PROVIDERS.map((name) => (
                        <option key={name}>{name}</option>
                    ))}
                </select>
            </label>
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '48 1 0px'}}>
                <span className="ct truncate">model</span>
                {MODELS[provider] !== undefined ? (
                    <select
                        className={`${FIELD} w-full`}
                        value={model}
                        disabled={play.running}
                        onChange={(event) => setModel(event.target.value)}
                    >
                        {MODELS[provider].map((name) => (
                            <option key={name}>{name}</option>
                        ))}
                    </select>
                ) : (
                    <input
                        className={`${FIELD} w-full`}
                        type="text"
                        value={model}
                        placeholder="model name"
                        disabled={play.running}
                        onChange={(event) => setModel(event.target.value)}
                    />
                )}
            </label>
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '40 1 0px'}}>
                <span className="ct truncate">api key</span>
                <input
                    className={`${FIELD} w-full`}
                    type="password"
                    value={apiKey}
                    autoComplete="off"
                    placeholder={KEYED.has(provider) ? "server's key" : 'not used'}
                    disabled={play.running || !KEYED.has(provider)}
                    onChange={(event) => setApiKey(event.target.value)}
                />
            </label>
            {URLED.has(provider) ? (
                <label className="flex min-w-0 flex-col gap-1" style={{flex: '48 1 0px'}}>
                    <span className="ct truncate">base url</span>
                    <input
                        className={`${FIELD} w-full`}
                        type="text"
                        value={baseUrl}
                        placeholder="server default"
                        disabled={play.running}
                        onChange={(event) => setBaseUrl(event.target.value)}
                    />
                </label>
            ) : null}
            <label className="flex min-w-0 flex-col gap-1" style={{flex: '24 1 0px'}} title="the decision rounds each task may spend before it closes as a failure, 100 as in the paper">
                <span className="ct truncate">max rounds</span>
                <input
                    className={`${FIELD} w-full`}
                    type="number"
                    min="1"
                    max="300"
                    value={rounds}
                    placeholder="100"
                    disabled={play.running}
                    onChange={(event) => setRounds(event.target.value)}
                />
            </label>
            <span className="flex flex-none items-center gap-3">
                <button type="submit" className="run-box" disabled={!canLaunch}>
                    <PlayMark /> launch
                </button>
                <button
                    type="button"
                    className="run-box"
                    disabled={!play.running}
                    onClick={play.stop}
                >
                    <svg className="h-[0.7em] w-[0.7em]" viewBox="0 0 10 10" aria-hidden="true">
                        <rect x="1" y="1" width="8" height="8" fill="currentColor" />
                    </svg>{' '}
                    stop
                </button>
            </span>
        </form>
    );

    const status = (
        <>
            {choices !== null && choices.length === 0 ? (
                <span className="text-muted">no {benchmark} episodes found on the server</span>
            ) : null}
            {play.running ? (
                <span className="text-muted">
                    running {play.episodeId ?? ''}
                    {play.startingPerception ? ', starting perception…' : ''}
                </span>
            ) : null}
            {play.episodeId !== null && !play.running ? (
                <Link className="tb-btn" href={episodeHref(play.episodeId)}>
                    Episode log
                </Link>
            ) : null}
        </>
    );

    return (
        <PlayShell
            title={title}
            titleType={method}
            alerts={[error, play.failure, readFailure]}
            actions={status}
            timeline={
                <>
                    {setup}
                    {frame !== null && replay !== null ? (
                        <ReplayBar
                            cells={timelineCells(conversation, calls, played, replay.steps, positions)}
                            tasks={timelineTasks(subtasks)}
                            walked={walkedMetres(frame.trail)}
                            position={position}
                            length={positions.length}
                            unit={unit}
                            playing={playing}
                            onSeek={seek}
                            onPlaying={setPlaying}
                        />
                    ) : (
                        <p className="text-muted">
                            {play.startingPerception
                                ? 'Starting perception: the YOLO-World + SAM service is loading its models, up to a few minutes on a first start...'
                                : play.running
                                ? 'opening the episode...'
                                : 'Choose a benchmark episode and a model, then launch.'}
                        </p>
                    )}
                </>
            }
            columns={
                <>
                    <section className="col">
                        <h2 className="colh"><span>Task</span></h2>
                        <div className="body">
                            {watching === null ? (
                                <p className="text-muted">no episode yet.</p>
                            ) : subtasks.length ? (
                                <GoalRow
                                    episodeId={watching}
                                    subtasks={subtasks}
                                    current={frame?.subtask ?? null}
                                    step={frame?.step ?? 0}
                                    lastSteps={subtaskLastSteps(replay?.steps ?? [])}
                                    firstSteps={subtaskFirstSteps(replay?.steps ?? [])}
                                    lastCaptures={subtaskLastCaptures(replay?.steps ?? [])}
                                    onSeek={(step) => seek(played === null ? step : roundOfStep(played, step))}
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
                    {watching !== null && frame !== null ? (
                        <LivePanes
                            episodeId={watching}
                            frame={frame}
                            revision={replay?.steps.length ?? 0}
                            subtasks={subtasks}
                            lastStep={lastStep}
                        />
                    ) : (
                        <>
                            <section className="col">
                                <h2 className="colh"><span>Robot camera</span></h2>
                                <div className="body">
                                    <p className="text-muted">no capture yet.</p>
                                </div>
                            </section>
                            <section className="col">
                                <h2 className="colh"><span>Walk so far and the goal</span></h2>
                                <div className="body">
                                    <p className="text-muted">no walk yet.</p>
                                </div>
                            </section>
                        </>
                    )}
                    <section className="col">
                        <h2 className="colh">
                            <span>Tool calls</span>
                            <PaneStrip
                                panes={PANES.map((item) =>
                                    item.name === 'actions'
                                        ? {
                                              ...item,
                                              count:
                                                  frame === null
                                                      ? 0
                                                      : replayActionCount(
                                                            conversation,
                                                            frame.step,
                                                            calls,
                                                            played,
                                                            replay?.steps ?? [],
                                                        ),
                                          }
                                        : item,
                                )}
                                chosen={pane}
                                onChoose={setPane}
                            />
                        </h2>
                        <div className="body gap-3">
                            {pane === 'actions' && watching !== null && frame !== null ? (
                                <ReplayActionLog
                                    episodeId={watching}
                                    turns={conversation}
                                    through={frame.step}
                                    calls={calls}
                                    rounds={played}
                                    steps={state?.settings?.view?.frame ? replay?.steps ?? null : null}
                                    records={replay?.steps ?? []}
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

/**
 * Read a `get_replay` response one step at a time.
 *
 * The backend sends `new_ids` as deltas. `ReplayTape` folds them forward as the scrubber moves,
 * holding one cumulative set rather than one per step, so memory stays at the size of the final
 * state.
 */

import {
    BlockKind,
    type PresentationTurn,
    type Replay,
    type ReplayStep,
    type TurnMark,
} from './a11/types';

/** What was known and where every claim stood, as of one step. */
export interface ReplayFrame {
    step: number;
    action: string | null;
    result: string;
    kind: string | null;
    reason: string;
    /** The raw room id, which is what a graph node carries. */
    location: string;
    /** The same room by display id, as the episode's own view calls it. */
    room: string;
    /** Display area ids mapped to raw graph room ids. */
    areas: Readonly<Record<string, string>>;
    /** Every id known by this step. */
    known: ReadonlySet<string>;
    areaNames: Readonly<Record<string, string>>;
    /** Where the body stood after this step, `[x, y, z]`. Null where the step recorded none. */
    pose: number[] | null;
    /** The direction it faced, in radians. Null where the step recorded none. */
    heading: number | null;
    /** Every pose from step 0 to this one, which is the trail a live map draws. */
    trail: number[][];
    /** A chained episode's subtask in play at this step; null on a single-task episode. */
    subtask: number | null;
    /** The subtask behind each `trail` pose; empty on a single-task episode. */
    trailSubtask: number[];
    /** Raw ids of the rooms this step's walk entered, in order. Empty on every other step. */
    path: readonly string[];
    /** Every room the episode has walked into up to this step, in order, revisits included. */
    route: readonly string[];
    /** The graph nodes this step's capture rendered. Empty where the step took none, and on a
        house with no sensors, where nothing is out of view. */
    inView: readonly string[];
    /** Captures taken by the end of this step. Zero before the first capture. */
    capture: number;
    /** The step whose capture `capture` names, which is earlier on a step that took none. */
    captureStep: number;
}

/** Each tool call id mapped to the first replay step it owns. */
export function callSteps(replay: Replay): ReadonlyMap<string, number> {
    const steps = new Map<string, number>();
    for (const step of replay.steps) {
        if (step.call_id && !steps.has(step.call_id)) steps.set(step.call_id, step.step);
    }
    return steps;
}

/** An episode's model tool-call rounds over its replay steps. */
export interface Rounds {
    /** Each round's last replay step; round 0 is the episode start, step 0. */
    ends: readonly number[];
    /** Each replay step's round, by step. */
    ofStep: readonly number[];
    /** Each tool call id's round. */
    ofCall: ReadonlyMap<string, number>;
    /** Each round's round turn, the user turn `marks` tags `round` or `task` that its reply
        answered; a round whose reply followed tool results alone has none. */
    asked: ReadonlyMap<number, PresentationTurn>;
}

/**
 * The rounds `turns` played over `replay`, or null for a replay no model call drove.
 *
 * A round is one model reply, consecutive turns of a role other than the user's, as
 * `agent.actions.turn.replies` counts them. A step takes its call's round, and a
 * step no call made the round of the next call. Such steps before the first reply, such as
 * the opening turn's move, are round 0 with the episode start. A summary request
 * or task note exchange, which `marks` names, is no round. A round takes the last round turn before its
 * reply.
 */
export function replayRounds(
    turns: readonly PresentationTurn[],
    replay: Replay,
    marks: Readonly<Record<string, TurnMark>> = {},
): Rounds | null {
    const ofCall = new Map<string, number>();
    const asked = new Map<number, PresentationTurn>();
    let round = 0;
    let replying = false;
    let waiting: PresentationTurn | null = null;
    for (const turn of turns) {
        if (turn.interaction_ids.some((id) =>
            marks[id] === 'compaction' || marks[id] === 'task_note')) continue;
        if (turn.role !== 'user' && !replying) {
            round += 1;
            if (waiting !== null) asked.set(round, waiting);
            waiting = null;
        }
        replying = turn.role !== 'user';
        if (!replying && turn.interaction_ids.some((id) =>
            marks[id] === 'round' || marks[id] === 'task')) waiting = turn;
        for (const block of turn.blocks) {
            if (block.kind === BlockKind.TOOL_RUN && block.id) ofCall.set(block.id, round);
        }
    }
    if (round === 0 || !replay.steps.some((step) => step.call_id && ofCall.has(step.call_id))) {
        return null;
    }
    const ofStep = new Array<number>(replay.steps.length).fill(round);
    let pending: number[] = [];
    let replied = false;
    for (const step of replay.steps.slice(1)) {
        const called = step.call_id ? ofCall.get(step.call_id) : undefined;
        if (called === undefined) {
            if (replied) pending.push(step.step);
            else ofStep[step.step] = 0;
            continue;
        }
        replied = true;
        for (const waiting of [...pending, step.step]) ofStep[waiting] = called;
        pending = [];
    }
    ofStep[0] = 0;
    const ends = new Array<number>(round + 1).fill(0);
    for (const step of replay.steps) ends[ofStep[step.step]] = step.step;
    for (let index = 1; index <= round; index += 1) ends[index] = Math.max(ends[index], ends[index - 1]);
    return {ends, ofStep, ofCall, asked};
}

/** The round whose steps hold `step`. */
export function roundOfStep(rounds: Rounds, step: number): number {
    return rounds.ofStep[Math.max(0, Math.min(step, rounds.ofStep.length - 1))] ?? 0;
}

/**
 * One episode's steps, seekable.
 *
 * `seek` folds forward from wherever the tape stands, and rewinds to the start first when
 * asked for an earlier step. Both directions are one pass over the deltas.
 */
export class ReplayTape {
    private index = -1;
    private readonly known = new Set<string>();
    private readonly trail: number[][] = [];
    private readonly trailSubtask: number[] = [];
    /** Every room a walk has entered, in order, revisits included. */
    private readonly route: string[] = [];
    private captureStep = 0;
    private lastCapture = 0;

    constructor(private readonly replay: Replay) {}

    /** How many steps the tape holds, step 0 included. */
    get length(): number {
        return this.replay.steps.length;
    }

    /** The frame at `step`, clamped to the tape. */
    seek(step: number): ReplayFrame {
        const wanted = Math.max(0, Math.min(step, this.length - 1));
        if (wanted < this.index) this.rewind();
        while (this.index < wanted) this.advance();
        return this.frame(this.replay.steps[this.index]);
    }

    private rewind(): void {
        this.index = -1;
        this.known.clear();
        this.trail.length = 0;
        this.trailSubtask.length = 0;
        this.route.length = 0;
        this.captureStep = 0;
        this.lastCapture = 0;
    }

    private advance(): void {
        this.index += 1;
        const step = this.replay.steps[this.index];
        for (const id of step.new_ids ?? []) this.known.add(id);
        if ((step.capture ?? 0) > this.lastCapture) {
            this.lastCapture = step.capture ?? 0;
            this.captureStep = step.step;
        }
        // The route this step walked, point by point, which is the trail a live play draws from
        // its own pose stream. The opening step adds the single pose it recorded.
        const walked = this.trail.length;
        if (step.poses?.length) this.trail.push(...step.poses);
        else if (step.pose != null && this.index === 0) this.trail.push(step.pose);
        if (step.subtask != null) {
            for (let index = walked; index < this.trail.length; index++) {
                this.trailSubtask.push(step.subtask);
            }
        }
        // A walk's own legs, appended so the route reads as the sequence the body took rather
        // than as the set of rooms it has been in. The first step opens where it stands.
        if (this.route.length === 0 && step.location) this.route.push(step.location);
        for (const room of step.path ?? []) this.route.push(room);
    }

    private frame(step: ReplayStep): ReplayFrame {
        return {
            step: step.step,
            action: step.action ?? null,
            result: step.result ?? '',
            kind: step.kind ?? null,
            reason: step.reason ?? '',
            location: step.location,
            room: step.room || step.location,
            areas: step.areas ?? {},
            // Snapshots, not the tape's own state. A reader memoises on these, and handing out
            // the live objects gives every step one reference, which holds a memo at whatever
            // the first frame computed.
            known: new Set(this.known),
            areaNames: step.area_names ?? {},
            pose: step.pose ?? null,
            heading: step.heading ?? null,
            trail: [...this.trail],
            subtask: step.subtask ?? null,
            trailSubtask: [...this.trailSubtask],
            path: step.path ?? [],
            route: [...this.route],
            inView: step.in_view ?? [],
            capture: step.capture ?? 0,
            captureStep: this.captureStep,
        };
    }
}

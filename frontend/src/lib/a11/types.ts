/**
 * The shapes the backend's actions put on their ports.
 *
 * These mirror the pydantic models in `agent/types.py`, `agent/state.py`,
 * `agent/records/store.py` and `agent/mapping/wire.py`. They describe values that arrive
 * as plain JSON, so they are interfaces rather than classes: the wire carries the object, and
 * this file names what the page reads it as.
 *
 * `BlockKind` comes from `a11`: its members carry the same wire strings the Python enum
 * does. `PresentationBlock` and `PresentationTurn` are declared here rather than imported,
 * because these values are serialised by Pydantic and arrive with Python's field names
 * (`tool_name`, `interaction_ids`) while the `a11` TypeScript interfaces name the
 * browser-side derivation's fields (`toolName`, `interactionIds`).
 */

export {BlockKind} from 'a11';

import type {BlockKind} from 'a11';

/** One renderable piece of a turn, as `a11.sdk.presentation` serialises it. */
export interface PresentationBlock {
    kind: BlockKind;
    id: string;
    text: string;
    tool_name: string;
    tool_arguments?: Record<string, unknown> | null;
    status?: {code: number; message: string} | null;
    mime_type: string;
    partial: boolean;
    interaction_id: string;
    role: string;
}

/** The blocks one conversational turn contributes. */
export interface PresentationTurn {
    role: string;
    interaction_ids: string[];
    blocks: PresentationBlock[];
}

/** Text sent beside one top-down map in a model-facing action result. */
export interface ModelMapPrompt {
    /** `round` for a round turn. */
    action: string;
    /** A round turn's rounds spent when it was built: the turn round `n` answered is `n - 1`. */
    step?: number;
    prompt: string;
}

/** What `agent.actions.turn.marks` names a tagged interaction. */
export type TurnMark = 'compaction' | 'task_note' | 'summary' | 'task' | 'round';

/** One line of the episode list, from `list_episodes`. */
/** The environment and model-input contract, matching `agent.types.MethodType`. */
export type EpisodeKind = 'agent-graph' | 'agent-geometric' | 'agent-unpaced';

export interface EpisodeRow {
    episode_id: string;
    /** Where the episode's objects came from; omitted, the detector. */
    perception?: PerceptionName;
    /** The camera a live episode was played with; omitted, the Habitat rig. */
    camera_rig?: CameraRigName;
    /** A benchmark episode played with a camera other than the one its view points belong to. */
    off_benchmark_rig?: boolean;
    dataset: string;
    house: string;
    /** The environment and model-input contract used for this run. */
    type?: EpisodeKind;
    /** The model reported by the latest interaction that names one. */
    model?: string | null;
    seed: number;
    /** Batch identifier stored when this episode opened. */
    tag?: string | null;
    /** The batch seed the run played under: a plan's global seed, or a sweep's seed index. */
    batch_seed?: number | null;
    /** The name the run reads as, `AgentSettings.name`. */
    name?: string;
    /** Generated target class within a batch. */
    difficulty?: 'same_room' | 'next_room' | 'distant_room' | 'different_room' | null;
    steps: number;
    /** Tool calls requested by the model in its latest run, including refused and read-only calls. */
    tool_calls: number;
    /** Model tool-call rounds the run's controller loop played. */
    rounds: number;
    finished: boolean;
    /** Whether the episode reached `finish`; anything else stopped part way. */
    run_state: 'running' | 'finished' | 'abrupted';
    /** Whether this run contributes normally, pessimistically, or not at all to evaluation. */
    evaluation_outcome: 'completed' | 'model_failed' | 'invalid';
    /** Model tool-call round budget recorded for this run. */
    max_tool_calls?: number | null;
    /** Whether the model played in one conversation across rounds. */
    persistent_conversation?: boolean;
    instruction: string | null;
    /** The goal category, or a chained episode's in play order joined by ' → '. */
    goal?: string | null;
    /** What `finish` named as satisfying the instruction. */
    answer: string[];
    answered_step: number | null;
    /** When the record was last written, in seconds since the epoch. The listing sorts by it. */
    updated_at: number;
    /** Wall clock from the first turn's start to the last turn's end. */
    elapsed_s?: number | null;
    /** Tokens the model itself reported, summed over the episode's interactions. */
    input_tokens?: number | null;
    output_tokens?: number | null;
    total_tokens?: number | null;
    /** The parts of `input_tokens` the provider served from cache and wrote to it. */
    cached_input_tokens?: number | null;
    cache_write_tokens?: number | null;
    /** The part of `output_tokens` the model spent thinking. */
    reasoning_tokens?: number | null;
    /** Provider calls whose output no reading reports, left out of `output_tokens`. */
    output_missing_calls?: number | null;
    /** Navigation metrics for live episodes. Target-dependent values arrive after finish. */
    sr?: number | null;
    spl?: number | null;
    ndtw?: number | null;
    tl?: number | null;
    /** The benchmark the episode was drawn from; omitted for a generated episode. */
    benchmark?: Benchmark;
    /** The benchmark episode the record plays; `sr` and `spl` average its tasks. */
    benchmark_episode?: BenchmarkEpisode | null;
    /** A chained episode's subtasks in play order, closed ones scored. */
    subtasks?: SubtaskScore[];
}

/** Why a subtask was never played; it scores 0. */
export type SubtaskSkip = 'other_floor' | 'unreachable';

/** One subtask of a chained episode, as `store.SubtaskScore` carries it. */
export interface SubtaskScore {
    /** Position in the HM3D scene file's episode list. */
    episode: number;
    instruction: string;
    /** The goal category; omitted where the subtask bound no goal. */
    category?: string | null;
    sr?: number | null;
    spl?: number | null;
    tl?: number | null;
    skipped?: SubtaskSkip | null;
    /** Robot actions from its start to its stop, the stop included. */
    actions?: number | null;
    /** Model tool-call rounds from its start to its end, or to now while open. */
    rounds?: number | null;
    /** Tool calls and tokens of the subtask's own conversation. */
    tool_calls?: number | null;
    usage?: {
        input_tokens?: number | null;
        output_tokens?: number | null;
        total_tokens?: number | null;
        cached_input_tokens?: number | null;
        cache_write_tokens?: number | null;
        reasoning_tokens?: number | null;
        output_missing_calls?: number | null;
    } | null;
}

/** The episode's counters as one subtask became active or closed, as `state.SubtaskStart` carries them. */
export interface SubtaskStart {
    log: number;
    trail: number;
    capture: number;
    steps: number;
    metres: number;
    actions: number;
    rounds: number;
}

/** One task, as `state.Mission` carries it; `goal` holds its category where one is bound. */
export interface Mission {
    instruction: string;
    goal?: {category: string} | null;
    answer: NodeRef[];
    answered_step: number | null;
}

/** One target of a chained episode, as `state.Subtask` carries it. */
export interface Subtask {
    /** Position in the HM3D scene file's episode list, or in the GOAT-Bench episode's task list. */
    episode: number;
    /** How the goal is given; omitted for a category. */
    task?: 'object' | 'description' | 'image';
    mission: Mission;
    skipped?: SubtaskSkip | null;
    start?: SubtaskStart | null;
    /** The counters its closing `finish` ran at. */
    end?: SubtaskStart | null;
    /** Scores, written once the episode has finished. */
    navigation_metrics?: {sr: number | null; spl: number | null; tl: number} | null;
    /** An image task's archived goal picture, relative to the episode's dashboard directory. */
    goal_image?: string | null;
    /** The note the model wrote as it closed, then the engine's object list; absent where it
        closed no task note. */
    task_note?: string | null;
}

/** One revealed node of a room, at its ground-truth depth. */
export interface KnownNode {
    label: string;
    depth: number;
    unconfirmed?: boolean;
    unknown_children: boolean;
    children: KnownNode[];
}

/** One `## <room>: <label>` block of the fog-of-war view. */
export interface RoomView {
    display_id: string;
    label: string;
    is_current: boolean;
    nodes: KnownNode[];
    concluded_early: boolean;
}

/** One line of the view's `## edges` section. */
export type EdgeLine =
    | {kind: 'traversed'; a: string; b: string}
    | {kind: 'observed'; a: string; b: string}
    | {kind: 'open_door'; room: string; door: number; unseen_boundary?: boolean};

/** One node of the house, named whole. `unknown` is a reference no revealed node carries. */
export interface NodeRef {
    kind: 'object' | 'room' | 'unknown';
    node_id: string;
    room: string;
    label: string;
}

/** The instruction line, present for an episode carrying one. */
export interface MissionView {
    instruction: string;
    /** What `finish` named as satisfying it, by the label the view reads. */
    answer: string[];
    answered_step: number | null;
}

/** A parsed `nav_state.md`: what the episode knows, in display ids. */
export interface NavStateDoc {
    dataset: string;
    house: string;
    location: string;
    location_status: string;
    mission: MissionView | null;
    edges: EdgeLine[];
    unplaced: string[];
    rooms: RoomView[];
}

/** The episode's record. */
export interface EpisodeState {
    schema_version: 11;
    revision: number;
    dataset: string;
    house: string;
    seed: number;
    tag?: string | null;
    batch_seed?: number | null;
    difficulty?: 'same_room' | 'next_room' | 'distant_room' | 'different_room' | null;
    benchmark_episode?: BenchmarkEpisode | null;
    /** A chained episode's targets in play order; `mission` is the active one. */
    subtasks?: Subtask[];
    active_subtask?: number;
    /** The preset the episode played, `agent.types.AgentSettings`; read here for what its
        round turns carried. Absent on a record that names none. */
    settings?: {view?: {map?: boolean; frame?: boolean}} | null;
    finished: boolean;
    graph: {
        location: string;
        visited_rooms: string[];
        traversed_edges: string[][];
        history: string[];
        steps: number;
        metres: number;
        visit_order: string[];
        concluded_rooms: string[];
    };
    mission: Mission | null;
    live: {
        floor_index: number | null;
        position: number[] | null;
        rotation: number[] | null;
        pose_history: number[][];
        captures: number;
    } | null;
    navigation_metrics: {
        sr: number | null;
        spl: number | null;
        ndtw: number | null;
        tl: number;
        shortest_path_m: number | null;
        goal_distance_m: number | null;
    } | null;
}

/** One episode directory: the record, the view and the status. */
export interface Episode {
    episode_id: string;
    state: EpisodeState;
    view: NavStateDoc | null;
    status: {running: boolean; error: string | null};
}

/** What `get_episode` returns: one episode whole. */
export interface Dashboard {
    episode: Episode;
    conversation: PresentationTurn[];
    /** Interaction id to its mark. */
    marks: Record<string, TurnMark>;
}

/** What `play_episode` takes: which episode to play, and how long to let it run. */
export interface PlayRequest {
    episode_id?: string | null;
    /** Stop after this many tool-call rounds; each round may contain several calls. */
    max_tool_calls?: number;
}

/** Which house to open, when a `PlayRequest` names no episode. */
export interface NewEpisode {
    dataset?: string | null;
    house?: string | null;
    seed?: number;
    /** What the agent is asked to do, in its own words. Blank plays for coverage. */
    instruction?: string;
    /** Zero-based floor for a live episode. It cannot change after creation. */
    floor_index?: number | null;
    /** Name for the episode. Omitted, the backend mints one no saved episode holds. */
    episode_id?: string | null;
    /** Batch identifier written onto the saved episode. */
    tag?: string | null;
    /** Global seed that composed the tagged batch. */
    batch_seed?: number | null;
    /** Benchmark episode supplying a live episode's start pose and subtasks. */
    benchmark_episode?: BenchmarkEpisode | null;
    /** Camera a live episode is played with; omitted, the wide rig. */
    camera_rig?: CameraRigName | null;
    /** Where a live episode's objects come from; omitted, the detector. */
    perception?: PerceptionName;
}

/** A `agent.sim.CAMERA_RIGS` entry. */
export type CameraRigName = 'habitat' | 'wide' | 'stretch';

/** Where a live episode's objects come from, matching `agent.types.PerceptionName`. */
export type PerceptionName = 'detector' | 'no detector';

/** One benchmark episode in a house, named by benchmark, split and position in its scene file. */
export interface BenchmarkEpisode {
    /** Omitted for HM3D. */
    benchmark?: 'hm3d' | 'goat';
    split: 'val_seen' | 'val_seen_synonyms' | 'val_unseen';
    index: number;
}

/** An episode's benchmark, matching `types.Benchmark`. */
export type Benchmark = 'hm3d' | 'goat';

/** The names a form suggests from, from `get_corpus`. */
export interface CorpusLists {
    episode_ids: string[];
    tags: string[];
    episodes: EpisodeOption[];
    datasets: string[];
    houses: Record<string, string[]>;
}

/** One house with episodes in a benchmark split, from `get_benchmark_houses`. */
export interface BenchmarkHouse {
    house: string;
    /** Episodes in the house's scene file; any index below it is launchable. */
    episodes: number;
}

/** The launchable houses by benchmark split (`goat_val_unseen`, `hm3d_val_seen`, `hm3d_val_seen_synonyms`, `hm3d_val_unseen`). */
export interface BenchmarkHouses {
    splits: Record<string, BenchmarkHouse[]>;
}

/** Existing episode metadata used to resolve a selection before opening it. */
export interface EpisodeOption {
    episode_id: string;
    dataset: string;
    house: string;
    seed: number;
}

/** How the episode went, from `play_episode`'s `summary` port. */
export interface PlaySummary {
    episode_id: string;
    steps: number;
    rooms_visited: number;
    instruction?: string | null;
    answered_step?: number | null;
    answer: string;
}

/** One node of a live episode's observed graph. */
export interface SceneNode {
    id: string;
    type: string;
    label?: string;
    /** The room the node sits in. Absent on a room node, which is its own. */
    room_id?: string | null;
    category?: string | null;
    structure_kind?: string | null;
}

/** One containment edge inside a room, or one doorway between rooms. */
export interface SceneEdge {
    source: string;
    target: string;
    type: string;
    /** Set on a containment edge, clear on a doorway. */
    tree?: boolean;
}

/** A live episode's observed graph. `Replay` identifies the part known on each step. */
export interface SceneGraph {
    dataset: string;
    house: string;
    nodes: SceneNode[];
    edges: SceneEdge[];
}

/** One engine verb a call ran, `agent.state.CallPhase`. */
export interface CallPhase {
    /** The tool: `move` for a walk or a look. */
    verb: string;
    line?: string;
    steps?: number;
    /** Captures the episode had taken when the verb ended. */
    capture?: number;
    /** Why the verb was refused. */
    refused?: string;
}

/**
 * One step's view of the house, from `get_replay`.
 *
 * `new_ids` is a delta over the previous step; `ReplayTape` turns the sequence into a
 * cumulative per-step set.
 */
export interface ReplayStep {
    step: number;
    action?: string | null;
    /** The model tool call this step belongs to. Several steps share one where a call logged
        several entries; absent on the opening step. */
    call_id?: string;
    result?: string;
    kind?: string | null;
    /** The verbs the step's call ran, in order. */
    phases?: CallPhase[];
    /** The step's recorded reason, as the call recorded it. */
    reason?: string;
    /** The raw room id, which is what a graph node carries. */
    location: string;
    /** The same room by display id, as the episode's own view calls it. */
    room?: string;
    /** Display area ids mapped to the raw room ids carried by graph nodes. */
    areas?: Record<string, string>;
    new_ids?: string[];
    /** Raw ids of the rooms this step's walk entered, in order. Absent on every other step. */
    path?: string[];
    /** Graph node ids the capture behind this step rendered. Absent where there was none. */
    in_view?: string[];
    /** Captures taken by the end of this step. Absent on a step that took none. */
    capture?: number;
    /** A chained episode's subtask in play at this step, an index into `EpisodeState.subtasks`. */
    subtask?: number | null;
    /** Raw live area id to its model-authored name at this step. */
    area_names?: Record<string, string>;
    /** Where the body stood after the step, `[x, y, z]`. Absent where the step recorded none. */
    pose?: number[] | null;
    /** The walked route this step added, in world metres, appended to the trail a map draws.
        Absent on a step that moved no body. */
    poses?: number[][];
    /** The direction it faced, in radians in the world's XZ plane. */
    heading?: number | null;
}

/** What `get_replay` returns: every step's view. */
export interface Replay {
    episode_id: string;
    dataset: string;
    house: string;
    seed: number;
    steps: ReplayStep[];
    /** Native call-history facts unavailable for this replay. */
    missing_facts?: string[];
}

/**
 * One floor's navmesh walkability, as `get_live_map` sends it.
 *
 * `blocked` packs one row-major bit per cell, LSB first. A 278x414 grid
 * measures 723 KB as a JSON boolean array and 14 KB packed.
 * The port rides msgpack, so `a11`'s own codec hands the field back as a `Uint8Array`.
 * `@/lib/live/grid` unpacks it and holds the cell/world affine `min_x`, `min_z` and `voxel_m`
 * define.
 */
export interface OccupancyGrid {
    floor_index: number;
    floor_y: number;
    gw: number;
    gh: number;
    min_x: number;
    min_z: number;
    voxel_m: number;
    blocked?: Uint8Array;
}

/** What `get_live_map` returns: everything a top-down view draws before any capture. */
export interface LiveMap {
    dataset: string;
    house: string;
    scene_id?: string;
    /** Class names in the order a `CaptureDelta`'s `classes` indexes into. */
    classes?: string[];
    /** One `#rrggbb` per class, same order. */
    palette?: string[];
    grids?: OccupancyGrid[];
    /** Poses the named episode walked, oldest first. Empty for a house read directly. */
    trajectory?: number[][];
    /** Capture classifications for a named episode, one layer per surveyed floor. */
    surveyed?: SurveyedCells[] | null;
}

/**
 * Every cell one episode's captures have evidence for, as parallel arrays.
 *
 * `CaptureDelta` uses this shape for one capture. `get_live_map` returns the
 * complete
 * set for pages attaching without earlier deltas.
 */
export interface SurveyedCells {
    floor_index: number;
    cells?: number[];
    classes?: number[];
    wall_cells?: number[];
    nav_wall_cells?: number[];
    floor_cells?: number[];
    free_cells?: number[];
    contact_cells?: number[];
    captures: number;
}

/**
 * What one capture added, as parallel arrays over cell indices.
 *
 * `cells[i]` took class `classes[i]`. The page unions each delta into its own running copy of
 * the semantic layer, so the backend never resends the whole layer.
 */
export interface CaptureDelta {
    floor_index: number;
    position?: number[];
    heading: number;
    cells?: number[];
    classes?: number[];
    wall_cells?: number[];
    nav_wall_cells?: number[];
    floor_cells?: number[];
    free_cells?: number[];
    contact_cells?: number[];
    visible?: string[];
    /** The floor's area partition after a capture that re-segmented it. */
    areas?: LiveArea[];
}

export interface LiveArea {
    id: string;
    cells?: number[];
    core?: number[];
    position?: number[];
    floor_index: number;
}

/**
 * Capture state accumulated by one live episode.
 *
 * `LiveMap.surveyed` supplies the complete semantic layer when a page attaches.
 * Capture deltas update that layer.
 */
export interface LiveSurvey {
    dataset: string;
    house: string;
    captures: number;
    position?: number[];
    heading: number;
    /** Horizontal field of view of the episode's camera rig, in degrees. */
    hfov_deg: number;
    floor_index: number;
    /** The region the agent stands in. */
    room?: string;
    /** Observed rooms and objects, plus walked frontiers. */
    graph: SceneGraph;
    /** Graph node ids the most recent capture rendered. */
    seen_now?: string[];
    /** Every way out the survey has found, across every room. */
    openings?: Frontier[];
    /** Raw area id to its current model-authored name. */
    area_names?: Record<string, string>;
    areas?: LiveArea[];
    /** Raw area id to the `#rrggbb` fill the model's map gives it; absent before it drew one. */
    area_colours?: Record<string, string>;
    /** The `#rrggbb` colour frontier cells take on the model's map. */
    frontier_colour?: string;
    /** The navmesh route being walked now, `[x, y, z]` per point. */
    route?: number[][];
}

/** One surveyed route from a room into unsurveyed ground. */
export interface Frontier {
    id: string;
    cells?: number[];
    position?: number[];
    floor_index: number;
    walked?: boolean;
    leads_to?: string | null;
}

/** Where an agent stands in a live house, and which way it faces. */
export interface Pose {
    position?: number[];
    rotation?: number[];
    heading: number;
    floor_index: number;
}

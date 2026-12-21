/**
 * Call a live episode's actions.
 *
 * Each function fills one action's ports and casts the page-facing output.
 * MessagePack models arrive as plain objects with `Uint8Array` byte fields.
 *
 * Every operation is episode-scoped. `enterLiveEpisode` places the walker.
 *
 * The backend retains one scene, replaces it for another house, and releases it
 * when `finish` ends an episode.
 */

import type {EpisodeClient} from '@/lib/a11/client';
import type {LiveArea, LiveMap, LiveSurvey, NavStateDoc} from '@/lib/a11/types';

/** Which house a live episode is opened in. */
export interface HouseRef {
    dataset: string;
    house: string;
}

/** A scratch episode opened to walk one house. */
export interface OpenedEpisode {
    episodeId: string;
    dataset: string;
    house: string;
}

/** The episode's fog-of-war view and live survey. */
export interface EpisodeState {
    view: NavStateDoc;
    survey: LiveSurvey | null;
}

/**
 * Open a scratch episode on `house` and return its id.
 *
 * `new_episode` places the walker on the navmesh and seeds its pose. Existing
 * id rewrites the record and truncates its transcript.
 */
export async function openLiveEpisode(
    client: EpisodeClient,
    house: HouseRef,
    seed = 0,
    episodeId?: string,
    floorIndex?: number,
): Promise<OpenedEpisode> {
    const ports = await client.call('new_episode', {
        spec: {
            dataset: house.dataset,
            house: house.house,
            seed,
            floor_index: floorIndex ?? null,
            episode_id: episodeId ?? null,
        },
    });
    const opened = ports.episode as {episode_id: string; dataset: string; house: string};
    return {episodeId: opened.episode_id, dataset: opened.dataset, house: opened.house};
}

/**
 * Walk `episodeId` if it already exists, and open it on `house` if it does not.
 *
 * Read the episode first to preserve its survey. Open it when the read fails,
 * because `new_episode` restarts an existing id.
 */
export async function enterLiveEpisode(
    client: EpisodeClient,
    house: HouseRef,
    episodeId: string,
    seed = 0,
    floorIndex?: number,
): Promise<OpenedEpisode> {
    try {
        const existing = await readEpisode(client, episodeId);
        if (floorIndex !== undefined && existing.survey?.floor_index !== floorIndex) {
            throw new Error(
                `${episodeId} is fixed to floor ${(existing.survey?.floor_index ?? 0) + 1}`,
            );
        }
        return {episodeId, dataset: house.dataset, house: house.house};
    } catch (problem) {
        if (problem instanceof Error && problem.message.includes('is fixed to floor')) {
            throw problem;
        }
        return openLiveEpisode(client, house, seed, episodeId, floorIndex);
    }
}

/** House geometry and optional episode survey. */
export async function loadLiveMap(
    client: EpisodeClient,
    which: HouseRef | {episodeId: string},
): Promise<LiveMap> {
    const request =
        'episodeId' in which
            ? {episode_id: which.episodeId}
            : {dataset: which.dataset, house: which.house};
    return (await client.call('get_live_map', {request})).map as LiveMap;
}

/** One capture's cells, as `get_captures` returns them. */
export interface CaptureDelta {
    sequence: number;
    position?: number[];
    heading?: number;
    /** Horizontal field of view of the capture's camera rig. */
    hfov_deg?: number;
    floor_index: number;
    cells?: number[];
    classes?: number[];
    wall_cells?: number[];
    nav_wall_cells?: number[];
    floor_cells?: number[];
    free_cells?: number[];
    /** The floor's area partition, on a capture that re-segmented it. */
    areas?: LiveArea[];
}

/** Every capture an episode stored, oldest first. Empty where it stored none. */
export async function readCaptures(
    client: EpisodeClient,
    episodeId: string,
): Promise<CaptureDelta[]> {
    const ports = await client.call('get_captures', {request: {episode_id: episodeId}});
    const held = ports.captures as {deltas?: CaptureDelta[]} | undefined;
    return held?.deltas ?? [];
}

/** The two frames one capture rendered, empty where it rendered none. */
export async function readFrames(
    client: EpisodeClient,
    episodeId: string,
    sequence: number,
): Promise<{colour?: Uint8Array; depth?: Uint8Array}> {
    const ports = await client.call('get_frames', {
        request: {episode_id: episodeId, sequence: sequence},
    });
    const bytes = (value: unknown): Uint8Array | undefined =>
        value instanceof Uint8Array && value.length > 0 ? value : undefined;
    return {
        colour: bytes(ports.colour),
        depth: bytes(ports.depth),
    };
}

/** The episode's fog-of-war view and live survey. */
export async function readEpisode(
    client: EpisodeClient,
    episodeId: string,
): Promise<EpisodeState> {
    const ports = await client.call('navigation_state', {
        request: {episode_id: episodeId},
    });
    return {
        view: ports.view as NavStateDoc,
        survey: (ports.survey as LiveSurvey | null) ?? null,
    };
}

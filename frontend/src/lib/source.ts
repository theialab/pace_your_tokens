/**
 * Read an episode either from the running backend or from data baked into the page.
 *
 * `scripts/export_site.py` writes one JSON file per episode under `public/baked/` and builds the
 * app with `NEXT_PUBLIC_A11_BAKED=1`, so an exported page answers every read from its own
 * bundle and opens no socket. Both paths return the same shapes, and a component calls these
 * functions rather than the client directly.
 */

import type {EpisodeClient} from './a11/client';
import type {
    BenchmarkHouses,
    CorpusLists,
    Dashboard,
    EpisodeRow,
    ModelMapPrompt,
    Replay,
} from './a11/types';

/** Everything an exported page holds about one episode. */
export interface BakedEpisode {
    dashboard: Dashboard;
    replay: Replay;
}

/** Set where the page was built with its data baked in. */
export function isBaked(): boolean {
    return process.env.NEXT_PUBLIC_A11_BAKED === '1';
}

/** Where the baked bundle sits, relative to the page, so `file://` resolves it. */
const BAKED = 'baked';

/** The link to the episode index. Relative in an exported page, which has no route table. */
export function indexHref(): string {
    return isBaked() ? '../index.html' : '/';
}

/** The link to one episode's page, from the index. */
export function episodeHref(episodeId: string): string {
    const id = encodeURIComponent(episodeId);
    return isBaked() ? `episodes/${id}.html` : `/episodes/${id}`;
}

async function bakedJson<T>(name: string): Promise<T> {
    const inlined = (globalThis as {__A11_BAKED__?: Record<string, unknown>}).__A11_BAKED__;
    if (inlined !== undefined && name in inlined) return inlined[name] as T;
    const response = await fetch(`${BAKED}/${name}.json`);
    if (!response.ok) throw new Error(`${name} is not in this page's bundle`);
    return (await response.json()) as T;
}

/** Every episode the page can show. */
export async function listEpisodes(
    client: EpisodeClient | null,
    which: {dataset?: string; tag?: string; limit?: number} = {},
): Promise<EpisodeRow[]> {
    let rows: EpisodeRow[];
    if (isBaked()) {
        rows = await bakedJson<EpisodeRow[]>('index');
    } else {
        if (client === null) return [];
        const ports = await client.call('list_episodes', {
            which: {
                dataset: which.dataset ?? null,
                tag: which.tag ?? null,
                limit: which.limit ?? 10000,
            },
        });
        return ports.episodes as EpisodeRow[];
    }
    return rows.filter(
        (row) =>
            (which.dataset === undefined || row.dataset === which.dataset) &&
            (which.tag === undefined || row.tag === which.tag),
    );
}

/** One episode's record, view, steps and conversation. */
export async function loadDashboard(
    client: EpisodeClient | null,
    episodeId: string,
): Promise<Dashboard> {
    if (isBaked()) return (await bakedJson<BakedEpisode>(episodeId)).dashboard;
    if (client === null) throw new Error('no connection to the backend');
    return (await client.call('get_episode', {request: {episode_id: episodeId}}))
        .dashboard as Dashboard;
}

/** The episode's per-step view of what it knew. */
export async function loadReplay(
    client: EpisodeClient | null,
    episodeId: string,
): Promise<Replay> {
    if (isBaked()) return (await bakedJson<BakedEpisode>(episodeId)).replay;
    if (client === null) throw new Error('no connection to the backend');
    const ports = await client.call('get_replay', {request: {episode_id: episodeId}});
    return ports.replay as Replay;
}

/** Top-down maps and the accompanying action results sent to the playing model. */
export async function loadModelMaps(
    client: EpisodeClient,
    episodeId: string,
): Promise<Array<ModelMapPrompt & {map: Uint8Array}>> {
    const outputs = await client.call('get_model_maps', {
        request: {episode_id: episodeId},
    });
    const prompts = outputs.prompts as ModelMapPrompt[];
    const maps = outputs.maps as Uint8Array[];
    return prompts.slice(0, maps.length).map((prompt, index) => ({...prompt, map: maps[index]}));
}

/** One subtask's archived goal picture, or null where it has none or the page has no backend. */
export async function loadGoalImage(
    client: EpisodeClient | null,
    episodeId: string,
    subtask: number,
): Promise<Uint8Array | null> {
    if (isBaked() || client === null) return null;
    const {image} = await client.call('get_goal_image', {
        request: {episode_id: episodeId, subtask},
    });
    return image instanceof Uint8Array && image.length > 0 ? image : null;
}

/**
 * The images one tool call's result carried to the model, such as a `reveal`'s frames, in
 * order. Empty where it carried none or the page has no backend.
 */
export async function loadCallFrames(
    client: EpisodeClient | null,
    episodeId: string,
    callId: string,
): Promise<Uint8Array[]> {
    if (isBaked() || client === null) return [];
    const {frames} = await client.call('get_call_frames', {
        request: {episode_id: episodeId, call_id: callId},
    });
    const held = Array.isArray(frames) ? frames : frames === undefined || frames === null ? [] : [frames];
    return held.filter((one): one is Uint8Array => one instanceof Uint8Array && one.length > 0);
}

/** How long a replay video render may run before the page gives up on it. */
const REPLAY_VIDEO_TIMEOUT_MS = 3_600_000;

/** Frames a replay render has drawn, out of the frames it plans. */
export type RenderProgress = {drawn: number; total: number};

/** A rendered file and the name to save it under. */
export type RenderedFile = {name: string; bytes: Uint8Array};

/**
 * A live episode's replay as an MP4 video, named `<instruction>_<method>_<model>_<id>.mp4`.
 * Needs a backend.
 *
 * `onProgress` sees the frames drawn about once a second while the render runs.
 */
export async function loadReplayVideo(
    client: EpisodeClient,
    episodeId: string,
    onProgress?: (progress: RenderProgress) => void,
): Promise<RenderedFile> {
    const ports = await client.call(
        'get_replay_video',
        {request: {episode_id: episodeId}},
        {
            timeoutMs: REPLAY_VIDEO_TIMEOUT_MS,
            onValue: (port, value) => {
                if (port === 'progress') onProgress?.(value as RenderProgress);
            },
        },
    );
    return {name: (ports.name as {name: string}).name, bytes: ports.video as Uint8Array};
}

/**
 * The names a form suggests from, as one value.
 *
 * `get_corpus` carries episode ids, batch tags, datasets and houses and no episode rows, which
 * is what a suggestion list reads. `listEpisodes` stays the way to read the rows themselves.
 */
export async function loadCorpusLists(client: EpisodeClient | null): Promise<CorpusLists> {
    if (client === null) throw new Error('no connection to the backend');
    return (await client.call('get_corpus', {})).corpus as CorpusLists;
}

/**
 * The houses with episodes in each benchmark split, and each house's episode count, from
 * `get_benchmark_houses`. A split whose episode files the server lacks is an empty list.
 */
export async function loadBenchmarkHouses(client: EpisodeClient | null): Promise<BenchmarkHouses> {
    if (client === null) throw new Error('no connection to the backend');
    return (await client.call('get_benchmark_houses', {})).houses as BenchmarkHouses;
}

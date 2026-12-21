/**
 * The names a field autocompletes against.
 *
 * `get_corpus` answers every list a form needs -- episode ids, batch tags, datasets, and the
 * houses within each dataset -- as one value, so the read is made once per connection and
 * handed to every field. The promise is cached rather than the lists, so several fields
 * mounting together share one call.
 *
 * Names alone, and no episode rows: a browser reading `list_episodes`' fragment per episode
 * spends tens of seconds on a corpus this size, and a suggestion list needs no more than the
 * name. A baked page has no socket and derives the same lists from its own index.
 *
 * A suggestion is a hint, not a constraint: the houses are those an episode names or that
 * carry materialized ground truth, and a form may still be given a house on neither list.
 */

import type {EpisodeClient} from './a11/client';
import {isBaked, listEpisodes, loadCorpusLists} from './source';
import type {CorpusLists, EpisodeOption, EpisodeRow} from './a11/types';

/** What the fields draw on. */
export interface Corpus {
    /** Every saved episode id, sorted. */
    episodeIds: string[];
    /** Every saved batch identifier, sorted. */
    tags: string[];
    /** Lightweight metadata for deciding whether a selection opens or creates. */
    episodesById: Map<string, EpisodeOption>;
    /** Every dataset with at least one episode, sorted. */
    datasets: string[];
    /** Houses by dataset, each sorted. */
    housesByDataset: Map<string, string[]>;
    /** Every house, whichever dataset it came from, sorted. */
    houses: string[];
}

/** How many rows a baked index is read with. */
const LIMIT = 5000;

const cached = new WeakMap<EpisodeClient, Promise<Corpus>>();
let bakedCorpus: Promise<Corpus> | null = null;

function sortedUnique(values: Iterable<string>): string[] {
    return [...new Set(values)].filter((value) => value !== '').sort();
}

/**
 * `get_corpus`'s lists, as the fields hold them.
 *
 * Every list is deduplicated: a house named once per episode arrives repeated, and
 * `@/components/Combobox` keys each suggestion on its own text.
 */
function fromLists(lists: CorpusLists): Corpus {
    const housesByDataset = new Map(
        Object.entries(lists.houses).map(([dataset, houses]) => [
            dataset,
            sortedUnique(houses),
        ]),
    );
    return {
        episodeIds: sortedUnique(lists.episode_ids),
        tags: sortedUnique(lists.tags),
        episodesById: new Map(lists.episodes.map((episode) => [episode.episode_id, episode])),
        datasets: sortedUnique(lists.datasets),
        housesByDataset,
        houses: sortedUnique(Object.values(lists.houses).flat()),
    };
}

/** The same lists, derived from a baked page's own index rows. */
function fromRows(episodes: EpisodeRow[]): Corpus {
    const housesByDataset = new Map<string, string[]>();
    for (const row of episodes) {
        const houses = housesByDataset.get(row.dataset) ?? [];
        houses.push(row.house);
        housesByDataset.set(row.dataset, houses);
    }
    return {
        episodeIds: sortedUnique(episodes.map((row) => row.episode_id)),
        tags: sortedUnique(episodes.map((row) => row.tag ?? '')),
        episodesById: new Map(
            episodes.map((row) => [
                row.episode_id,
                {
                    episode_id: row.episode_id,
                    dataset: row.dataset,
                    house: row.house,
                    seed: row.seed ?? 0,
                },
            ]),
        ),
        datasets: sortedUnique(episodes.map((row) => row.dataset)),
        housesByDataset: new Map(
            [...housesByDataset].map(([dataset, houses]) => [dataset, sortedUnique(houses)]),
        ),
        houses: sortedUnique(episodes.map((row) => row.house)),
    };
}

export const EMPTY_CORPUS: Corpus = {
    episodeIds: [],
    tags: [],
    episodesById: new Map(),
    datasets: [],
    housesByDataset: new Map(),
    houses: [],
};

/** The corpus, read once per client. */
export function readCorpus(client: EpisodeClient | null): Promise<Corpus> {
    if (isBaked()) {
        bakedCorpus ??= listEpisodes(null, {limit: LIMIT}).then(fromRows);
        return bakedCorpus;
    }
    if (client === null) return Promise.resolve(EMPTY_CORPUS);
    const open = cached.get(client);
    if (open !== undefined) return open;
    const reading = loadCorpusLists(client).then(fromLists);
    cached.set(client, reading);
    // A failed read leaves nothing to reuse, so the entry goes and a later field retries.
    reading.catch(() => cached.delete(client));
    return reading;
}

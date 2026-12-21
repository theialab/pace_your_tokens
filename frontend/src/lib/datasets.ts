import type {Benchmark, EpisodeRow} from './a11/types';

/** The public dataset name for an internal dataset identifier. */
export function displayDataset(dataset: string): string {
    return dataset === 'HM3D-Live' ? 'HM3D' : dataset;
}

/** Each benchmark's public name. */
export const BENCHMARK_NAMES: Record<Benchmark, string> = {
    hm3d: 'HM3D', goat: 'GOAT',
};

/** The benchmark a row was drawn from, or its public dataset name for a generated episode. */
export function episodeSource(row: Pick<EpisodeRow, 'benchmark' | 'dataset'>): string {
    return row.benchmark ? BENCHMARK_NAMES[row.benchmark] : displayDataset(row.dataset);
}

/** `episodeSource` with the benchmark's split. */
export function episodeSourceSplit(
    row: Pick<EpisodeRow, 'benchmark' | 'dataset' | 'benchmark_episode'>,
): string {
    return [episodeSource(row), row.benchmark_episode?.split].filter(Boolean).join(' ');
}

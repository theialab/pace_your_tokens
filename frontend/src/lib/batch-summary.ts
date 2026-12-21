import type {EpisodeType} from '@/components/Badges';
import type {EpisodeRow} from './a11/types';

/** The method a listing row was played by. */
export function episodeMode(row: EpisodeRow): EpisodeType {
    return row.type ?? 'agent-graph';
}

/**
 * A cache read's, a cache write's and an output token's price over the base input price, per
 * model, from each provider's rate card. A model with no cache-write rate prices writes at 1.
 */
const PRICE: Record<string, {cacheRead: number; cacheWrite?: number; output: number}> = {
    'claude-opus-5': {cacheRead: 0.1, cacheWrite: 1.25, output: 5},
    'claude-opus-5-5': {cacheRead: 0.05, cacheWrite: 1.25, output: 5},
    'claude-sonnet-5-5': {cacheRead: 0.05, cacheWrite: 1.25, output: 5},
    'gpt-6-astra': {cacheRead: 0.1, cacheWrite: 1.25, output: 5},
    'gpt-6-luna': {cacheRead: 0.1, cacheWrite: 1.25, output: 5},
    'gpt-6.1-sol': {cacheRead: 0.05, cacheWrite: 1.25, output: 5},
    // OpenAI's card: $1 input, $0.05 cached, $1.25 cache write (30-minute retention), $5 output per million.
    'gpt-6.1-terra': {cacheRead: 0.05, cacheWrite: 1.25, output: 5},
    // An fp8 card on OpenRouter (2026-11-12): $0.04 input, $0.0039 cached, $1.25 output per million.
    'qwen/qwen3.8-27b': {cacheRead: 0.0039 / 0.04, cacheWrite: 1, output: 1.25 / 0.04},
};

/**
 * An episode's token-equivalents, as the paper's tok. counts them: new input at 1, and cache reads, cache writes and
 * output, reasoning included, at the model's `PRICE`. A model the table does not price counts
 * every token at 1, and reads null where it read the cache.
 */
export function amortizedTokens(row: EpisodeRow): number | null {
    if (row.total_tokens == null) return null;
    const cached = row.cached_input_tokens ?? 0;
    const price = PRICE[row.model ?? ''];
    if (price === undefined) return cached === 0 ? row.total_tokens : null;
    return row.total_tokens - cached * (1 - price.cacheRead)
        + (row.cache_write_tokens ?? 0) * ((price.cacheWrite ?? 1) - 1)
        + (row.output_tokens ?? 0) * (price.output - 1);
}

/** Whether opening ruled a chained episode's subtask out, so the chain never offers it. */
export function unplayed(subtask: {skipped?: string | null}): boolean {
    return Boolean(subtask.skipped);
}

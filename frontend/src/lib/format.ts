/** Token counts with k and m suffixes, or an em dash for missing usage. */
export function tokenCount(tokens: number | null | undefined): string {
    if (tokens === null || tokens === undefined) return '—';
    if (tokens >= 1_000_000) return `${(tokens / 1_000_000).toFixed(1)}m`;
    if (tokens >= 1_000) return `${(tokens / 1_000).toFixed(1)}k`;
    return String(Number(tokens.toFixed(1)));
}

/** Seconds as the table reads them: under a minute to a tenth, above it as minutes. */
export function clock(seconds: number | null): string {
    if (seconds === null) return '—';
    if (seconds < 60) return `${seconds.toFixed(1)}s`;
    const whole = Math.round(seconds);
    return `${Math.floor(whole / 60)}m ${String(whole % 60).padStart(2, '0')}s`;
}

'use client';

/**
 * The episode list.
 *
 * Rows arrive from `list_episodes` over the socket, or from the page's own baked bundle where
 * it carries one. `@/lib/source` answers both the same way.
 *
 * The type column distinguishes annotated graphs and sensor graphs.
 */

import Link from 'next/link';
import {useEffect, useId, useState, type ReactNode} from 'react';

import {EpisodeTypeBadge, RunState, type EpisodeType} from '@/components/Badges';
import {useClient} from '@/lib/a11/provider';
import {amortizedTokens, episodeMode} from '@/lib/batch-summary';
import {displayDataset, episodeSource} from '@/lib/datasets';
import {clock, tokenCount} from '@/lib/format';
import {episodeHref, isBaked, listEpisodes} from '@/lib/source';
import type {EpisodeRow} from '@/lib/a11/types';

/**
 * A field the backend leaves at its default, and so omits.
 *
 * `exclude_if` drops a field sitting at its default from the JSON, so an absent one arrives as
 * `undefined` rather than `null`. Every read of `found_step` and `search_target` goes through
 * here, since `=== null` alone lets `undefined` past.
 */
function orNull<T>(value: T | null | undefined): T | null {
    return value ?? null;
}

/** One unit-interval score, or an em dash before it can be measured. */
function score(value: number | null | undefined): string {
    const measured = orNull(value);
    return measured === null ? '—' : measured.toFixed(3);
}

/** One success indicator as a per-episode rate. */
function success(value: number | null | undefined): string {
    const measured = orNull(value);
    return measured === null ? '—' : `${(measured * 100).toFixed(0)}%`;
}

/** Metres walked, or an em dash where none were recorded. */
function metres(value: number | null | undefined): string {
    const measured = orNull(value);
    return measured === null ? '—' : `${measured.toFixed(1)} m`;
}

/** The local calendar date represented by an epoch timestamp in seconds. */
function localDate(timestamp: number): string {
    const date = new Date(timestamp * 1000);
    const year = date.getFullYear();
    const month = String(date.getMonth() + 1).padStart(2, '0');
    const day = String(date.getDate()).padStart(2, '0');
    return `${year}-${month}-${day}`;
}

type SortColumn = 'episode' | 'method' | 'house' | 'model' |
    'steps' | 'toolCalls' |
    'sr' | 'spl' | 'tl' | 'time' | 'tokens' |
    'instruction' | 'state';
type SortDirection = 'asc' | 'desc';

function sortValue(row: EpisodeRow, column: SortColumn): string | number | null {
    switch (column) {
        case 'episode': return row.episode_id;
        case 'method': return `${episodeMode(row)}${row.model ?? ''}`;
        case 'house': return `${row.house} ${row.dataset}`;
        case 'model': return row.model ?? null;
        case 'steps': return row.steps;
        case 'toolCalls': return row.tool_calls;
        case 'sr': return row.sr ?? null;
        case 'spl': return row.spl ?? null;
        case 'tl': return row.tl ?? null;
        case 'time': return row.elapsed_s ?? null;
        case 'tokens': return amortizedTokens(row);
        case 'instruction': return row.goal ?? row.instruction ?? null;
        case 'state': return row.run_state;
    }
}

function compareRows(
    left: EpisodeRow, right: EpisodeRow, column: SortColumn, direction: SortDirection,
): number {
    const a = sortValue(left, column);
    const b = sortValue(right, column);
    if (a === null) return b === null ? 0 : 1;
    if (b === null) return -1;
    const order = typeof a === 'number' && typeof b === 'number'
        ? a - b : String(a).localeCompare(String(b), undefined, {numeric: true});
    return direction === 'asc' ? order : -order;
}

/** One table field with the definition shown on pointer hover or keyboard focus. */
function ColumnHeading({
    children,
    definition,
    align = 'left',
    tooltipSide = align,
    last = false,
    underlined = true,
    sort,
}: {
    children: ReactNode;
    definition: string;
    align?: 'left' | 'right';
    tooltipSide?: 'left' | 'right';
    last?: boolean;
    /** Whether the label is dotted; a label that dots its own lines passes false. */
    underlined?: boolean;
    sort?: {direction: SortDirection | null; onSort: () => void};
}) {
    const tooltipId = useId();
    return (
        <th
            aria-sort={sort ? sort.direction === 'asc' ? 'ascending'
                : sort.direction === 'desc' ? 'descending' : 'none' : undefined}
            className={
                `whitespace-nowrap py-2 align-bottom font-normal ${align === 'right' ? 'text-right' : 'text-left'}` +
                (last ? '' : ' pr-2 2xl:pr-4')
            }
        >
            <span
                className={'group relative inline-flex max-w-full cursor-help outline-none' +
                    (underlined ? ' border-b border-dotted border-muted/70' : '')}
                tabIndex={sort ? undefined : 0}
                aria-describedby={sort ? undefined : tooltipId}
            >
                {sort ? (
                    <button type="button" onClick={sort.onSort} aria-describedby={tooltipId}
                        className="inline-flex items-center gap-1 hover:text-ink focus-visible:outline focus-visible:outline-1">
                        {children}
                        <span aria-hidden="true" className="text-tiny">
                            {sort.direction === 'asc' ? '↑' : sort.direction === 'desc' ? '↓' : '↕'}
                        </span>
                    </button>
                ) : children}
                <span
                    id={tooltipId}
                    role="tooltip"
                    className={
                        'pointer-events-none invisible absolute top-full z-30 mt-2 w-max whitespace-normal ' +
                        'max-w-[min(18rem,calc(100vw-2rem))] ' +
                        'tip px-2.5 py-2 text-left text-tiny ' +
                        'font-normal leading-relaxed opacity-0 transition ' +
                        'group-hover:visible group-hover:opacity-100 group-focus:visible ' +
                        'group-focus:opacity-100 group-focus-within:visible ' +
                        'group-focus-within:opacity-100 ' +
                        (tooltipSide === 'right' ? 'right-0' : 'left-0')
                    }
                >
                    {definition}
                </span>
            </span>
        </th>
    );
}

export function EpisodeTable({
    fromDate,
    benchmark,
    tag,
    type,
    state,
    rows: providedRows,
    sortable = false,
}: {
    /** Keep only episodes last updated on or after this local calendar date. */
    fromDate?: string;
    /** Keep only rows with this `episodeSource`. */
    benchmark?: string;
    /** Keep only episodes created by this batch run. */
    tag?: string;
    /** Keep only rows played in this environment mode. */
    type?: EpisodeType;
    /** Keep only rows in this run state. */
    state?: EpisodeRow['run_state'];
    /** Rows already loaded by a parent page. */
    rows?: EpisodeRow[];
    /** Show sorting controls for a supplied list of runs. */
    sortable?: boolean;
}) {
    const {client, error} = useClient();
    const [rows, setRows] = useState<EpisodeRow[]>([]);
    const [failure, setFailure] = useState<string | null>(null);
    const [sort, setSort] = useState<{column: SortColumn; direction: SortDirection} | null>(null);

    function sortFor(column: SortColumn) {
        if (!sortable) return undefined;
        return {
            direction: sort?.column === column ? sort.direction : null,
            onSort: () => setSort((current) => ({
                column,
                direction: current?.column === column && current.direction === 'asc'
                    ? 'desc' : 'asc',
            })),
        };
    }

    useEffect(() => {
        if (providedRows !== undefined || !isBaked() && client === null) return;
        let live = true;
        setRows([]);
        listEpisodes(client, {tag})
            .then((loaded) => {
                if (live) setRows(loaded);
            })
            .catch((thrown: unknown) => {
                if (live) setFailure(thrown instanceof Error ? thrown.message : String(thrown));
            });
        return () => {
            live = false;
        };
    }, [client, tag, providedRows]);

    if (providedRows === undefined && !isBaked() && error !== null) return <Problem text={error} />;
    if (providedRows === undefined && failure !== null) return <Problem text={failure} />;
    if (providedRows === undefined && !isBaked() && client === null) {
        return <p className="text-muted">connecting...</p>;
    }

    const listed = providedRows ?? rows;
    const fromSelectedDate =
        fromDate === undefined
            ? listed
            : listed.filter((row) => localDate(row.updated_at) >= fromDate);
    const matched = fromSelectedDate.filter((row) =>
        (benchmark === undefined || episodeSource(row) === benchmark) &&
        (type === undefined || episodeMode(row) === type));
    const kept =
        state === undefined ? matched : matched.filter((row) => row.run_state === state);
    const ordered = sort && sortable
        ? kept.slice().sort((a, b) => compareRows(a, b, sort.column, sort.direction))
        : kept;
    return (
        <div className="overflow-x-auto">
        <table className="w-full border-collapse text-tiny 2xl:text-[13px]">
            <thead className="font-semibold text-muted">
                <tr className="border-b border-rule text-left">
                    <ColumnHeading sort={sortFor('episode')} definition="The saved run identifier. Select it to open the episode dashboard.">
                        episode
                    </ColumnHeading>
                    <ColumnHeading sort={sortFor('method')} definition="Graph uses annotated rooms. Graph-3D builds from sensors.">
                        {sortable ? 'method' : 'type'}
                    </ColumnHeading>
                    <ColumnHeading sort={sortFor('state')} definition="Running means the saved status is active. Done means the episode called finish. Failed means it stopped without finish.">
                        state
                    </ColumnHeading>
                    <ColumnHeading sort={sortFor('house')} definition="The dataset and house explored by this episode.">
                        house
                    </ColumnHeading>
                    <ColumnHeading sort={sortFor('model')} definition="The model reported by the latest stored interaction.">
                        model
                    </ColumnHeading>
                    <ColumnHeading
                        align="right"
                        sort={sortFor('steps')} definition="Robot actions for a live episode: 0.25 m forward, 30° turn, 30° look up or down, and the stop. Gameplay steps for a graph episode."
                    >
                        steps
                    </ColumnHeading>
                    <ColumnHeading
                        align="right"
                        sort={sortFor('toolCalls')} definition="Tool calls requested by the model, including refused and read-only calls."
                    >
                        <span className="whitespace-nowrap">tool calls</span>
                    </ColumnHeading>
                    <ColumnHeading
                        align="right"
                        sort={sortFor('sr')} definition="Success Rate for any acceptable object. It is 100% when the final pose is within 1 metre of an observed target instance. Higher is better."
                    >
                        SR↑
                    </ColumnHeading>
                    <ColumnHeading
                        align="right"
                        sort={sortFor('spl')} definition="SPL: success at any acceptable object, using the shortest path from the start to the closest instance as the optimal path. Higher is better."
                    >
                        SPL↑
                    </ColumnHeading>
                    <ColumnHeading
                        align="right"
                        sort={sortFor('tl')} definition="Trajectory Length: total navigation distance walked, in metres. Lower is better for a successful route."
                    >
                        TL↓
                    </ColumnHeading>
                    <ColumnHeading
                        align="right"
                        sort={sortFor('time')} definition="Wall-clock time from the first recorded call to the last."
                    >
                        time
                    </ColumnHeading>
                    <ColumnHeading
                        align="right"
                        sort={sortFor('tokens')} definition="Token-equivalents: each token weighed by its price relative to an uncached input token of the same model. Lower is better. An em dash means usage is missing or the model has no rate card."
                    >
                        tok.↓
                    </ColumnHeading>
                    <ColumnHeading last sort={sortFor('instruction')} definition="The goal category the playing model searches for, or the instruction where the episode binds no goal.">
                        goal
                    </ColumnHeading>
                </tr>
            </thead>
            <tbody>
                {ordered.map((row) => (
                    <tr key={row.episode_id} className="border-b border-rule/60">
                        <td className="max-w-[18rem] truncate py-1.5 pr-2 2xl:pr-4" title={row.episode_id}>
                            <Link
                                className="text-link underline-offset-2 hover:underline"
                                href={episodeHref(row.episode_id)}
                            >
                                {row.episode_id}
                            </Link>
                        </td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-muted 2xl:pr-4">
                            <EpisodeTypeBadge type={episodeMode(row)} />
                        </td>
                        <td className="whitespace-nowrap py-1.5 pr-2 2xl:pr-4">
                            <RunState state={row.run_state} />
                        </td>
                        <td
                            className="whitespace-nowrap py-1.5 pr-2 text-muted 2xl:pr-4"
                            title={`${displayDataset(row.dataset)}/${row.house}`}
                        >
                            {displayDataset(row.dataset)}/{row.house}
                        </td>
                        <td
                            className="whitespace-nowrap py-1.5 pr-2 text-muted 2xl:pr-4"
                            title={row.model ?? undefined}
                        >
                            {row.model ?? '—'}
                        </td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-right tabular-nums 2xl:pr-4">{row.steps}</td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-right tabular-nums 2xl:pr-4">
                            {row.tool_calls}
                        </td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-right tabular-nums 2xl:pr-4">{success(row.sr)}</td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-right tabular-nums 2xl:pr-4">{score(row.spl)}</td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-right tabular-nums 2xl:pr-4">{metres(row.tl)}</td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-right tabular-nums text-muted 2xl:pr-4">
                            {clock(orNull(row.elapsed_s))}
                        </td>
                        <td className="whitespace-nowrap py-1.5 pr-2 text-right tabular-nums text-ink 2xl:pr-4">
                            {tokenCount(amortizedTokens(row))}
                        </td>
                        <td
                            className="max-w-[24rem] truncate py-1.5 text-muted"
                            title={row.instruction ?? undefined}
                        >
                            {row.goal || row.instruction || '—'}
                        </td>
                    </tr>
                ))}
            </tbody>
        </table>
        </div>
    );
}

function Problem({text}: {text: string}) {
    return (
        <p className="border border-declined/40 bg-panel px-3 py-2 text-declined" role="alert">
            {text}
        </p>
    );
}

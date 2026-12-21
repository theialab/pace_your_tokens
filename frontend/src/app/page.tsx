'use client';

/**
 * The episode index: every saved episode, filterable by type, benchmark (GOAT or HM3D), date and
 * state.
 */

import {useState} from 'react';

import Link from 'next/link';

import {EPISODE_TYPES, isEpisodeType} from '@/components/Badges';
import {Combobox} from '@/components/Combobox';
import {EpisodeTable} from '@/components/EpisodeTable';
import {PlayMark} from '@/components/PlayMark';
import {useClient} from '@/lib/a11/provider';
import {BENCHMARK_NAMES} from '@/lib/datasets';
import {methodStyle} from '@/lib/methods';
import {isBaked} from '@/lib/source';

/** The methods a live page launches, in button order. */
const LIVE_METHODS = ['agent-graph', 'agent-unpaced', 'agent-geometric'] as const;

export default function EpisodesPage() {
    const {url} = useClient();
    // These narrow what exists rather than configure the page. Keeping them transient ensures
    // returning to the index always starts from the complete episode list.
    const [benchmark, setBenchmark] = useState('');
    const [state, setState] = useState('');
    const [episodeType, setEpisodeType] = useState('');
    const [fromDate, setFromDate] = useState('');
    const benchmarks = Object.values(BENCHMARK_NAMES);

    return (
        <main className="paper index min-h-screen w-full px-4 py-8 sm:px-6">
            <header className="mb-5 flex flex-wrap items-baseline justify-between gap-x-6 gap-y-1">
                <h1 className="font-serif text-[1.75rem] font-semibold leading-tight">Episodes index and demo</h1>
                <span className="ct">
                    {isBaked() ? (
                        'exported page, data baked in'
                    ) : (
                        <>
                            served from <span className="text-ink">{url}</span>
                        </>
                    )}
                </span>
            </header>
            <div className="mb-6 flex flex-wrap items-start gap-x-10 gap-y-4">
                <form
                    className="flex flex-wrap items-start gap-x-4 gap-y-3"
                    onSubmit={(event) => event.preventDefault()}
                >
                    <Combobox
                        label="type"
                        value={episodeType}
                        onChange={setEpisodeType}
                        options={[...EPISODE_TYPES]}
                        placeholder="all"
                        width="w-44"
                        stacked
                    />
                    <Combobox
                        label="state"
                        value={state}
                        onChange={setState}
                        options={['running', 'done', 'failed']}
                        placeholder="all"
                        width="w-32"
                        stacked
                    />
                    <Combobox
                        label="benchmark"
                        value={benchmark}
                        onChange={setBenchmark}
                        options={benchmarks}
                        placeholder="all"
                        width="w-32"
                        stacked
                    />
                    <label className="block space-y-0.5">
                        <span className="ct">from date</span>
                        <input
                            className="block w-40 border border-border bg-raised px-2 py-1 text-ink"
                            type="date"
                            value={fromDate}
                            onChange={(event) => setFromDate(event.target.value)}
                        />
                    </label>
                </form>
                {isBaked() ? null : (
                    <nav className="ml-auto space-y-0.5" aria-label="play demo">
                        <span className="ct">play demo</span>
                        <div className="flex flex-wrap justify-end gap-2">
                            {LIVE_METHODS.map((method) => (
                                <Link
                                    key={method}
                                    className="method-play"
                                    style={methodStyle(method)}
                                    href={`/play/${method}`}
                                    title={`launch an episode as ${method} and watch it live`}
                                >
                                    <PlayMark /> {method}
                                </Link>
                            ))}
                        </div>
                    </nav>
                )}
            </div>
            <EpisodeTable
                fromDate={fromDate || undefined}
                benchmark={benchmark.trim() || undefined}
                type={
                    isEpisodeType(episodeType)
                        ? episodeType
                        : undefined
                }
                state={
                    state.trim() === 'running'
                        ? 'running'
                        : state.trim() === 'done'
                          ? 'finished'
                          : state.trim() === 'failed'
                            ? 'abrupted'
                            : undefined
                }
            />
        </main>
    );
}

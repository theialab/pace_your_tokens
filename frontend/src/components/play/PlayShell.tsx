'use client';

/**
 * The frame the episode dashboard is drawn in.
 *
 * A topbar names the page, carries its `actions` and links back to the index. An alert strip
 * carries refusals, the timeline runs under it, and the columns below scroll on their own, each
 * under its heading.
 */

import Link from 'next/link';
import type {ReactNode} from 'react';

import type {EpisodeType} from '@/components/Badges';
import {methodStyle} from '@/lib/methods';
import {indexHref} from '@/lib/source';

export function PlayShell({
    title,
    titleType,
    alerts = [],
    actions,
    timeline,
    columns,
}: {
    title: string;
    /** Episode mode whose title colour the heading carries. */
    titleType?: EpisodeType;
    /** Whatever refused, one line each. Empty entries are dropped. */
    alerts?: (string | null | undefined)[];
    /** Buttons for the whole page, set before the index link. */
    actions?: ReactNode;
    /** The scrubber, pinned above the columns. */
    timeline?: ReactNode;
    /** The columns, each a `.col` holding its own heading and scrolling body. */
    columns: ReactNode;
}) {
    const raised = alerts.filter((line): line is string => !!line);
    return (
        <main className="shell flex h-screen flex-col">
            <header className="topbar">
                <div className="flex w-full items-center gap-3">
                    <h1
                        className={titleType === undefined ? undefined : 'episode-play-title'}
                        style={titleType === undefined ? undefined : methodStyle(titleType)}
                    >
                        {title}
                    </h1>
                    <p className="ml-auto flex items-center gap-6">
                        {actions}
                        <Link
                            className="tb-btn"
                            href={indexHref()}
                            title="back to the episode index"
                        >
                            ← episodes index
                        </Link>
                    </p>
                </div>
            </header>
            {raised.map((line) => (
                <p className="alertbar" role="alert" key={line}>
                    {line}
                </p>
            ))}
            {timeline !== undefined ? <div className="timeline">{timeline}</div> : null}
            <div className="columns">{columns}</div>
        </main>
    );
}

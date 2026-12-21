'use client';

/**
 * Hold one connection for the whole page.
 *
 * A session is a socket and a node map; opening a second one per component would give each
 * its own. `A11Provider` acquires one on mount and releases it on unmount, and `useClient`
 * hands it out along with whatever went wrong opening it. A page built with its data baked in
 * opens none, and `client` stays null.
 *
 * The session lives in a module-level map keyed by URL, under a mount count. A release
 * schedules the half-close `REAP_DELAY_MS` later, and an acquire before that cancels it.
 * React Strict Mode's mount/unmount/mount and an HMR reload both land inside that window, so
 * a remount reuses the open session and a served action mid-write keeps its peer.
 */

import {createContext, useContext, useEffect, useState, type ReactNode} from 'react';

import {isBaked} from '../source';
import {EpisodeClient, serverUrl} from './client';

interface Connection {
    client: EpisodeClient | null;
    error: string | null;
    url: string;
}

const ConnectionContext = createContext<Connection>({client: null, error: null, url: ''});

/** How long a released session stays open, waiting for a remount to claim it. */
const REAP_DELAY_MS = 2_000;

interface Held {
    session: Promise<EpisodeClient>;
    mounts: number;
    reap: ReturnType<typeof setTimeout> | null;
}

const held = new Map<string, Held>();

function acquire(url: string): Promise<EpisodeClient> {
    const open = held.get(url);
    if (open) {
        if (open.reap !== null) {
            clearTimeout(open.reap);
            open.reap = null;
        }
        open.mounts += 1;
        return open.session;
    }
    const session = EpisodeClient.connect(url);
    const fresh: Held = {session, mounts: 1, reap: null};
    held.set(url, fresh);
    // A rejected connect leaves nothing to reuse, so the entry goes and a later mount retries.
    session.catch(() => {
        if (held.get(url) === fresh) held.delete(url);
    });
    return session;
}

function release(url: string): void {
    const open = held.get(url);
    if (!open) return;
    open.mounts -= 1;
    if (open.mounts > 0) return;
    open.reap = setTimeout(() => {
        if (held.get(url) !== open || open.mounts > 0) return;
        held.delete(url);
        open.session.then((client) => client.close()).catch(() => undefined);
    }, REAP_DELAY_MS);
}

export function A11Provider({children}: {children: ReactNode}) {
    const url = serverUrl();
    const [connection, setConnection] = useState<Connection>({client: null, error: null, url});

    useEffect(() => {
        // A baked page answers every read from its own bundle, so it opens no socket.
        if (isBaked()) return;
        let live = true;
        acquire(url)
            .then((client) => {
                if (live) setConnection({client, error: null, url});
            })
            .catch((error: unknown) => {
                if (live) {
                    setConnection({
                        client: null,
                        error: error instanceof Error ? error.message : String(error),
                        url,
                    });
                }
            });
        return () => {
            live = false;
            release(url);
        };
    }, [url]);

    return <ConnectionContext.Provider value={connection}>{children}</ConnectionContext.Provider>;
}

export function useClient(): Connection {
    return useContext(ConnectionContext);
}

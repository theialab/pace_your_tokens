/**
 * The entry point of the exported page.
 *
 * One HTML file holds this bundle, the stylesheet and one episode's data, so the page renders
 * the same components the served app does with no Next runtime, no router and no socket. The
 * index page shows the episode table; an episode page shows that episode.
 *
 * Which one is decided by `globalThis.__A11_PAGE__`, stamped in by `scripts/export_site.py`.
 */

import {StrictMode} from 'react';
import {createRoot} from 'react-dom/client';

import {EpisodeTable} from '@/components/EpisodeTable';
import {EpisodeView} from '@/components/EpisodeView';

import '../app/globals.css';

function Index() {
    return (
        <main>
            <header className="mb-6">
                <h1 className="text-base">episodes</h1>
                <p className="text-muted">exported page, data baked in</p>
            </header>
            <EpisodeTable />
        </main>
    );
}

const episodeId = (globalThis as {__A11_PAGE__?: string}).__A11_PAGE__;
const mount = document.getElementById('root');
if (mount !== null) {
    createRoot(mount).render(
        <StrictMode>{episodeId === undefined ? <Index /> : <EpisodeView episodeId={episodeId} />}</StrictMode>,
    );
}

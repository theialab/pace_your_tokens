/**
 * The `/episodes/<id>` route, over `EpisodeView`.
 *
 * The view is its own component because the self-contained export mounts it directly, with no
 * router: see `src/export/standalone.tsx`.
 */

import type {Metadata} from 'next';

import {EpisodeView} from '@/components/EpisodeView';

interface Props {
    params: Promise<{id: string}>;
}

export async function generateMetadata({params}: Props): Promise<Metadata> {
    return {title: decodeURIComponent((await params).id)};
}

export default async function EpisodePage({params}: Props) {
    return <EpisodeView episodeId={decodeURIComponent((await params).id)} />;
}

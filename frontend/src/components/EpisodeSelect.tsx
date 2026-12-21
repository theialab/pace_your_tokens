'use client';

/**
 * The topbar's episode field: type to narrow, take a suggestion to go there.
 *
 * A dropdown of every episode is unreadable at corpus size, so this autocompletes instead.
 * Taking a suggestion routes to that episode's own page, which keeps the address bar naming
 * the episode on screen. A baked page carries one episode and no list, so it renders nothing.
 */

import {useRouter} from 'next/navigation';
import {useEffect, useState} from 'react';

import {Combobox} from '@/components/Combobox';
import {useClient} from '@/lib/a11/provider';
import {EMPTY_CORPUS, readCorpus, type Corpus} from '@/lib/corpus';
import {episodeHref, isBaked} from '@/lib/source';

export function EpisodeSelect({episodeId}: {episodeId: string}) {
    const {client} = useClient();
    const router = useRouter();
    const [corpus, setCorpus] = useState<Corpus>(EMPTY_CORPUS);
    const [typed, setTyped] = useState(episodeId);

    useEffect(() => setTyped(episodeId), [episodeId]);

    useEffect(() => {
        if (isBaked()) return;
        let live = true;
        readCorpus(client)
            .then((read) => {
                if (live) setCorpus(read);
            })
            .catch(() => undefined);
        return () => {
            live = false;
        };
    }, [client]);

    if (isBaked()) return null;
    return (
        <Combobox
            label="episode"
            value={typed}
            onChange={setTyped}
            options={corpus.episodeIds}
            width="w-72"
            onPick={(chosen) => router.push(episodeHref(chosen))}
        />
    );
}

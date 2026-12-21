'use client';

/**
 * Run one play call and fold what it emits into view state.
 *
 * The call streams the model's prose, its reasoning and every child action's log line. A page
 * reads the rest of the run from the record it writes, so only the log is kept, to learn the
 * episode id and whether the call waits for the perception service, and the summary that ends
 * the call. Bursts are batched into one render.
 */

import {useCallback, useEffect, useRef, useState} from 'react';

import type {LlmChoice, PlayEvent} from '@/lib/a11/client';
import {useClient} from '@/lib/a11/provider';
import type {NewEpisode, PlayRequest, PlaySummary} from '@/lib/a11/types';

/** Event-render delay in milliseconds, batching a round's log lines. */
const FLUSH_MS = 200;

/** The name `play_episode` gives the episode it opened, in its opening log line. */
const OPENED = /\bplay_episode (\S+?)(?::| round| failed| done)/;
/** The lines `play_episode` brackets its wait for the perception service with. */
const PERCEPTION_STARTING = /\bplay_episode \S+ starting perception\b/;
const PERCEPTION_READY = /\bplay_episode \S+ perception ready\b/;

export interface PlayStream {
    running: boolean;
    failure: string | null;
    /** The episode the call opened, known from its first log line. */
    episodeId: string | null;
    /** Whether the call waits for the perception service to load its models. */
    startingPerception: boolean;
    summary: PlaySummary | null;
    start: (
        action: string,
        request: PlayRequest,
        opening: NewEpisode,
        llm: LlmChoice,
    ) => Promise<void>;
    stop: () => void;
}

export function usePlayStream(): PlayStream {
    const {client} = useClient();
    const [running, setRunning] = useState(false);
    const [failure, setFailure] = useState<string | null>(null);
    const [episodeId, setEpisodeId] = useState<string | null>(null);
    const [startingPerception, setStartingPerception] = useState(false);
    const [summary, setSummary] = useState<PlaySummary | null>(null);
    const live = useRef<AsyncGenerator<PlayEvent, void, void> | null>(null);
    const cancellation = useRef<AbortController | null>(null);

    useEffect(
        () => () => {
            cancellation.current?.abort();
            void live.current?.return();
        },
        [],
    );

    const stop = useCallback((): void => {
        cancellation.current?.abort();
        void live.current?.return();
    }, []);

    const start = useCallback(
        async (
            action: string,
            request: PlayRequest,
            opening: NewEpisode,
            llm: LlmChoice,
        ): Promise<void> => {
            if (client === null || running) return;
            setFailure(null);
            setEpisodeId(null);
            setStartingPerception(false);
            setSummary(null);
            setRunning(true);
            const controller = new AbortController();
            cancellation.current = controller;
            const events = client.play(request, opening, llm, controller.signal, action);
            live.current = events;
            let named: string | null = null;
            let starting = false;
            let ended: PlaySummary | null = null;
            let flush: ReturnType<typeof setTimeout> | null = null;
            const settle = (): void => {
                flush = null;
                if (named !== null) setEpisodeId(named);
                setStartingPerception(starting);
                if (ended !== null) setSummary(ended);
            };
            try {
                for await (const event of events) {
                    if (event.kind === 'log') {
                        if (named === null) named = OPENED.exec(event.line.text)?.[1] ?? null;
                        if (PERCEPTION_STARTING.test(event.line.text)) starting = true;
                        if (PERCEPTION_READY.test(event.line.text)) starting = false;
                    }
                    if (event.kind === 'summary') ended = event.summary;
                    if (flush === null) flush = setTimeout(settle, FLUSH_MS);
                }
            } catch (problem) {
                if (!controller.signal.aborted) {
                    setFailure(problem instanceof Error ? problem.message : String(problem));
                }
            } finally {
                if (flush !== null) clearTimeout(flush);
                starting = false;
                settle();
                live.current = null;
                if (cancellation.current === controller) cancellation.current = null;
                setRunning(false);
            }
        },
        [client, running],
    );

    return {running, failure, episodeId, startingPerception, summary, start, stop};
}

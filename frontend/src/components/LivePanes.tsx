'use client';

/**
 * Draw a live episode's map and sensors.
 *
 * `LiveMap` reads geometry and derives fog from the scrubbed trail; the survey
 * `navigation_state` returns supplies its frontiers.
 */

import {useEffect, useState} from 'react';

import {LiveMap} from '@/components/LiveMap';
import {SensorStrip} from '@/components/SensorPane';
import {useClient} from '@/lib/a11/provider';
import {readEpisode, readFrames} from '@/lib/live/client';
import type {LiveSurvey, Subtask} from '@/lib/a11/types';
import type {ReplayFrame} from '@/lib/replay';

const NO_SUBTASKS: readonly Subtask[] = [];

export function LivePanes({
    episodeId,
    frame,
    /** Re-read the survey when this changes. A play passes its step count. */
    revision = 0,
    subtasks = NO_SUBTASKS,
    lastStep = false,
}: {
    episodeId: string;
    frame: ReplayFrame;
    /** A chained episode's subtasks, whose stops the map pins once closed. */
    subtasks?: readonly Subtask[];
    /** Whether the frame is the replay's last step, where the final subtask's stop shows. */
    lastStep?: boolean;
    revision?: number;
}) {
    const {client} = useClient();
    const [loaded, setSurvey] = useState<{episodeId: string; survey: LiveSurvey | null} | null>(null);
    const survey = loaded?.episodeId === episodeId ? loaded.survey : null;
    const [frames, setFrames] = useState<{
        episodeId: string;
        capture: number;
        colour?: Uint8Array;
        depth?: Uint8Array;
    } | null>(null);

    // The frames of whichever step the scrubber stands on. A step that took no capture keeps
    // the strip of the last one that did, which is what the body was looking at.
    const capture = frame.capture;
    useEffect(() => {
        if (client === null || capture === 0) return;
        let live = true;
        readFrames(client, episodeId, capture)
            .then((held) => {
                if (live) setFrames({episodeId, capture, ...held});
            })
            .catch(() => undefined);
        return () => {
            live = false;
        };
    }, [client, episodeId, capture]);

    useEffect(() => {
        if (client === null) return;
        let live = true;
        readEpisode(client, episodeId)
            .then((state) => {
                if (live) setSurvey({episodeId, survey: state.survey});
            })
            .catch(() => undefined);
        return () => {
            live = false;
        };
    }, [client, episodeId, revision]);

    const sensors =
        frames !== null &&
        capture > 0 &&
        frames.capture === capture &&
        frames.episodeId === episodeId ? (
            <div>
                <SensorStrip
                    capture={frames.capture}
                    colour={frames.colour}
                    depth={frames.depth}
                    note={
                        <span className="ml-2 text-muted">
                            step {frame.captureStep}
                            {frame.captureStep !== frame.step ? `, held at step ${frame.step}` : ''}
                        </span>
                    }
                />
            </div>
        ) : null;

    return (
        <>
            <section className="col">
                <h2 className="colh"><span>Robot camera</span></h2>
                <div className="body">
                    {sensors ?? <p className="text-muted">no capture yet.</p>}
                </div>
            </section>
            <section className="col">
                <h2 className="colh"><span>Walk so far and the goal</span></h2>
                <div className="flex min-h-0 flex-1 flex-col">
                <LiveMap
                    key={episodeId}
                    episodeId={episodeId}
                    frame={frame}
                    subtasks={subtasks}
                    lastStep={lastStep}
                    frontiers={survey?.openings}
                    frontierColour={survey?.frontier_colour}
                />
                </div>
            </section>
        </>
    );
}

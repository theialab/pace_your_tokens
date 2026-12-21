'use client';

/**
 * What the model was shown: an image task's goal picture, and a round turn's text beside the
 * semantic map or camera frame it carried.
 *
 * The text is the conversation's own. The archived semantic maps pair, in order, with the
 * round turns carrying a PNG, as `get_model_maps` pairs them. A camera frame is read back as
 * the colour frame of the latest capture that rendered one when the turn was built. Images
 * read the backend; an exported page shows the text alone.
 */

import {useEffect, useState} from 'react';

import {useClient} from '@/lib/a11/provider';
import {toDataUrl} from '@/lib/a11/imageBytes';
import {BlockKind, type PresentationTurn, type Subtask} from '@/lib/a11/types';
import {readFrames} from '@/lib/live/client';
import {isBaked, loadGoalImage, loadModelMaps} from '@/lib/source';


/** Every archived round-turn map of the episode, in order; null while they are read. */
export function useRoundMaps(episodeId: string): Uint8Array[] | null {
    const {client} = useClient();
    const [held, setHeld] = useState<{episodeId: string; maps: Uint8Array[]} | null>(null);
    useEffect(() => {
        if (client === null || isBaked()) return;
        let live = true;
        loadModelMaps(client, episodeId)
            .then((maps) => {
                if (live) {
                    setHeld({
                        episodeId,
                        maps: maps.filter((one) => one.action === 'round').map((one) => one.map),
                    });
                }
            })
            .catch(() => {
                if (live) setHeld({episodeId, maps: []});
            });
        return () => {
            live = false;
        };
    }, [client, episodeId]);
    if (isBaked()) return [];
    return held?.episodeId === episodeId ? held.maps : null;
}

/** Whether `turn` carried a PNG, which is a semantic map. */
export function carriesMap(turn: PresentationTurn): boolean {
    return turn.blocks.some((block) =>
        block.kind === BlockKind.IMAGE && block.mime_type === 'image/png');
}

/** The text a round turn carried: pose, budget, areas, frontiers, and a task where it opens. */
export function roundTurnText(turn: PresentationTurn): string {
    return turn.blocks
        .filter((block) => block.kind === BlockKind.TEXT)
        .map((block) => block.text)
        .join('\n')
        .trim();
}

/**
 * The colour frame of the latest of `capture` captures that rendered one, read once
 * `enabled` holds; null while reading or where none is read.
 */
function useCaptureFrame(
    episodeId: string, capture: number | null, enabled: boolean,
): Uint8Array | null {
    const {client} = useClient();
    const [held, setHeld] = useState<{key: string; frame: Uint8Array | null} | null>(null);
    const key = `${episodeId}/${capture}`;
    useEffect(() => {
        if (!enabled || client === null || capture === null || capture === 0) return;
        let live = true;
        (async () => {
            for (let sequence = capture; sequence > 0 && live; sequence -= 1) {
                const {colour} = await readFrames(client, episodeId, sequence);
                if (colour !== undefined) return colour;
            }
            return null;
        })()
            .then((frame) => {
                if (live) setHeld({key, frame});
            })
            .catch(() => {
                if (live) setHeld({key, frame: null});
            });
        return () => {
            live = false;
        };
    }, [client, episodeId, capture, enabled, key]);
    return held?.key === key ? held.frame : null;
}

/**
 * The turn one round answered: a thumbnail of its map or camera frame, which enlarges on
 * click, and its text.
 *
 * `map` is the archived map paired with the turn; `capture` the captures taken when the turn
 * was built, given where the turn carried the camera frame.
 */
export function RoundTurnBody({
    episodeId,
    turn,
    map,
    capture,
}: {
    episodeId: string;
    turn: PresentationTurn;
    map: Uint8Array | undefined;
    capture: number | null;
}) {
    const frame = useCaptureFrame(episodeId, capture, map === undefined);
    const [large, setLarge] = useState(false);
    const image = map !== undefined
        ? {src: toDataUrl(map, 'image/png'), alt: 'the semantic map this turn carried', pixelated: true}
        : frame !== null
            ? {src: toDataUrl(frame, 'image/jpeg'), alt: 'the camera frame this turn carried', pixelated: false}
            : null;
    return (
        <div className="flex gap-2 px-2.5 py-2 text-tiny">
            {image !== null ? (
                <button
                    type="button"
                    title="enlarge"
                    onClick={() => setLarge(true)}
                    className="flex-shrink-0 self-start"
                >
                    {/* eslint-disable-next-line @next/next/no-img-element -- a data URI */}
                    <img
                        src={image.src}
                        alt={image.alt}
                        className={
                            'block h-auto w-24 border border-rule bg-panel' +
                            (image.pixelated ? ' [image-rendering:pixelated]' : '')
                        }
                    />
                </button>
            ) : null}
            <pre className="min-w-0 flex-1 overflow-x-auto whitespace-pre-wrap leading-normal">
                {roundTurnText(turn) || '— (no text recorded)'}
            </pre>
            {large && image !== null ? (
                <button
                    type="button"
                    aria-label="close"
                    onClick={() => setLarge(false)}
                    className="fixed inset-0 z-50 flex items-center justify-center bg-ground/85 p-6"
                >
                    {/* eslint-disable-next-line @next/next/no-img-element -- a data URI */}
                    <img
                        src={image.src}
                        alt={image.alt}
                        className={
                            'max-h-full max-w-full border border-rule' +
                            (image.pixelated ? ' [image-rendering:pixelated]' : '')
                        }
                    />
                </button>
            ) : null}
        </div>
    );
}

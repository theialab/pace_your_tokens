'use client';

/**
 * The body of one `move`, `reveal`, `label`, `path` or `recall` card, live or replayed.
 *
 * Each reads the call's request and, once the call has answered, the text the model received.
 * A live card has no result yet and draws the request alone. A `reveal` card also draws the
 * frames the result carried to the model, which `useCallFrames` reads from the episode's
 * conversation.
 */

import {useEffect, useState} from 'react';

import {useClient} from '@/lib/a11/provider';
import {
    labelEntries,
    linesByEntry,
    moveReport,
    revealCaptions,
    textList,
    withoutImageNote,
} from '@/lib/action-card';
import {loadCallFrames} from '@/lib/source';
import {toDataUrl} from '@/lib/a11/imageBytes';

/** The tools this component draws a card body for. */
export const CARD_TOOLS: ReadonlySet<string> = new Set([
    'move', 'reveal', 'label', 'path', 'recall',
]);

/** The tools whose result carries frames to the model. */
export const FRAME_TOOLS: ReadonlySet<string> = new Set(['reveal']);

/**
 * The frames call `callId`'s result carried, read once `enabled` holds; null while reading
 * and an empty list where it carried none or no backend answers.
 */
export function useCallFrames(
    episodeId: string | undefined,
    callId: string | undefined,
    enabled: boolean,
): Uint8Array[] | null {
    const {client} = useClient();
    const [held, setHeld] = useState<{key: string; frames: Uint8Array[]} | null>(null);
    const key = `${episodeId}/${callId}`;
    useEffect(() => {
        if (!enabled || episodeId === undefined || callId === undefined) return;
        let live = true;
        loadCallFrames(client, episodeId, callId)
            .then((frames) => {
                if (live) setHeld({key, frames});
            })
            .catch(() => {
                if (live) setHeld({key, frames: []});
            });
        return () => {
            live = false;
        };
    }, [client, episodeId, callId, enabled, key]);
    if (!enabled || episodeId === undefined || callId === undefined) return [];
    return held?.key === key ? held.frames : null;
}

export function ToolCardBody({
    name,
    request,
    result,
    frames = [],
}: {
    name: string;
    request: Record<string, unknown> | null;
    /** The text the model received; empty while the call runs. */
    result: string;
    /** The frames the result carried, for `reveal`; null while they are read. */
    frames?: Uint8Array[] | null;
}) {
    switch (name) {
        case 'move':
            return <MoveBody request={request} result={result} />;
        case 'reveal':
            return <RevealBody request={request} result={result} frames={frames} />;
        case 'label':
            return <LabelBody request={request} result={result} />;
        case 'path':
            return <EntriesBody entries={textList(request?.['to'])} result={result} />;
        case 'recall':
            return <EntriesBody entries={textList(request?.['of'])} result={result} lines={false} />;
        default:
            return <ResultText text={result} />;
    }
}

function MoveBody({request, result}: {request: Record<string, unknown> | null; result: string}) {
    const report = result ? moveReport(result) : null;
    // A refused move reads as the refusal it returned.
    if (report === null && result) return <ResultText text={result} />;
    const to = report?.to || text(request?.['to']);
    const face = report?.face || text(request?.['face']);
    return (
        <div className="space-y-1.5">
            <Rows rows={[
                ['to', to || 'stays where it stands'],
                ['face', face || (to ? 'default on arrival' : 'sweep')],
                ...(report === null ? [] : [
                    ['status', report.status || '—'] as [string, string],
                    ['walked', report.walked || '—'] as [string, string],
                    ['stands', `${report.point} facing ${report.facing}°`] as [string, string],
                ]),
            ]} />
            {report !== null ? (
                <>
                    <Tokens label="new" values={report.found} />
                    <Tokens label="stop" values={report.stop} />
                    {report.notes.length > 0 ? (
                        <p className="whitespace-pre-wrap text-muted">{report.notes.join('\n')}</p>
                    ) : null}
                </>
            ) : <ResultText text={result} />}
        </div>
    );
}

function RevealBody({
    request,
    result,
    frames,
}: {
    request: Record<string, unknown> | null;
    result: string;
    frames: Uint8Array[] | null;
}) {
    const report = withoutImageNote(result);
    const captions = report ? revealCaptions(report) : [];
    const targets = textList(request?.['targets']);
    const question = report.split('\n').filter((line) => line.trim()).at(-1) ?? '';
    return (
        <div className="space-y-1.5">
            {captions.length === 0 ? <Tokens label="targets" values={targets} /> : null}
            <Frames frames={frames} captions={captions} />
            {question.endsWith('?') ? <p className="italic text-muted">{question}</p> : null}
        </div>
    );
}

/**
 * Each caption beside the frame it names, frames following the captions that have one; with
 * no captions, the frames alone.
 */
function Frames({
    frames,
    captions,
}: {
    frames: Uint8Array[] | null;
    captions: ReturnType<typeof revealCaptions>;
}) {
    if (frames === null) return <p className="text-muted">reading frames…</p>;
    let next = 0;
    const entries = captions.length > 0
        ? captions.map((caption) => ({
            caption,
            frame: caption.frame ? frames[next++] : undefined,
        }))
        : frames.map((frame) => ({caption: null, frame}));
    return (
        <ul className="grid grid-cols-2 gap-1.5">
            {entries.map(({caption, frame}, index) => (
                <li key={index} className="min-w-0 space-y-0.5">
                    {frame !== undefined ? (
                        /* eslint-disable-next-line @next/next/no-img-element -- a data URI */
                        <img
                            src={toDataUrl(frame, mimetypeOf(frame))}
                            alt={caption ? `the frame shown for ${caption.target}` : 'a frame'}
                            className="block h-auto w-full border border-rule bg-panel"
                        />
                    ) : (
                        <div className="flex aspect-[4/3] w-full items-center justify-center border border-dashed border-rule p-1 text-center text-muted">
                            {caption?.missing || 'no frame'}
                        </div>
                    )}
                    {caption !== null ? (
                        <p className="break-words font-mono">
                            {caption.target}
                            {caption.frame ? <span className="text-muted">, {caption.frame}</span> : null}
                        </p>
                    ) : null}
                </li>
            ))}
        </ul>
    );
}

function LabelBody({request, result}: {request: Record<string, unknown> | null; result: string}) {
    const entries = request === null ? [] : labelEntries(request);
    return (
        <div className="space-y-1.5">
            <Rows rows={entries.map(([area, label]) => [area, label ? `→ ${label}` : 'cleared'])} />
            {entries.length === 0 ? <ResultText text={result} /> : null}
        </div>
    );
}

/** One row per request entry with its result line where the result has one per entry. */
function EntriesBody({
    entries,
    result,
    lines = true,
}: {
    entries: string[];
    result: string;
    /** Whether the result answers each entry on one line of its own. */
    lines?: boolean;
}) {
    const paired = lines && result ? linesByEntry(entries, result) : [];
    if (paired.length > 0) return <Rows rows={paired} />;
    if (entries.length === 0) return <ResultText text={result} />;
    return (
        <div className="space-y-1.5">
            <Tokens label={entries.length === 1 ? 'entry' : 'entries'} values={entries} />
            <ResultText text={result} />
        </div>
    );
}

function Rows({rows}: {rows: [string, string][]}) {
    if (rows.length === 0) return null;
    return (
        <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-0.5">
            {rows.map(([name, value], index) => (
                <div key={`${name}-${index}`} className="contents">
                    <dt className="text-muted">{name}</dt>
                    <dd className="min-w-0 break-words font-mono">{value}</dd>
                </div>
            ))}
        </dl>
    );
}

function Tokens({label, values}: {label: string; values: string[]}) {
    return (
        <p className="flex flex-wrap items-baseline gap-1">
            <span className="mr-1 text-muted">{label}</span>
            {values.length === 0 ? <span className="text-dim">none</span> : values.map((value, index) => (
                <span key={index} className="border border-rule px-1 font-mono">{value}</span>
            ))}
        </p>
    );
}

function ResultText({text: shown}: {text: string}) {
    if (!shown) return null;
    return (
        <pre className="max-h-64 overflow-auto whitespace-pre-wrap bg-ground/50 p-2 text-muted">
            {shown}
        </pre>
    );
}

function text(value: unknown): string {
    return typeof value === 'string' ? value.trim() : '';
}

/** PNG where the bytes open with its signature, JPEG otherwise. */
function mimetypeOf(bytes: Uint8Array): string {
    return bytes[0] === 0x89 && bytes[1] === 0x50 ? 'image/png' : 'image/jpeg';
}

'use client';

/**
 * The two frames one capture rendered: the colour frame full width and the depth frame small
 * under it.
 *
 * A live episode reads them off the stream as the newest glance lands; a replay reads the
 * stored frames of whichever step the scrubber stands on. Both draw the same strip, so a
 * capture looks the same whether it is being taken or being read back.
 */

/** JPEG bytes as a data URL a browser draws directly. */
export function dataUrl(bytes: Uint8Array): string {
    let binary = '';
    for (const byte of bytes) binary += String.fromCharCode(byte);
    return `data:image/jpeg;base64,${btoa(binary)}`;
}

export function SensorStrip({
    capture,
    colour,
    depth,
    note,
}: {
    /** The capture these frames came from, named in each frame's alt text. */
    capture: number;
    colour?: Uint8Array;
    depth?: Uint8Array;
    /** What to say beside the capture number: how long ago it was, or where it was taken. */
    note?: React.ReactNode;
}) {
    const views: [string, Uint8Array | undefined][] = [
        ['rgb', colour],
        ['depth', depth],
    ];
    return (
        <section className="flex-shrink-0">
            <p className="ct mb-1">
                sensors, capture {capture}
                {note}
            </p>
            <div className="flex flex-col gap-2">
                {views.map(([name, bytes]) => (
                    <figure key={name} className={(name === 'rgb' ? 'w-full' : 'w-28') + ' m-0 min-w-0'}>
                        {bytes !== undefined && bytes.length > 0 ? (
                            /* eslint-disable-next-line @next/next/no-img-element */
                            <img
                                src={dataUrl(bytes)}
                                alt={`the ${name} sensor at capture ${capture}`}
                                className="block h-auto w-full border border-rule bg-panel"
                            />
                        ) : (
                            <div className="aspect-[4/3] w-full border border-rule bg-panel" />
                        )}
                        <figcaption className="ct mt-0.5 text-muted">{name}</figcaption>
                    </figure>
                ))}
            </div>
        </section>
    );
}

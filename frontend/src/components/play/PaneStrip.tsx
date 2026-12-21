'use client';

/** The small bordered buttons a column heading selects its pane with. */

export interface Pane<Name extends string> {
    name: Name;
    label: string;
    title: string;
    /** Drawn after the label while above zero. */
    count?: number;
}

export function PaneStrip<Name extends string>({
    panes,
    chosen,
    onChoose,
}: {
    panes: Pane<Name>[];
    chosen: Name;
    onChoose: (name: Name) => void;
}) {
    return (
        <nav className="flex min-w-0 flex-shrink-0 gap-1.5">
            {panes.map((pane) => (
                <button
                    key={pane.name}
                    type="button"
                    title={pane.title}
                    onClick={() => onChoose(pane.name)}
                    className={
                        'tb-btn boxed min-w-0' +
                        (chosen === pane.name ? ' active' : '')
                    }
                >
                    {pane.label}
                    {pane.count !== undefined && pane.count > 0 ? (
                        <span className="ml-1 tabular-nums text-muted">{pane.count}</span>
                    ) : null}
                </button>
            ))}
        </nav>
    );
}

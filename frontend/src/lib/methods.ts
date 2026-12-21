import type {CSSProperties} from 'react';

/** The names the dashboard shows for methods whose stored type id reads differently. */
const METHOD_LABELS: Record<string, string> = {
    'agent-unpaced': 'Unpaced',
};

/** The name the dashboard shows for a method type; any other type reads as stored. */
export function methodLabel(type: string): string {
    return METHOD_LABELS[type] ?? type;
}

/**
 * Each method's colour: agent-graph in the supplementary page's red, the trail colour, and
 * agent-geometric blue and agent-unpaced orange at its saturation and about its lightness, so
 * the three read equally loud. On white the red and blue read 4:1, the orange 3.4:1.
 */
const METHOD_TONES: Record<string, string> = {
    'agent-graph': '#eb3c14',
    'agent-geometric': '#1478eb',
    'agent-unpaced': '#d37312',
};

/** The colour a method's badges, buttons and titles take; a type with none reads grey. */
export function methodTone(type: string): string {
    return METHOD_TONES[type] ?? 'var(--color-other-room)';
}

/** `methodTone` as the `--episode-type-colour` that globals.css's method button, badge and
 * title classes read. */
export function methodStyle(type: string): CSSProperties {
    return {'--episode-type-colour': methodTone(type)} as CSSProperties;
}

'use client';

/**
 * Compact action, episode-type, and run-state marks.
 *
 * One colour per verb, so an action is recognisable before its text is read.
 */

import {methodLabel, methodStyle} from '@/lib/methods';

/** Action to its badge colour. An action absent here takes `act-look`. */
const ACTION_COLOUR: Record<string, string> = {
    move: 'var(--color-act-move)',
    finish: 'var(--color-act-conclude)',
};

/** The actions that spend no step: the graph reads and the dashboard reads. */
const FREE = new Set(['recall', 'path', 'navigation_state', 'evaluate']);

/** Every method an episode may name, in display order, matching `agent.types.MethodType`. */
export const EPISODE_TYPES = ['agent-graph', 'agent-geometric', 'agent-unpaced'] as const;
export type EpisodeType = typeof EPISODE_TYPES[number];

export function isEpisodeType(value: unknown): value is EpisodeType {
    return (EPISODE_TYPES as readonly unknown[]).includes(value);
}

/** The method an episode played. */
export function EpisodeTypeBadge({type}: {type: EpisodeType}) {
    return (
        <span className="episode-type-badge" style={methodStyle(type)}>
            {methodLabel(type)}
        </span>
    );
}

/** The episode's running or terminal status. */
export function RunState({state}: {state: 'running' | 'finished' | 'abrupted'}) {
    const shown = {
        running: {mark: '● running', colour: 'var(--color-step)'},
        finished: {mark: '✓ done', colour: 'var(--color-free)'},
        abrupted: {mark: '× failed', colour: 'var(--color-declined)'},
    }[state];
    return (
        <span className="whitespace-nowrap" style={{color: shown.colour}}>
            {shown.mark}
        </span>
    );
}

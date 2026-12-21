'use client';

/**
 * Draw the model conversation from `a11.sdk.presentation` blocks.
 *
 * The backend reduces stored interactions to `PresentationTurn`s, so this component is a
 * switch over `BlockKind` and nothing else -- the same derivation a live turn feeds
 * through, which is what lets replay and live play share one renderer.
 */

import {Thinking} from '@/components/Thinking';
import {actionRequest} from '@/lib/action-card';
import {
    BlockKind,
    type PresentationBlock,
    type PresentationTurn,
    type TurnMark,
} from '@/lib/a11/types';

/** How a marked turn is labelled, and whether it is set apart as no part of the play. */
const MARK_LABELS: Record<TurnMark, {label: string; aside: boolean}> = {
    compaction: {label: 'summary request, not fed again', aside: true},
    task_note: {label: 'note for the next subtask', aside: true},
    summary: {label: 'summary, fed in place of earlier rounds', aside: true},
    task: {label: 'round turn, opens a task', aside: false},
    round: {label: 'round turn', aside: false},
};

export function ConversationView({
    turns,
    marks = {},
}: {
    turns: PresentationTurn[];
    /** Each tagged interaction's mark, from the episode's dashboard. */
    marks?: Readonly<Record<string, TurnMark>>;
}) {
    if (turns.length === 0) {
        return <p className="text-muted">no model conversation: this episode was played directly.</p>;
    }
    return (
        <ol className="space-y-4">
            {turns.map((turn, index) => {
                const toolResult = serializedToolResult(turn);
                const mark = turn.interaction_ids.map((id) => marks[id]).find(Boolean);
                const shown = mark === undefined ? null : MARK_LABELS[mark];
                return (
                    <li
                        key={index}
                        className={
                            'border px-3 py-2 ' +
                            (shown?.aside ? 'border-dashed border-step/60 bg-raised/40' : 'border-rule bg-panel')
                        }
                    >
                        <p className="mb-1 text-muted">
                            {toolResult === null ? turn.role : 'tool result'}
                            {shown !== null ? (
                                <span className={shown.aside ? 'ml-2 text-step' : 'ml-2 text-dim'}>
                                    {shown.label}
                                </span>
                            ) : null}
                        </p>
                        {toolResult === null ? (
                            turn.blocks.map((block, blockIndex) => (
                                <Block key={blockIndex} block={block} />
                            ))
                        ) : (
                            <pre className="overflow-x-auto whitespace-pre-wrap text-muted">
                                {toolResult}
                            </pre>
                        )}
                    </li>
                );
            })}
        </ol>
    );
}

function serializedToolResult(turn: PresentationTurn): string | null {
    if (turn.blocks.length !== 1 || turn.blocks[0]?.kind !== BlockKind.TEXT) return null;
    try {
        const messages: unknown = JSON.parse(turn.blocks[0].text);
        if (!Array.isArray(messages) || messages.length === 0) return null;
        const results: string[] = [];
        for (const message of messages) {
            if (isImageCompanion(message)) continue;
            if (typeof message !== 'object' || message === null ||
                !('role' in message) || message.role !== 'tool' ||
                !('tool_call_id' in message) || typeof message.tool_call_id !== 'string' ||
                !('content' in message) || typeof message.content !== 'string') return null;
            results.push(readableToolContent(message.content));
        }
        return results.length === 0 ? null : results.join('\n\n');
    } catch {
        return null;
    }
}

function isImageCompanion(message: unknown): boolean {
    if (typeof message !== 'object' || message === null ||
        !('role' in message) || message.role !== 'user' ||
        !('content' in message) || !Array.isArray(message.content)) return false;
    return message.content.some((part) =>
        typeof part === 'object' && part !== null &&
        'type' in part && part.type === 'image_url',
    ) && message.content.every((part) =>
        typeof part === 'object' && part !== null && 'type' in part &&
        (part.type === 'image_url' ||
            (part.type === 'text' && 'text' in part && typeof part.text === 'string')),
    );
}

function readableToolContent(content: string): string {
    try {
        const value: unknown = JSON.parse(content);
        if (typeof value === 'object' && value !== null) {
            const fields = value as Record<string, unknown>;
            for (const name of ['report', 'view', 'result'] as const) {
                if (typeof fields[name] === 'string') return fields[name];
            }
        }
    } catch {
        // Action content is already readable text.
    }
    return content;
}

function Block({block}: {block: PresentationBlock}) {
    switch (block.kind) {
        case BlockKind.TEXT:
            return <p className="whitespace-pre-wrap">{readableToolContent(block.text)}</p>;
        case BlockKind.THOUGHT:
            return (
                <details className="text-muted">
                    <summary className="cursor-pointer">thinking</summary>
                    <Thinking text={block.text} />
                </details>
            );
        case BlockKind.TOOL_RUN: {
            const reason = actionRequest(block.tool_arguments)?.reason;
            const text = typeof reason === 'string' ? reason.trim() : '';
            return <Thinking text={text || 'no reason recorded.'} />;
        }
        case BlockKind.TOOL_RESULT:
            return (
                <pre className="overflow-x-auto whitespace-pre-wrap text-muted">
                    {readableToolContent(block.text)}
                </pre>
            );
        case BlockKind.ERROR:
            return <p className="text-declined">{block.status?.message ?? block.text}</p>;
        case BlockKind.USAGE:
            return <p className="text-muted tabular-nums">{block.text}</p>;
        default:
            return null;
    }
}

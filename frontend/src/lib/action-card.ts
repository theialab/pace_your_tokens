/**
 * Read and summarize one model-invoked action request for live and replay cards.
 *
 * The request is structured: it is the tool call's own arguments. A result is the text the
 * model received, in the `@(x,y)` grammar `agent.episode.results` writes; the readers
 * below split it by that grammar's line shapes for display and keep every line they do not
 * place.
 */

export function actionRequest(value: unknown): Record<string, unknown> | null {
    const argumentsValue = objectValue(value);
    if (argumentsValue === null) return null;
    return objectValue(argumentsValue['request']) ?? argumentsValue;
}

export function actionRequestSummary(action: string, value: unknown): string {
    const request = actionRequest(value);
    if (request === null) return '';
    if (action === 'move') {
        const to = textValue(request['to']);
        const face = textValue(request['face']);
        return [to || 'stay', face ? `face ${face}` : ''].filter(Boolean).join(', ');
    }
    if (action === 'reveal') return textList(request['targets']).join(', ');
    if (action === 'label') {
        return labelEntries(request).map(([area, label]) => `${area} → ${label || 'cleared'}`)
            .join(', ');
    }
    if (action === 'path' && Array.isArray(request['to'])) return textList(request['to']).join(', ');
    if (action === 'recall' && Array.isArray(request['of'])) return textList(request['of']).join(', ');
    if (action === 'finish') return textList(request['answer']).join(', ');
    return '';
}

/** The `label` request's area ids and labels, an empty label clearing one. */
export function labelEntries(request: Record<string, unknown>): [string, string][] {
    const areas = objectValue(request['areas']);
    if (areas === null) return [];
    return Object.entries(areas).map(([area, label]) => [area, textValue(label)]);
}

/** One `move` result, split by the lines `results.move` writes. */
export interface MoveReport {
    to: string;
    face: string;
    status: string;
    walked: string;
    point: string;
    facing: string;
    found: string[];
    stop: string[];
    notes: string[];
}

/**
 * `move F1 face=left arrived walked=3.2m @(3.0,-2.1) facing=-20`, then `new …`, `stop …` and
 * any notes. Null where the first line is not a move's.
 */
export function moveReport(text: string): MoveReport | null {
    const lines = text.split('\n');
    const head = (lines[0] ?? '').trim().split(/\s+/);
    if (head[0] !== 'move' || head.length < 3) return null;
    const facing = head[head.length - 1].replace(/^facing=/, '');
    const point = head[head.length - 2];
    const middle = head.slice(1, -2);
    const face = middle.find((token) => token.startsWith('face='))?.slice('face='.length) ?? '';
    const walked = middle.find((token) => token.startsWith('walked='))?.slice('walked='.length) ?? '';
    const rest = middle.filter((token) => !token.startsWith('face=') && !token.startsWith('walked='));
    // A walk names its stop status after its target; a move that stayed names neither.
    const status = walked ? rest.pop() ?? '' : '';
    const report: MoveReport = {
        to: rest.join(' '), face, status, walked, point, facing, found: [], stop: [], notes: [],
    };
    for (const line of lines.slice(1)) {
        if (line.startsWith('new ')) report.found = tokens(line.slice(4));
        else if (line.startsWith('stop ')) report.stop = tokens(line.slice(5));
        else if (line.trim()) report.notes.push(line);
    }
    return report;
}

/** The sentence a provider adapter appends to a tool result whose images it sends on in a
    message of their own, `_IMAGE_RESULT_NOTE` in a11's adapters; once per image-bearing part. */
const IMAGE_RESULT_NOTE = /The images this tool returned follow in the next (?:message|step)\./g;

/** ``text`` without the adapters' image notes, which are no part of the tool's own report. */
export function withoutImageNote(text: string): string {
    return text.replace(IMAGE_RESULT_NOTE, '');
}

/** One `reveal` caption: the target and the frame's place, or why it has no frame. */
export interface RevealCaption {
    target: string;
    /** `@(x,y) facing=θ` where a frame shows the target; empty where none does. */
    frame: string;
    /** Why no frame shows it, where none does. */
    missing: string;
}

/** A `reveal` result's captions, in the order its frames follow, the closing question left out. */
export function revealCaptions(text: string): RevealCaption[] {
    const lines = text.split('\n').filter((line) => line.trim());
    if (lines.length > 0 && lines[lines.length - 1].trim().endsWith('?')) lines.pop();
    return lines.map((line) => {
        // A reason naming its target first, `F9 names no frontier`, carries no colon.
        const at = line.indexOf(': ');
        const target = at < 0 ? line.split(' ')[0] : line.slice(0, at);
        const after = at < 0 ? '' : line.slice(at + 2);
        return after.startsWith('frame ')
            ? {target, frame: after.slice('frame '.length), missing: ''}
            : {target, frame: '', missing: after || line};
    });
}

/** A result's lines paired with the request entries it answers, one line each, in order. */
export function linesByEntry(entries: readonly string[], text: string): [string, string][] {
    const lines = text.split('\n').filter((line) => line.trim());
    if (lines.length !== entries.length) return [];
    return entries.map((entry, index) => {
        const line = lines[index];
        const space = line.indexOf(' ');
        return [entry, space < 0 ? line : line.slice(space + 1)];
    });
}

export function textList(value: unknown): string[] {
    return Array.isArray(value) ? value.map(textValue).filter(Boolean) : [];
}

function tokens(text: string): string[] {
    const trimmed = text.trim();
    // An object token holds a comma of its own, `chair@(3.6,-3.0)`; the list separator is ', '
    // outside the quotes of a note, `mirror@(1.2,0.4) "framed, not round"`.
    return !trimmed || trimmed === 'none' ? [] : trimmed.split(/, (?=(?:[^"]*"[^"]*")*[^"]*$)/);
}

function textValue(value: unknown): string {
    return typeof value === 'string' ? value.trim() : '';
}

function objectValue(value: unknown): Record<string, unknown> | null {
    return typeof value === 'object' && value !== null && !Array.isArray(value)
        ? value as Record<string, unknown>
        : null;
}

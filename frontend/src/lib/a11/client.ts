/**
 * Reach the agent's actions from the browser.
 *
 * One `Session` over a WebSocket to `a11 serve scripts/serve.py`, running on an `A11Runtime`
 * whose WASM loaders `scripts/copy-a11-wasm.mjs` places under `public/a11-wasm/`. The page does not
 * mirror the backend's schemas by hand: it calls the `__list_actions__` builtin every A11
 * registry answers, and rebuilds each `ActionSchema` from the `a11.actions/v1` document it
 * returns. A port added on the Python side therefore reaches this client without an edit
 * here.
 *
 * Reading follows the browser guides: a unary port is one `next`, a streaming port is
 * `next` until it returns null, and every result is a `StatusOr` unwrapped by `need` at the
 * point of use.
 *
 * `play` reads one more port than the schema declares: every action carries a reserved log
 * port, and `getLogNode` claims it on the calling side, so what the handlers report through
 * `a11.Action.logf` arrives here as well as on the server's console.
 */

import {
    A11Runtime,
    ActionRegistry,
    LIST_ACTIONS_NAME,
    Session,
    StatusCode,
    StreamMode,
    WebSocketWireStream,
    isOk,
    logRecordFromChunk,
    logText,
    schemaFromJson,
    schemasInDocument,
    type Action,
    type ActionSchema,
    type AsyncNode,
    type LogLevel,
    type SchemaDocument,
    type Status,
    type WireStream,
} from 'a11';

import type {NewEpisode, PlayRequest, PlaySummary} from './types';

/** How long a read waits before the page decides the backend has stopped. */
export const READ_TIMEOUT_MS = 300_000;

/** How long a call waits to be picked up by the peer. */
export const DISPATCH_TIMEOUT_MS = 15_000;

/** Where `scripts/copy-a11-wasm.mjs` puts the packaged WASM loaders, relative to the site root. */
export const WASM_ASSETS_PATH = '/a11-wasm/';

/**
 * Whether a port carries image, video, ZIP or PDF bytes that require direct chunk reads.
 *
 * The browser registry has no codec for concrete image, video, archive or document media
 * types. `get_frames`, `get_replay_video`, `get_batch_figures` and `render_latex` therefore
 * expose their encoded chunk bytes directly.
 */
export function mediaBytes(portType: string): boolean {
    return portType.startsWith('image/') || portType.startsWith('video/') ||
        portType === 'application/zip' || portType === 'application/pdf';
}

/**
 * The four `a11.sdk.llm.LlmHeaders` a play carries.
 * `play_episode` reads each before its environment variable, so a header set here overrides
 * the serving process for that call alone. A call names the provider and the model by header or
 * environment variable, or is refused.
 */
export const LLM_HEADERS = {
    provider: 'x-a11-llm-provider',
    model: 'x-a11-llm-model',
    apiKey: 'x-a11-llm-api-key',
    baseUrl: 'x-a11-llm-base-url',
} as const;

/** What a play is pointed at: the provider and the model are required. */
export interface LlmChoice {
    provider?: string;
    model?: string;
    apiKey?: string;
    baseUrl?: string;
}

/** One line an action logged, as a page draws it. */
export interface ActionLogLine {
    level: LogLevel;
    text: string;
    /** The handler that wrote it, as `file:lineno`. */
    where: string;
    channel: string;
    /** Milliseconds since the Unix epoch when the backend emitted this line. */
    timestampMs: number;
    /** Decoded JSON payload logged with `Action.log(object)`. */
    value?: unknown;
    /** Dotted registry type carried by a structured log payload. */
    valueType?: string;
    /** Present where the line's own payload was an image, logged directly rather than as text. */
    image?: {mimetype: string; bytes: Uint8Array};
    /** Nested action that emitted this line, forwarded by A11's tool runner. */
    actionName?: string;
    /** Stable id of the nested call, shared by its lines and completion status. */
    callId?: string;
    /** Native completion status, present on the final line of a nested call. */
    status?: ActionStatus;
}

export interface ActionStatus {
    code: number;
    codeName: string;
    message: string;
}

export function statusCodeName(code: number): string {
    return StatusCode[code] ?? `CODE_${code}`;
}

/** What one `play_episode` call emits, in the order it arrives. */
export type PlayEvent =
    | {kind: 'log'; line: ActionLogLine}
    | {kind: 'text'; text: string}
    | {kind: 'thought'; text: string}
    | {kind: 'summary'; summary: PlaySummary};

/** Unwrap a `StatusOr`, turning a failure into an error a component can render. */
export function need<T>(value: T | Status): T {
    if (!isOk(value)) {
        const status = value as Status;
        throw new Error(`${StatusCode[status.code]}: ${status.message}`);
    }
    return value as T;
}

/** Where the backend is, from the environment the page was built with. */
export function serverUrl(): string {
    return process.env.NEXT_PUBLIC_A11_SERVER ?? 'ws://127.0.0.1:8011/a11';
}

/**
 * A connected session and the schemas the peer serves.
 *
 * Construct with `EpisodeClient.connect`. `call` runs one action and returns every output
 * port's value keyed by port name; `stream` yields one streaming port's values as they
 * arrive, which is what a live step list reads.
 */
export class EpisodeClient {
    private constructor(
        private readonly session: Session,
        private readonly stream_: WireStream,
        private readonly runtime: A11Runtime,
        private readonly registry: ActionRegistry,
        readonly schemas: Map<string, ActionSchema>,
    ) {}

    static async connect(url: string = serverUrl()): Promise<EpisodeClient> {
        const runtime = need(
            await A11Runtime.create({
                wasm: {assetsBaseUrl: new URL(WASM_ASSETS_PATH, window.location.origin)},
            }),
        );
        const registry = new ActionRegistry(runtime);
        const session = need(await Session.create(runtime));
        const wire = need(WebSocketWireStream.createClient(url));
        need(await session.addStream(wire, StreamMode.START));

        const document = await describePeer(session, registry);
        const schemas = new Map<string, ActionSchema>();
        for (const entry of need(schemasInDocument(document))) {
            const schema = need(schemaFromJson(entry));
            schemas.set(schema.name, schema);
            // A registry answers for A11's own actions from its builtin table, and
            // registering one is rejected.
            if (schema.name.startsWith('__')) continue;
            // Registering without a handler says the action lives on the peer, so making
            // one here dispatches it there rather than running it in the page.
            need(await registry.register(schema.name, schema));
        }
        return new EpisodeClient(session, wire, runtime, registry, schemas);
    }

    /** The names this peer serves, application actions only. */
    actionNames(): string[] {
        return [...this.schemas.keys()].filter((name) => !name.startsWith('__')).sort();
    }

    /** The schema the peer listed for `actionName`; a local read, the action's own is async. */
    private schemaOf(actionName: string): ActionSchema {
        const schema = this.schemas.get(actionName);
        if (schema === undefined) throw new Error(`the backend does not serve ${actionName}`);
        return schema;
    }

    private async make(actionName: string): Promise<Action> {
        this.schemaOf(actionName);
        return need(
            await this.registry.makeAction(actionName, {session: this.session}),
        );
    }

    private async dispatch(
        action: Action,
        actionName: string,
        inputs: Record<string, unknown>,
    ): Promise<void> {
        need(await action.call());
        for (const [name, port] of this.schemaOf(actionName).inputs) {
            const node = need(await action.getInput(name));
            const value = inputs[name];
            if (value === undefined) {
                // An input left open reads as "not arrived yet", so a port the page does
                // not fill is closed rather than omitted.
                need(await node.close());
            } else if (port.unary || !Array.isArray(value)) {
                need(await node.finalize(value));
            } else {
                for (const item of value) need(await node.put(item));
                need(await node.finalize());
            }
        }
        need(await action.waitForDispatch(DISPATCH_TIMEOUT_MS));
    }

    /**
     * Run one action and return every output port's value, keyed by port name.
     *
     * `onValue` sees each streaming port's values as they arrive. `timeoutMs` bounds every
     * read in place of `READ_TIMEOUT_MS`, for an action that runs longer.
     */
    async call(
        actionName: string,
        inputs: Record<string, unknown> = {},
        {
            onValue,
            timeoutMs = READ_TIMEOUT_MS,
        }: {onValue?: (port: string, value: unknown) => void; timeoutMs?: number} = {},
    ): Promise<Record<string, unknown>> {
        const action = await this.make(actionName);
        await this.dispatch(action, actionName, inputs);
        const readOutput = async (name: string): Promise<[string, unknown]> => {
            const port = this.schemaOf(actionName).outputs.get(name);
            if (port === undefined) throw new Error(`${actionName} has no output ${name}`);
            const node = need(await action.getOutput(name, false));
            // Every output gets its own reader. A handler can fill them in any order, and an
            // undrained streaming port can otherwise backpressure the producer while this
            // caller waits on a quiet unary port declared before it.
            const read = mediaBytes(port.type)
                ? async () => {
                      const chunk = need(await node.nextChunk(timeoutMs));
                      return chunk === null ? null : new Uint8Array(chunk.data);
                  }
                : async () => need(await node.next({timeoutMs}));
            if (port.unary) {
                return [name, await read()];
            }
            const values: unknown[] = [];
            for (;;) {
                const next = await read();
                if (next === null) break;
                values.push(next);
                onValue?.(name, next);
            }
            return [name, values];
        };
        const names = [...this.schemaOf(actionName).outputs.keys()];
        const outputs = Object.fromEntries(
            await Promise.all(names.map((name) => readOutput(name))),
        );
        need(await action.wait(timeoutMs));
        return outputs;
    }

    /**
     * Run one action as `call` does, and also collect the lines it logged.
     *
     * The log node is claimed before dispatch, since a line written earlier has already gone
     * to the server's sink alone. For a console that shows a call's own log beside its result.
     *
     * `llm` rides as `LLM_HEADERS`, so a console can point one call at a provider without
     * changing the serving process. An empty field leaves that process's own choice standing.
     */
    async callLogged(
        actionName: string,
        inputs: Record<string, unknown> = {},
        llm: LlmChoice = {},
        onLog: (line: ActionLogLine) => void = () => undefined,
    ): Promise<{outputs: Record<string, unknown>; logs: ActionLogLine[]}> {
        const action = await this.make(actionName);
        // Set before `dispatch`, which is what snapshots the action's headers. An action that
        // nests a model call reads them; one that does not ignores them.
        for (const [field, header] of Object.entries(LLM_HEADERS)) {
            const value = llm[field as keyof LlmChoice]?.trim();
            if (value) need(await action.setHeader(header, value));
        }
        const logNode = need(await action.getLogNode());
        await this.dispatch(action, actionName, inputs);
        const logs: ActionLogLine[] = [];
        const readLogs = (async () => {
            for await (const line of logLines(logNode)) {
                logs.push(line);
                onLog(line);
            }
        })();
        const readOutput = async (name: string): Promise<[string, unknown]> => {
            const port = this.schemaOf(actionName).outputs.get(name);
            if (port === undefined) throw new Error(`${actionName} has no output ${name}`);
            const node = need(await action.getOutput(name, false));
            const read = mediaBytes(port.type)
                ? async () => {
                      const chunk = need(await node.nextChunk(READ_TIMEOUT_MS));
                      return chunk === null ? null : new Uint8Array(chunk.data);
                  }
                : async () => need(await node.next({timeoutMs: READ_TIMEOUT_MS}));
            if (port.unary) {
                return [name, await read()];
            }
            const values: unknown[] = [];
            for (;;) {
                const next = await read();
                if (next === null) break;
                values.push(next);
            }
            return [name, values];
        };
        const names = [...this.schemaOf(actionName).outputs.keys()];
        const [outputEntries] = await Promise.all([
            Promise.all(names.map((name) => readOutput(name))),
            readLogs,
        ]);
        const outputs = Object.fromEntries(outputEntries);
        need(await action.wait(READ_TIMEOUT_MS));
        return {outputs, logs};
    }

    /**
     * Dispatch one action and hand it back for the caller to drive.
     *
     * Use for calls such as `sync_state` whose ports stay open across reads.
     *
     * `inputs` fills and finalizes ports. `open` leaves named ports writable.
     * Every other declared input is
     * closed, allowing actions with empty optional streams to run.
     */
    async openAction(
        actionName: string,
        inputs: Record<string, unknown> = {},
        open: readonly string[] = [],
    ): Promise<Action> {
        const action = await this.make(actionName);
        need(await action.call());
        for (const [name, port] of this.schemaOf(actionName).inputs) {
            if (open.includes(name)) continue;
            const node = need(await action.getInput(name));
            const value = inputs[name];
            if (value === undefined) {
                need(await node.close());
            } else if (port.unary || !Array.isArray(value)) {
                need(await node.finalize(value));
            } else {
                for (const item of value) need(await node.put(item));
                need(await node.finalize());
            }
        }
        need(await action.waitForDispatch(DISPATCH_TIMEOUT_MS));
        return action;
    }

    /** Run one action and yield one output port's values as they arrive. */
    async *stream<T>(
        actionName: string,
        portName: string,
        inputs: Record<string, unknown> = {},
    ): AsyncGenerator<T, void, void> {
        const action = await this.make(actionName);
        await this.dispatch(action, actionName, inputs);
        const node = need(await action.getOutput(portName, false));
        for (;;) {
            const next = need(await node.next({timeoutMs: READ_TIMEOUT_MS}));
            if (next === null) break;
            yield next as T;
        }
        need(await action.wait(READ_TIMEOUT_MS));
    }

    /**
     * Play one episode, yielding what the call emits as it arrives.
     *
     * The log port is claimed before dispatch, since a line written earlier has already gone
     * to the server's sink alone. `house` opens a new episode; without it, `request` names one
     * that already exists. `llm` rides as `LLM_HEADERS`; the provider and the model are
     * required there or in the serving process's environment.
     */
    async *play(
        request: PlayRequest,
        house?: NewEpisode,
        llm: LlmChoice = {},
        signal?: AbortSignal,
        actionName = 'play_episode',
    ): AsyncGenerator<PlayEvent, void, void> {
        const action = await this.make(actionName);
        const cancel = (): void => {
            void action.cancel();
        };
        signal?.addEventListener('abort', cancel, {once: true});
        // Set before `call`, which is what snapshots the action's headers for dispatch.
        try {
            for (const [field, header] of Object.entries(LLM_HEADERS)) {
                const value = llm[field as keyof LlmChoice]?.trim();
                if (value) need(await action.setHeader(header, value));
            }
            if (signal?.aborted) cancel();
            const logs = need(await action.getLogNode());
            await this.dispatch(action, actionName, {request, house});
            const ports = new Map<string, AsyncGenerator<unknown, void, void>>([
                ['log', logLines(logs)],
                ['text', portValues(need(await action.getOutput('text', false)))],
                ['thoughts', portValues(need(await action.getOutput('thoughts', false)))],
                ['summary', portValues(need(await action.getOutput('summary', false)))],
            ]);
            for await (const {from, value} of interleaved(ports)) {
                switch (from) {
                    case 'log':
                        yield {kind: 'log', line: value as ActionLogLine};
                        break;
                    case 'text':
                        yield {kind: 'text', text: String(value)};
                        break;
                    case 'thoughts':
                        yield {kind: 'thought', text: String(value)};
                        break;
                    case 'summary':
                        yield {kind: 'summary', summary: value as PlaySummary};
                        break;
                }
            }
            need(await action.wait(READ_TIMEOUT_MS));
        } finally {
            signal?.removeEventListener('abort', cancel);
            await action.cancel();
        }
    }

    /** Half-close the session, which drains what is in flight and closes every stream. */
    close(): void {
        void this.session.halfClose();
    }
}

/** One port's values, until it ends. */
async function* portValues(node: AsyncNode): AsyncGenerator<unknown, void, void> {
    for (;;) {
        const next = need(await node.next());
        if (next === null) return;
        yield next;
    }
}

/**
 * The log port's lines, until the action closes it with its other outputs.
 *
 * Read as chunks rather than values: the level, channel and source line ride as chunk
 * metadata, and `logRecordFromChunk` is what every language reads them back with. A line
 * marked internal is A11's own bookkeeping and is dropped here.
 */
async function* logLines(node: AsyncNode): AsyncGenerator<ActionLogLine, void, void> {
    for (;;) {
        const chunk = need(await node.nextChunk());
        if (chunk === null) return;
        const record = logRecordFromChunk(chunk);
        if (record.internal) continue;
        const file = record.file.split('/').pop() ?? record.file;
        const where = record.lineno === null ? file : `${file}:${record.lineno}`;
        const image = record.mimetype.startsWith('image/')
            ? {mimetype: record.mimetype, bytes: record.data}
            : undefined;
        const json = record.mimetype.split(';', 1)[0] === 'application/json';
        let value: unknown;
        if (json) {
            try {
                value = JSON.parse(new TextDecoder().decode(record.data));
            } catch {
                value = undefined;
            }
        }
        const valueType = /(?:^|;)type=([^;]+)/.exec(record.mimetype)?.[1];
        const attribute = (name: string): string | undefined => {
            const bytes = chunk.metadata?.attributes.get(name);
            return bytes === undefined ? undefined : new TextDecoder().decode(bytes);
        };
        const actionName = attribute('a11-child-action');
        const callId = attribute('a11-child-call-id');
        const status = actionStatus(value, valueType, record.channel);
        yield {
            level: record.level,
            text: image === undefined ? logText(record) : record.mimetype,
            where,
            channel: record.channel,
            timestampMs: record.timestamp?.getTime() ?? Date.now(),
            image,
            value,
            valueType,
            actionName,
            callId,
            status,
        };
    }
}

/** Recognize a native A11 completion status without mistaking an action result for one. */
function actionStatus(
    value: unknown,
    valueType: string | undefined,
    channel: string,
): ActionStatus | undefined {
    if (channel !== 'status' && valueType !== 'a11.Status') return undefined;
    if (typeof value !== 'object' || value === null) return undefined;
    const candidate = value as {code?: unknown; message?: unknown};
    if (typeof candidate.code !== 'number' || typeof candidate.message !== 'string') {
        return undefined;
    }
    return {
        code: candidate.code,
        codeName: statusCodeName(candidate.code),
        message: candidate.message,
    };
}

/**
 * Yield from several generators as their values arrive, tagged with the name each came from.
 *
 * One pending `next` per source, raced. Only the settled source is advanced and the others
 * keep the promise they had, so reading a slow port never withholds a fast one's value.
 */
async function* interleaved(
    sources: Map<string, AsyncGenerator<unknown, void, void>>,
): AsyncGenerator<{from: string; value: unknown}, void, void> {
    type Settled = {from: string; result: IteratorResult<unknown, void>};
    const pending = new Map<string, Promise<Settled>>();
    const advance = (from: string): void => {
        const source = sources.get(from);
        if (source === undefined) return;
        pending.set(
            from,
            source.next().then((result) => ({from, result})),
        );
    };
    for (const from of sources.keys()) advance(from);
    while (pending.size > 0) {
        const {from, result} = await Promise.race(pending.values());
        if (result.done === true) {
            pending.delete(from);
            continue;
        }
        advance(from);
        yield {from, value: result.value};
    }
}

/**
 * The peer's `a11.actions/v1` document, read through the builtin every registry answers.
 *
 * `__list_actions__` needs no registration: a registry consults its builtin table on a miss,
 * and registering a reserved name is rejected.
 */
async function describePeer(
    session: Session,
    registry: ActionRegistry,
): Promise<SchemaDocument> {
    const action = need(
        await registry.makeAction(LIST_ACTIONS_NAME, {session}),
    );
    need(await action.call());
    need(await (need(await action.getInput('request'))).close());
    need(await action.waitForDispatch(DISPATCH_TIMEOUT_MS));
    const node = need(await action.getOutput('actions', false));
    const document = need(await node.next({timeoutMs: DISPATCH_TIMEOUT_MS}));
    need(await action.wait(DISPATCH_TIMEOUT_MS));
    if (document === null) throw new Error('the backend described no actions');
    return document as SchemaDocument;
}

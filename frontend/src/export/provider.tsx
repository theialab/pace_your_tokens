/**
 * The connection context for a page that carries its own data.
 *
 * `scripts/build-standalone.mjs` aliases `@/lib/a11/provider` to this module, so the
 * standalone bundle holds no socket client and no `a11` runtime. Every read goes through
 * `@/lib/source`, which answers from the page's bundle.
 */

import type {ReactNode} from 'react';

interface Connection {
    client: null;
    error: null;
    url: string;
}

const OFFLINE: Connection = {client: null, error: null, url: 'exported page'};

export function A11Provider({children}: {children: ReactNode}) {
    return <>{children}</>;
}

export function useClient(): Connection {
    return OFFLINE;
}

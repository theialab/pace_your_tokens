/**
 * A plain anchor in place of `next/link`.
 *
 * The standalone bundle carries no Next runtime, so a router-aware link has nothing to talk
 * to. `scripts/build-standalone.mjs` aliases `next/link` to this module, and the hrefs come
 * from `@/lib/source`, which already returns page-relative paths for a baked page.
 */

import type {AnchorHTMLAttributes, ReactNode} from 'react';

export default function Link({
    href,
    children,
    ...rest
}: {href: string; children: ReactNode} & AnchorHTMLAttributes<HTMLAnchorElement>) {
    return (
        <a href={href} {...rest}>
            {children}
        </a>
    );
}

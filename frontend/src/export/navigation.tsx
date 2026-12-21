/**
 * A plain location change in place of `next/navigation`.
 *
 * The standalone bundle carries no Next runtime, so a router has nothing to talk to.
 * `scripts/build-standalone.mjs` aliases `next/navigation` to this module. The components that
 * route -- `EpisodeSelect` and the index page's find field -- draw nothing on a baked page, so
 * this exists to satisfy the import; `push` assigns the location for the case where one does.
 */

export function useRouter() {
    return {
        push(href: string): void {
            window.location.assign(href);
        },
        replace(href: string): void {
            window.location.replace(href);
        },
        back(): void {
            window.history.back();
        },
    };
}

import type {NextConfig} from 'next';

/**
 * The page talks to `a11 serve` over a WebSocket it opens itself, so nothing here
 * proxies or rewrites. The self-contained export is built by
 * `scripts/build-standalone.mjs` rather than by `next build`, since Next's chunk loader
 * requires each script element to name a file under `/_next/`. `serverActions` stays unconfigured because the app declares
 * none: every component under `src/app` is a client component, and the only data
 * crossing the boundary is A11 node fragments over that socket.
 */
const nextConfig: NextConfig = {
    distDir: process.env.NEXT_DIST_DIR || '.next',
    reactStrictMode: true,
    // `next dev` would otherwise write an AGENTS.md into the tree.
    agentRules: false,
    // The a11 WASM runtime hands a SharedArrayBuffer to its worker, which a page may do only
    // when it is cross-origin isolated. Every asset is same-origin, so `require-corp` costs
    // nothing; the WebSocket to `a11 serve` is not subject to it.
    async headers() {
        return [
            {
                source: '/:path*',
                headers: [
                    {key: 'Cross-Origin-Opener-Policy', value: 'same-origin'},
                    {key: 'Cross-Origin-Embedder-Policy', value: 'require-corp'},
                ],
            },
        ];
    },
    experimental: {
        // Deserialising a request body into a React payload is the surface
        // CVE-2025-55182 exploited. No Server Action means no such body is accepted.
        serverActions: {allowedOrigins: []},
    },
};

export default nextConfig;

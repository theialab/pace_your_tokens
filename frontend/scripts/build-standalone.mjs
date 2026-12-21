/**
 * Build the exported page's script and stylesheet.
 *
 * esbuild bundles `src/export/standalone.tsx` into one IIFE, aliasing `next/link`,
 * `next/navigation` and the
 * connection provider away so no Next runtime and no socket client reach the bundle. PostCSS
 * runs Tailwind over `src/app/globals.css` the same way the dev server does. Both land in
 * `dist-standalone/`, which `scripts/export_site.py` inlines into one HTML file per page.
 *
 *     node scripts/build-standalone.mjs
 */

import {mkdir, readFile, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

import * as esbuild from 'esbuild';
import postcss from 'postcss';
import tailwind from '@tailwindcss/postcss';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const out = path.join(root, 'dist-standalone');

async function script() {
    const built = await esbuild.build({
        entryPoints: [path.join(root, 'src/export/standalone.tsx')],
        bundle: true,
        write: false,
        minify: true,
        format: 'iife',
        target: ['es2022'],
        jsx: 'automatic',
        loader: {'.css': 'empty'},
        define: {'process.env.NODE_ENV': '"production"', 'process.env.NEXT_PUBLIC_A11_BAKED': '"1"'},
        alias: {
            'next/link': path.join(root, 'src/export/link.tsx'),
            'next/navigation': path.join(root, 'src/export/navigation.tsx'),
            '@/lib/a11/provider': path.join(root, 'src/export/provider.tsx'),
        },
        // `@` is tsconfig's alias for `src`; esbuild resolves it from this map rather than
        // reading tsconfig paths for a build outside Next.
        tsconfig: path.join(root, 'tsconfig.json'),
        logLevel: 'warning',
    });
    return built.outputFiles[0].text;
}

async function stylesheet() {
    const source = path.join(root, 'src/app/globals.css');
    const css = await readFile(source, 'utf8');
    const result = await postcss([tailwind()]).process(css, {from: source});
    return result.css;
}

const [js, css] = await Promise.all([script(), stylesheet()]);
await mkdir(out, {recursive: true});
await writeFile(path.join(out, 'app.js'), js);
await writeFile(path.join(out, 'app.css'), css);
console.log(`app.js ${(js.length / 1000).toFixed(0)} kB, app.css ${(css.length / 1000).toFixed(0)} kB`);

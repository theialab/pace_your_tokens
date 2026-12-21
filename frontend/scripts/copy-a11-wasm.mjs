/**
 * Copy the a11 client's packaged WASM loaders into `public/a11-wasm/`.
 *
 * `A11Runtime.create` imports `index.mjs` and `native.mjs` (and the content-hashed modules
 * and `.wasm` files they name) from a directory URL at runtime, outside the bundler, so the
 * browser has to be able to fetch them. `client.ts` points `assetsBaseUrl` at this folder.
 * Runs before `dev` and `build`, and after `npm install`, so it always matches the
 * installed package version.
 *
 *     node scripts/copy-a11-wasm.mjs
 */

import {cp, mkdir, rm} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const source = path.join(root, 'node_modules/a11/dist/wasm');
const target = path.join(root, 'public/a11-wasm');

await rm(target, {recursive: true, force: true});
await mkdir(target, {recursive: true});
await cp(source, target, {
    recursive: true,
    // Type declarations are of no use to a browser.
    filter: (file) => !/\.d\.m?ts$/.test(file),
});
console.log(`a11 wasm loaders copied to ${path.relative(root, target)}`);

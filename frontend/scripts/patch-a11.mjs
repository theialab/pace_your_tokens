/**
 * Make the a11 client's base64 check linear.
 *
 * In `@curiositystack/a11` 0.10.1, every chunk read from a node passes through
 * `base64Decode`, which validates the text with `/^(?:[A-Za-z0-9+/]{4})*(...)?$/`. V8 keeps
 * one backtracking entry per repetition of that group, so a payload of a few megabytes (an
 * episode's dashboard) overflows the regexp stack and the read fails with
 * `INVALID_ARGUMENT: Invalid WireMessage JSON value.`. `base64Decode` has already checked
 * that the length is a multiple of four, so a character class followed by at most two `=`
 * accepts exactly the same strings without the repeated group.
 *
 * Drop this script, and its `postinstall` entry, once a release carries the fix.
 *
 *     node scripts/patch-a11.mjs
 */

import {readFile, writeFile} from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const file = path.join(root, 'node_modules/a11/dist/bytes.js');

const before = '!/^(?:[A-Za-z0-9+/]{4})*(?:[A-Za-z0-9+/]{2}==|[A-Za-z0-9+/]{3}=)?$/.test(value)';
const after = '!/^[A-Za-z0-9+/]*={0,2}$/.test(value)';

const source = await readFile(file, 'utf8');
if (source.includes(after)) {
    console.log('a11 base64 check already patched');
} else if (source.includes(before)) {
    await writeFile(file, source.replace(before, after));
    console.log('a11 base64 check patched');
} else {
    throw new Error(`${file}: the base64 check has changed; revisit scripts/patch-a11.mjs`);
}

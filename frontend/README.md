# frontend

The episode dashboard: Next.js, React and Tailwind over the A11 action server. It lists recorded
episodes at `/` and replays one at `/episodes/<id>`: the map, the sensor frames, the semantic
and text maps, the model conversation and the action log, with a scrubber over the steps.

The page holds no copy of an episode. It opens one A11 session to `scripts/serve.py` and calls
the dashboard actions (`list_episodes`, `get_episode`, `get_conversation`, `get_replay`), so it
draws what the backend holds at that moment. It builds its schemas from the server's
`__list_actions__` builtin, so a port added in Python reaches the page without an edit here.

## Build the dashboard

Node 20.9 or later. If Node is absent, install an LTS runtime locally:

```sh
uvx nodeenv --node=lts .node-env
export PATH="$PWD/.node-env/bin:$PATH"
```

From the repository root, install the locked dependencies and name the backend:

```sh
npm ci --prefix frontend
cp -n frontend/.env.example frontend/.env.local
```

`.env.local` sets the WebSocket address of the action server. The path is `/a11`, and the
variable carries the `NEXT_PUBLIC_` prefix because the browser reads it:

```
NEXT_PUBLIC_A11_SERVER=ws://127.0.0.1:8011/a11
```

## Serve the dashboard

Start the backend, then the page:

```sh
a11 serve scripts/serve.py --ws --ws-port 8011
npm run dev --prefix frontend                        # http://localhost:3011
```

`npm run build --prefix frontend` and `npm start --prefix frontend` serve the production build on
port 3011. A page served over `https://` may refuse a plaintext `ws://` socket; give the backend
`--cert` and `--privkey` and point the variable at `wss://`.

## Export episodes as static pages

```sh
python scripts/export_site.py --out site --limit 20
```

The script writes one HTML file per episode holding the script, the stylesheet and that
episode's record, conversation and replay. A page opens from `file://` with no server and no
socket. `--episode <id>` (repeatable) and `--dataset <name>` select episodes. The script builds the bundle with `node frontend/scripts/build-standalone.mjs` (`npm run export`).

## Scripts

| command | action |
| --- | --- |
| `npm run dev` | development server on port 3011 |
| `npm run build`, `npm start` | production build and server on port 3011 |
| `npm run typecheck` | `tsc --noEmit` |
| `npm run export` | build the standalone bundle into `dist-standalone/` |

## Source layout

| path | content |
| --- | --- |
| `src/lib/a11/` | the A11 session, its React provider and the payload types |
| `src/lib/source.ts` | one read per question, from the socket or from baked data |
| `src/lib/replay.ts` | `get_replay` deltas, folded one step at a time |
| `src/app/` | the episode index and the episode route |
| `src/components/` | the views those pages compose |
| `src/export/` | the standalone page's entry and its stubs for the Next runtime and the socket client |

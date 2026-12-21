/**
 * Paint an occupancy grid's three cell layers into offscreen canvases.
 *
 * Each layer is one pixel per cell -- a few hundred on a side for a house floor -- and the view scales
 * it up with smoothing off, so a frame draws three `drawImage` calls. Only the layer whose data
 * changed is repainted: the base once per floor, the semantic layer when a capture delta lands,
 * and the fog whenever the walker moves.
 *
 * Colours are literals, since `ImageData` takes RGB numbers. They track `globals.css` -- ground,
 * panel and rule for the surface, and the palette `get_live_map` carries for the semantic
 * classes.
 */

import type {Cells} from '@/lib/live/grid';

/** Cells the navmesh calls unwalkable. Darker than the page's own ground. */
const BLOCKED_RGB: [number, number, number] = [10, 25, 46];

/** Cells a body can stand in, a step above `--color-panel` so the floorplan reads under the
    fog's dimmest lit tier. */
const WALKABLE_RGB: [number, number, number] = [31, 76, 122];

/** Cells a capture found wall geometry in, the wall fill the semantic palette carries. */
const WALL_RGB: [number, number, number] = [219, 228, 236];

/** Walkable floor revealed by the horizontal 2D cone without a camera-frustum class. */
const CONE_FLOOR_RGB: [number, number, number] = [52, 76, 96];

/** The CSS form of `CONE_FLOOR_RGB`, for the map legend. */
export const CONE_FLOOR_HEX = '#344c60';

/** Obstacle: bearings where depth returned nothing, as past a window or a mesh hole. It covers
    the navmesh colour beneath. */
const NO_RETURN_RGB: [number, number, number] = [72, 48, 60];

/** The CSS form of `NO_RETURN_RGB`, for the map legend. */
export const NO_RETURN_HEX = '#48303c';

/** Cells a collision kept the body's centre out of, `mapshot.CONTACT_RGB`. */
const CONTACT_RGB: [number, number, number] = [255, 0, 255];

/**
 * The CSS forms of the layers under the semantic palette, for the map legend.
 *
 * `agent.mapping.mapshot` names the same six in the band it draws under a served PNG,
 * so a page and a model read one key.
 */
export const LAYER_HEX = {
    unseen: '#040a14',
    walkable: '#1f4c7a',
    coneFloor: CONE_FLOOR_HEX,
    noReturn: NO_RETURN_HEX,
    wall: '#dbe4ec',
    contact: '#ff00ff',
} as const;

/** A cell the view cone covers now. Dimmed rather than clear, so the semantic colours under
    the fog read at one strength across the map. */
const VISIBLE_FOG: [number, number, number, number] = [2, 10, 20, 0.06];

/** A cell seen earlier but out of view now, as `eval/live_game_source.html` tints it. */
const SEEN_FOG: [number, number, number, number] = [2, 10, 20, 0.4];

/** A cell no capture has ever reached: opaque, so nothing of the house shows through until
    the walk sweeps it. */
const UNSEEN_FOG: [number, number, number, number] = [4, 10, 20, 1];

/**
 * What `LiveMapCanvas` strokes and fills over those layers.
 *
 * A canvas context takes a colour string rather than a CSS variable, so each entry restates the
 * token beside its name and this is the one place the map's own marks are written.
 */
export const MARKS = {
    /** `--color-step`, the route the walk is following. */
    route: 'rgba(94,200,255,0.55)',
    /** `--color-target`, the ringed point and its label. */
    markRing: 'rgba(255,215,0,0.75)',
    markInner: 'rgba(255,215,0,0.95)',
    /** `--color-player`, the walker and the trail behind it. */
    playerFill: '#ff6a52',
    trail: 'rgba(255,106,82,0.85)',
    /** The two edges of the cone the player looks down, dashed and lighter than the walker. */
    cone: 'rgba(255,177,153,0.5)',
    /** `--color-target`, a closed subtask's stop. */
    stop: '#ffd700',
} as const;

/** The faintest a chained episode's earliest subtask trail reads, beside `MARKS.trail`'s. */
const TRAIL_FIRST_ALPHA = 0.2;
const TRAIL_LAST_ALPHA = 0.85;

/**
 * A chained episode's trail colour for subtask `index`, in the walker's red: the subtask in
 * play, `last`, at full strength and each earlier one fainter by how far back it is, the
 * first, `first`, faintest.
 */
export function subtaskColour(index: number, first: number, last: number): string {
    const share = last > first ? (index - first) / (last - first) : 1;
    const alpha = TRAIL_FIRST_ALPHA + (TRAIL_LAST_ALPHA - TRAIL_FIRST_ALPHA) * share;
    return `rgba(255,106,82,${alpha.toFixed(2)})`;
}

/** Where a closed subtask stopped, numbered from 1, and whether its stop solved it. */
export interface SubtaskStop {
    x: number;
    z: number;
    number: number;
    solved: boolean;
}

/** A grid-resolution canvas and the pixels behind it. */
export interface Layer {
    canvas: HTMLCanvasElement;
    image: ImageData;
}

/** A blank layer sized to the grid. */
export function makeLayer(gw: number, gh: number): Layer {
    const canvas = document.createElement('canvas');
    canvas.width = gw;
    canvas.height = gh;
    const context = canvas.getContext('2d');
    if (context === null) throw new Error('this browser gives no 2d canvas context');
    return {canvas, image: context.createImageData(gw, gh)};
}

/** Write a layer's pixels back to its canvas. Call after any run of `setPixel`. */
export function commit(layer: Layer): void {
    layer.canvas.getContext('2d')?.putImageData(layer.image, 0, 0);
}

function setPixel(image: ImageData, cell: number, r: number, g: number, b: number, a: number): void {
    const at = cell * 4;
    image.data[at] = r;
    image.data[at + 1] = g;
    image.data[at + 2] = b;
    image.data[at + 3] = a;
}

/** Paint walkable and unwalkable from the navmesh alone. One call per floor. */
export function paintBase(layer: Layer, cells: Cells): void {
    const total = cells.gw * cells.gh;
    for (let cell = 0; cell < total; cell += 1) {
        const [r, g, b] = cells.blockedAt(cell) ? BLOCKED_RGB : WALKABLE_RGB;
        setPixel(layer.image, cell, r, g, b, 255);
    }
    commit(layer);
}

/** `#rrggbb` as three channel values, black for anything unparseable. */
export function parseHex(hex: string): [number, number, number] {
    const match = /^#?([0-9a-f]{6})$/i.exec(hex.trim());
    if (match === null) return [0, 0, 0];
    const value = Number.parseInt(match[1], 16);
    return [(value >> 16) & 255, (value >> 8) & 255, value & 255];
}

/**
 * Paint the cells a capture delta set, and the obstacles it found.
 *
 * Additive: the layer keeps every earlier capture's cells, so the map grows as a walk
 * proceeds. Semantic evidence paints over generic depth obstacles, and floor over no-return cells.
 */
export function paintSemantic(
    layer: Layer,
    palette: [number, number, number][],
    cells: number[],
    classes: number[],
    wallCells: number[] = [],
    floorCells: number[] = [],
    freeCells: number[] = [],
    contactCells: number[] = [],
): void {
    for (const cell of floorCells) {
        const at = cell * 4;
        // A later movement delta may sweep ground a previous camera capture classified.
        // Preserve that stronger evidence while filling previously blank semantic pixels.
        if (layer.image.data[at + 3] !== 0 && !isNoReturn(layer, at)) continue;
        setPixel(
            layer.image,
            cell,
            CONE_FLOOR_RGB[0],
            CONE_FLOOR_RGB[1],
            CONE_FLOOR_RGB[2],
            255,
        );
    }
    for (const cell of wallCells) {
        setPixel(layer.image, cell, WALL_RGB[0], WALL_RGB[1], WALL_RGB[2], 255);
    }
    for (let i = 0; i < cells.length; i += 1) {
        const colour = palette[classes[i]];
        if (colour === undefined) continue;
        setPixel(layer.image, cells[i], colour[0], colour[1], colour[2], 255);
    }
    // `agent.mapping.mapshot.no_return` keeps the same one-cell margin from painted
    // evidence, so the gaps between distant floor returns stay out of this layer.
    for (const cell of freeCells) {
        if (layer.image.data[cell * 4 + 3] !== 0 || besidePainted(layer, cell)) continue;
        setPixel(
            layer.image,
            cell,
            NO_RETURN_RGB[0],
            NO_RETURN_RGB[1],
            NO_RETURN_RGB[2],
            255,
        );
    }
    for (const cell of contactCells) {
        setPixel(layer.image, cell, CONTACT_RGB[0], CONTACT_RGB[1], CONTACT_RGB[2], 255);
    }
    commit(layer);
}

function besidePainted(layer: Layer, cell: number): boolean {
    const {width, height} = layer.image;
    const row = Math.floor(cell / width);
    const col = cell % width;
    for (let dRow = -1; dRow <= 1; dRow += 1) {
        for (let dCol = -1; dCol <= 1; dCol += 1) {
            const r = row + dRow;
            const c = col + dCol;
            if (r < 0 || r >= height || c < 0 || c >= width) continue;
            const at = (r * width + c) * 4;
            if (layer.image.data[at + 3] !== 0 && !isNoReturn(layer, at)) return true;
        }
    }
    return false;
}

function isNoReturn(layer: Layer, at: number): boolean {
    const data = layer.image.data;
    return (
        data[at] === NO_RETURN_RGB[0]
        && data[at + 1] === NO_RETURN_RGB[1]
        && data[at + 2] === NO_RETURN_RGB[2]
    );
}

/**
 * Paint the fog in three tiers, over everything below it.
 *
 * A cell in view now carries `VISIBLE_FOG`, one seen earlier `SEEN_FOG`, and one no capture
 * has reached `UNSEEN_FOG`, which is opaque: the house shows only where the walk has swept.
 * Repainted whole on every move -- the visible set changes entirely each step, so there is no
 * smaller delta to apply.
 */
export function paintFog(layer: Layer, seen: Set<number>, visible: Set<number>): void {
    const total = layer.image.width * layer.image.height;
    for (let cell = 0; cell < total; cell += 1) {
        const [r, g, b, alpha] = visible.has(cell)
            ? VISIBLE_FOG
            : seen.has(cell)
              ? SEEN_FOG
              : UNSEEN_FOG;
        setPixel(layer.image, cell, r, g, b, Math.round(alpha * 255));
    }
    commit(layer);
}

/** Clear the fog entirely, for a view that draws the whole house. */
export function clearFog(layer: Layer): void {
    const total = layer.image.width * layer.image.height;
    for (let cell = 0; cell < total; cell += 1) setPixel(layer.image, cell, 0, 0, 0, 0);
    commit(layer);
}

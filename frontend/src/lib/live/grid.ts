/**
 * Read an `OccupancyGrid` in world metres: cells, walls, paths and what a pose can see.
 *
 * The grid carries the real world position of cell (0, 0) and its own cell edge, so the affine
 * between a habitat pose and a cell index is exact and there is no fitting step. Everything
 * else here is built on `Cells`, which unpacks the bit array once and answers the rest against
 * it.
 *
 * Movement on `/debug` is client-side against `canStep`, so a keystroke costs no round trip.
 * The navmesh is the only authority on where a body may stand: habitat builds it against the
 * agent's own radius, and a capture's wall cells are drawn, never obstacles. A capture can put
 * body-band wall cells on ground the navmesh calls walkable -- a small share of the floor, but
 * enough of it inside doorways to seal several of them shut.
 */

import type {OccupancyGrid} from '@/lib/a11/types';

/** How far a look reaches, in metres. The sensor's own useful depth on an indoor scene. */
export const VIEW_RADIUS_M = 5;

/** The cone a look opens, in radians: the habitat rig's 79-degree horizontal field. */
export const VIEW_ANGLE = (79 * Math.PI) / 180;

/** One floor's cells, unpacked once. `blocked` is the navmesh's answer and never changes. */
export class Cells {
    readonly gw: number;
    readonly gh: number;
    readonly minX: number;
    readonly minZ: number;
    readonly voxel: number;
    readonly floorY: number;
    readonly floorIndex: number;
    private readonly blocked: Uint8Array;

    constructor(grid: OccupancyGrid) {
        this.gw = grid.gw;
        this.gh = grid.gh;
        this.minX = grid.min_x;
        this.minZ = grid.min_z;
        this.voxel = grid.voxel_m;
        this.floorY = grid.floor_y;
        this.floorIndex = grid.floor_index;
        this.blocked = unpackBits(grid.blocked, grid.gw * grid.gh);
    }

    /** Row-major cell index for a world position, or -1 outside the grid. */
    cellAt(x: number, z: number): number {
        const col = Math.floor((x - this.minX) / this.voxel);
        const row = Math.floor((z - this.minZ) / this.voxel);
        if (col < 0 || row < 0 || col >= this.gw || row >= this.gh) return -1;
        return row * this.gw + col;
    }

    /** The world centre of a cell. */
    worldOf(cell: number): {x: number; z: number} {
        const row = Math.floor(cell / this.gw);
        const col = cell - row * this.gw;
        return {
            x: this.minX + (col + 0.5) * this.voxel,
            z: this.minZ + (row + 0.5) * this.voxel,
        };
    }

    /** Whether the navmesh marks a cell unwalkable. Off-grid counts as blocked. */
    blockedAt(cell: number): boolean {
        if (cell < 0) return true;
        return (this.blocked[cell >> 3] & (1 << (cell & 7))) !== 0;
    }

    /** Whether a world position is somewhere a body can stand. */
    walkable(x: number, z: number): boolean {
        return !this.blockedAt(this.cellAt(x, z));
    }

    /**
     * Whether a body may move to a world position.
     *
     * The destination cell alone, with no body box around it. habitat builds the navmesh
     * against `agent.sim.sim.AGENT_RADIUS_M` already, so a walkable cell is a legal
     * body position and a second radius test only takes clearance away twice.
     *
     * From a seeded start this reaches nearly every walkable cell of a floor, where an 18 cm
     * four-corner box on the same grid reaches a fraction of a square metre.
     */
    canStep(toX: number, toZ: number): boolean {
        return this.walkable(toX, toZ);
    }

    /**
     * Whether a body can travel the straight line between two world points.
     *
     * A wall at the far end fails here and passes `lineVisible`: the fog lights the wall it
     * reaches, and a route's lookahead refuses to end inside one.
     */
    clearLine(fromX: number, fromZ: number, toX: number, toZ: number): boolean {
        const steps = Math.ceil(Math.hypot(toX - fromX, toZ - fromZ) / this.voxel);
        for (let i = 1; i <= steps; i += 1) {
            const t = i / steps;
            const cell = this.cellAt(fromX + (toX - fromX) * t, fromZ + (toZ - fromZ) * t);
            if (this.blockedAt(cell)) return false;
        }
        return true;
    }

    /** Whether observed wall geometry leaves a straight line unobstructed. */
    lineVisible(
        fromX: number,
        fromZ: number,
        toX: number,
        toZ: number,
        occluders: ReadonlySet<number>,
    ): boolean {
        const steps = Math.ceil(Math.hypot(toX - fromX, toZ - fromZ) / this.voxel);
        for (let i = 1; i <= steps; i += 1) {
            const t = i / steps;
            const cell = this.cellAt(fromX + (toX - fromX) * t, fromZ + (toZ - fromZ) * t);
            if (cell < 0) return false;
            // The endpoint's own cell may be a wall, which the fog still lights.
            if (occluders.has(cell)) return i === steps;
        }
        return true;
    }

    /**
     * Every cell a pose can see: inside the cone, within reach, and not behind an observed wall.
     *
     * One ray per cell-width of arc at the far edge, marched a cell at a time, stopping at the
     * first depth-derived obstruction. The obstructing cell is included, so the wall the walker
     * faces lights up with the floor in front of it. Navmesh holes constrain movement but do not
     * occlude the camera.
     */
    sweepCone(
        x: number,
        z: number,
        heading: number,
        occluders: ReadonlySet<number>,
        radius = VIEW_RADIUS_M,
    ): Set<number> {
        const seen = new Set<number>();
        const arc = (radius * VIEW_ANGLE) / this.voxel;
        const rays = Math.max(24, Math.ceil(arc));
        const reach = Math.ceil(radius / this.voxel);
        for (let r = 0; r <= rays; r += 1) {
            const angle = heading - VIEW_ANGLE / 2 + (VIEW_ANGLE * r) / rays;
            const dx = Math.sin(angle) * this.voxel;
            const dz = Math.cos(angle) * this.voxel;
            let px = x;
            let pz = z;
            for (let step = 0; step < reach; step += 1) {
                px += dx;
                pz += dz;
                const cell = this.cellAt(px, pz);
                if (cell < 0) break;
                seen.add(cell);
                if (occluders.has(cell)) break;
            }
        }
        seen.add(this.cellAt(x, z));
        seen.delete(-1);
        return seen;
    }

    /**
     * The shortest walkable route between two world points, as cell indices.
     *
     * 8-connected Dijkstra over the walkable cells, diagonals costed at sqrt(2). Empty where
     * either end is unwalkable or no route exists.
     */
    path(fromX: number, fromZ: number, toX: number, toZ: number): number[] {
        const start = this.cellAt(fromX, fromZ);
        const goal = this.cellAt(toX, toZ);
        if (start < 0 || goal < 0 || this.blockedAt(start) || this.blockedAt(goal)) return [];
        const cost = new Map<number, number>([[start, 0]]);
        const came = new Map<number, number>();
        // Linear scan for the cheapest cell: the frontier stays in the low hundreds for the
        // door-to-door distances a walk asks about.
        const frontier: number[] = [start];
        while (frontier.length > 0) {
            let best = 0;
            for (let i = 1; i < frontier.length; i += 1) {
                if ((cost.get(frontier[i]) ?? Infinity) < (cost.get(frontier[best]) ?? Infinity)) {
                    best = i;
                }
            }
            const cell = frontier.splice(best, 1)[0];
            if (cell === goal) break;
            const here = cost.get(cell) ?? Infinity;
            const row = Math.floor(cell / this.gw);
            const col = cell - row * this.gw;
            for (let dr = -1; dr <= 1; dr += 1) {
                for (let dc = -1; dc <= 1; dc += 1) {
                    if (dr === 0 && dc === 0) continue;
                    const nr = row + dr;
                    const nc = col + dc;
                    if (nr < 0 || nc < 0 || nr >= this.gh || nc >= this.gw) continue;
                    const next = nr * this.gw + nc;
                    if (this.blockedAt(next)) continue;
                    const step = dr !== 0 && dc !== 0 ? Math.SQRT2 : 1;
                    const through = here + step;
                    if (through >= (cost.get(next) ?? Infinity)) continue;
                    cost.set(next, through);
                    came.set(next, cell);
                    frontier.push(next);
                }
            }
        }
        if (!came.has(goal) && goal !== start) return [];
        const route = [goal];
        let cursor = goal;
        while (cursor !== start) {
            const previous = came.get(cursor);
            if (previous === undefined) return [];
            route.push(previous);
            cursor = previous;
        }
        return route.reverse();
    }

    /**
     * The largest 4-connected run of walkable cells on this floor.
     *
     * A floor's navmesh can rasterise into several components, the largest holding nearly
     * every walkable cell. Placement draws from this one; a smaller component is a balcony or
     * a stair landing.
     */
    largestComponent(): Set<number> {
        const total = this.gw * this.gh;
        const assigned = new Uint8Array(total);
        let best = new Set<number>();
        for (let seed = 0; seed < total; seed += 1) {
            if (assigned[seed] === 1 || this.blockedAt(seed)) continue;
            const component = new Set<number>([seed]);
            const queue = [seed];
            assigned[seed] = 1;
            while (queue.length > 0) {
                const cell = queue.pop() as number;
                const row = Math.floor(cell / this.gw);
                const col = cell - row * this.gw;
                for (const [dr, dc] of [
                    [1, 0],
                    [-1, 0],
                    [0, 1],
                    [0, -1],
                ]) {
                    const nr = row + dr;
                    const nc = col + dc;
                    if (nr < 0 || nc < 0 || nr >= this.gh || nc >= this.gw) continue;
                    const next = nr * this.gw + nc;
                    if (assigned[next] === 1 || this.blockedAt(next)) continue;
                    assigned[next] = 1;
                    component.add(next);
                    queue.push(next);
                }
            }
            if (component.size > best.size) best = component;
        }
        return best;
    }

    /**
     * The nearest cell a body can stand in, searched outward from a world position.
     *
     * A click lands anywhere -- inside a wall, on a piece of furniture, outside the house --
     * and this resolves it to a cell a body can stand in. -1 where the whole grid is blocked.
     */
    nearestWalkable(x: number, z: number, reach = 60): number {
        const from = this.cellAt(x, z);
        if (from >= 0 && !this.blockedAt(from)) return from;
        const row0 = Math.floor((z - this.minZ) / this.voxel);
        const col0 = Math.floor((x - this.minX) / this.voxel);
        for (let ring = 1; ring <= reach; ring += 1) {
            for (let dr = -ring; dr <= ring; dr += 1) {
                for (let dc = -ring; dc <= ring; dc += 1) {
                    if (Math.max(Math.abs(dr), Math.abs(dc)) !== ring) continue;
                    const row = row0 + dr;
                    const col = col0 + dc;
                    if (row < 0 || col < 0 || row >= this.gh || col >= this.gw) continue;
                    const cell = row * this.gw + col;
                    if (!this.blockedAt(cell)) return cell;
                }
            }
        }
        return -1;
    }

    /**
     * A cell path sampled at a fixed spacing, as world points to steer through.
     *
     * Every point sits on a cell the route already proved walkable, so a walker that steers
     * from one to the next stays inside the corridor Dijkstra found.
     *
     * The first point is dropped -- it is where the walker already stands -- and the last cell
     * is always kept, so the walk ends where it was sent.
     */
    waypoints(route: number[], spacingCells = 7): {x: number; z: number}[] {
        const out: {x: number; z: number}[] = [];
        for (let i = spacingCells; i < route.length; i += spacingCells) {
            out.push(this.worldOf(route[i]));
        }
        const last = route[route.length - 1];
        if (last !== undefined) {
            const end = this.worldOf(last);
            const tail = out[out.length - 1];
            if (tail === undefined || tail.x !== end.x || tail.z !== end.z) out.push(end);
        }
        return out;
    }
}

/** One bit per cell, LSB first inside each byte, as `agent.mapping.wire.pack_bits` writes it. */
export function unpackBits(packed: Uint8Array | undefined, cells: number): Uint8Array {
    const bytes = new Uint8Array((cells + 7) >> 3);
    if (packed !== undefined) bytes.set(packed.subarray(0, bytes.length));
    return bytes;
}

/**
 * The world direction a heading points, as ``[dx, dz]`` of unit length.
 *
 * `agent.sim.heading_of` measures the angle as ``atan2(forward_x, forward_z)``, so
 * the forward vector is ``(sin h, cos h)`` and an identity rotation reads as heading pi,
 * pointing down -Z, which is where a habitat camera looks.
 */
/**
 * Every cell one surveyed layer or one capture delta has evidence for.
 *
 * Four sets carry that evidence: the classified cells, the wall geometry, the obstructing
 * geometry inside the body-height band, and the revealed navigable floor. A cell in any of
 * them is a cell the walk has seen, so the fog lifts off all four together — the footprint of a
 * chair the body looked straight past is seen, even though no body can stand on it.
 */
/**
 * The captures up to ``through``, folded into the one surveyed layer a map is drawn from.
 *
 * A cell named by more than one capture takes the class of the last one to name it, which is
 * the order the survey settled them in. Folding to a step's own capture count draws the map as
 * that step left it rather than the map the whole episode ended with.
 */
export function surveyedThrough(
    deltas: {
        sequence: number;
        floor_index: number;
        cells?: number[];
        classes?: number[];
        wall_cells?: number[];
        nav_wall_cells?: number[];
        floor_cells?: number[];
        free_cells?: number[];
    }[],
    floorIndex: number,
    through: number,
): {
    floor_index: number;
    cells: number[];
    classes: number[];
    wall_cells: number[];
    nav_wall_cells: number[];
    floor_cells: number[];
    free_cells: number[];
    captures: number;
} {
    let folded = 0;
    const classOf = new Map<number, number>();
    const wall = new Set<number>();
    const navWall = new Set<number>();
    const floor = new Set<number>();
    const free = new Set<number>();
    for (const delta of deltas) {
        if (delta.floor_index !== floorIndex || delta.sequence > through) continue;
        folded += 1;
        (delta.cells ?? []).forEach((cell, index) => {
            classOf.set(cell, (delta.classes ?? [])[index] ?? 0);
        });
        for (const cell of delta.wall_cells ?? []) wall.add(cell);
        for (const cell of delta.nav_wall_cells ?? []) navWall.add(cell);
        for (const cell of delta.floor_cells ?? []) floor.add(cell);
        for (const cell of delta.free_cells ?? []) free.add(cell);
    }
    return {
        floor_index: floorIndex,
        cells: [...classOf.keys()],
        classes: [...classOf.values()],
        wall_cells: [...wall],
        nav_wall_cells: [...navWall],
        floor_cells: [...floor],
        free_cells: [...free],
        captures: folded,
    };
}

export function sweptCells(layer: {
    cells?: number[];
    wall_cells?: number[];
    nav_wall_cells?: number[];
    floor_cells?: number[];
    free_cells?: number[];
} | null | undefined): Set<number> {
    return new Set([
        ...(layer?.cells ?? []),
        ...(layer?.wall_cells ?? []),
        ...(layer?.nav_wall_cells ?? []),
        ...(layer?.floor_cells ?? []),
        ...(layer?.free_cells ?? []),
    ]);
}

export function forwardOf(heading: number): [number, number] {
    return [Math.sin(heading), Math.cos(heading)];
}

/** The floor whose surface a world height sits nearest. */
export function floorFor(grids: OccupancyGrid[], y: number): number {
    let best = 0;
    let bestGap = Infinity;
    grids.forEach((grid, index) => {
        const gap = Math.abs(grid.floor_y - y);
        if (gap < bestGap) {
            best = index;
            bestGap = gap;
        }
    });
    return best;
}

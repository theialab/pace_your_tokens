'use client';

/**
 * Draw one floor of a live house top-down, and whatever is standing on it.
 *
 * Both live views draw through this: the episode page's panel, where the pose comes from the
 * replay scrubber, and the free-roam page, where it comes from the keyboard. The component owns
 * the three grid-resolution layers `@/lib/live/render` paints and the camera that frames them;
 * everything above the grid -- object footprints, the trail, the player -- is drawn in world
 * metres each frame.
 *
 * Under fog the camera starts on the surveyed cells, then stays put until the player reaches
 * its dead zone. New evidence therefore does not move a stationary player on screen. Without
 * fog the camera frames the floor and follows the player within its bounds.
 *
 * Under fog the unseen tint fills the viewport rather than the floor's rectangle, so the edge of
 * what is drawn is the edge of the survey and the surround says nothing about the house's size.
 */

import {useEffect, useMemo, useRef, useState} from 'react';

import type {LiveMap, Frontier} from '@/lib/a11/types';
import {Cells, VIEW_ANGLE, VIEW_RADIUS_M, sweptCells} from '@/lib/live/grid';
import {
    LAYER_HEX,
    MARKS,
    subtaskColour,
    type SubtaskStop,
    clearFog,
    commit,
    makeLayer,
    paintBase,
    paintFog,
    paintSemantic,
    parseHex,
    type Layer,
} from '@/lib/live/render';

/** Where the player stands, and the direction faced. */
export interface Pose {
    x: number;
    z: number;
    heading: number | null;
}

export interface LiveMapCanvasProps {
    /** Frontier clusters to edge in `frontierColour`, as the model's map edges them. */
    frontiers?: readonly Frontier[];
    frontierColour?: string;
    map: LiveMap;
    /** Which floor's grid to draw. */
    floorIndex: number;
    /** The unpacked cells for that floor, so the caller's collision and this share one object. */
    cells: Cells;
    /** Cells any capture has reached, dimmed rather than hidden. A new Set repaints the fog. */
    seen?: Set<number>;
    /** Cells in view now, drawn clear. A new Set repaints the fog. */
    visible?: Set<number>;
    /** Clear to draw the whole floor plainly, as a house with no walk shows it. */
    fog?: boolean;
    /** Where the player stands, or null for a view holding no player. */
    pose?: Pose | null;
    /** Archived camera pose; null hides the cone, omitted follows the body. */
    conePose?: Pose | null;
    /** The camera rig's horizontal field of view in degrees; omitted, `VIEW_ANGLE`'s. */
    coneDeg?: number;
    /** Ease between backend pose samples. Client-driven walks already arrive every frame. */
    smoothPose?: boolean;
    /** Poses walked so far, oldest first, in world metres. */
    trail?: number[][];
    /** A chained episode's subtask behind each `trail` pose; the trail takes its colours. */
    trailSubtask?: readonly number[];
    /** Where each closed subtask of a chained episode stopped. */
    stops?: readonly SubtaskStop[];
    /**
     * Node ids whose footprint to draw at all. HM3D gives every instance of a scene
     * an AABB, and a capture rendering the node admits its footprint here.
     */
    known?: ReadonlySet<string>;
    /** Node ids to outline: a capture's own visible set. */
    highlight?: ReadonlySet<string>;
    /** Pixels per metre, or null to frame the revealed area (the whole floor without fog). */
    zoom?: number | null;
    onZoom?: (zoom: number) => void;
    /** A click on the map, in world metres. */
    onPick?: (spot: {x: number; z: number}) => void;
    /** The route being walked, in world metres, drawn ahead of the player. */
    route?: {x: number; z: number}[];
    /** One point to ring, in world metres. A waypoint a caller chose, with its own label. */
    mark?: {x: number; z: number; label?: string} | null;
    /**
     * Handed a lookup from floor index to that floor's semantic layer, so the caller can paint
     * a capture delta into the floor it was taken on rather than the one being drawn. Must be
     * stable across renders; the layer effect depends on it.
     */
    semanticRef?: (layerFor: ((floorIndex: number) => Layer | null) | null) => void;
    className?: string;
}

/** The frontier edge of the model's map, `mapshot.FRONTIER_RGB`, where no survey names it. */
const FRONTIER_HEX = '#e10096';

/** How fast the camera closes the gap when it does have to move, 0 still and 1 instant. */
const EASE = 0.18;

/** Share of the viewport the player crosses freely before the camera is pushed along. */
const DEAD_ZONE = 0.7;


export function LiveMapCanvas({
    map,
    floorIndex,
    cells,
    seen,
    visible,
    fog = true,
    pose = null,
    conePose,
    coneDeg,
    smoothPose = false,
    trail = [],
    trailSubtask,
    stops = [],
    known,
    highlight,
    zoom = null,
    onZoom,
    onPick,
    route = [],
    mark = null,
    semanticRef,
    frontiers,
    frontierColour = FRONTIER_HEX,
    className,
}: LiveMapCanvasProps) {
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const camera = useRef<{x: number; z: number} | null>(null);
    const drawnScale = useRef<number | null>(null);
    const frame = useRef(0);

    // What changes every frame of a walk, held in a ref rather than read from the closure, so
    // the animation loop survives the sixty renders a second walking produces.
    const moving = useRef({
        pose, conePose, coneDeg, trail, trailSubtask, stops, known, highlight, zoom, route, mark,
        smoothPose,
    });
    moving.current = {
        pose, conePose, coneDeg, trail, trailSubtask, stops, known, highlight, zoom, route, mark,
        smoothPose,
    };
    const drawnPose = useRef<Pose | null>(null);

    useEffect(() => {
        camera.current = null;
        drawnScale.current = null;
        drawnPose.current = null;
    }, [floorIndex, map.dataset, map.house]);

    // The last frame's world-to-screen mapping, so a click resolves against what is on screen
    // rather than against a camera that has since eased somewhere else.
    const view = useRef<{cx: number; cz: number; scale: number} | null>(null);

    const palette = useMemo(
        () => (map.palette ?? []).map(parseHex),
        [map.palette],
    );
    const frontierLayer = useMemo(() => {
        if (frontiers === undefined || frontiers.length === 0) return null;
        const layer = makeLayer(cells.gw, cells.gh);
        const context = layer.canvas.getContext('2d');
        if (context === null) return null;
        context.fillStyle = frontierColour;
        for (const opening of frontiers) {
            if (opening.floor_index !== floorIndex) continue;
            for (const cell of opening.cells ?? []) {
                if (cell < 0 || cell >= cells.gw * cells.gh) continue;
                context.fillRect(cell % cells.gw, Math.floor(cell / cells.gw), 1, 1);
            }
        }
        return layer.canvas;
    }, [frontiers, frontierColour, cells.gw, cells.gh, floorIndex]);
    // One pass over the floor's walkable cells, redone only when the floor changes.

    // One set of layers per floor, kept for the walk's lifetime. Switching floors and coming
    // back finds the semantic evidence and the fog as they were left.
    const byFloor = useRef(new Map<number, {base: Layer; semantic: Layer; fog: Layer}>());
    const layerMap = useRef('');
    const [built, setBuilt] = useState<{base: Layer; semantic: Layer; fog: Layer} | null>(null);

    useEffect(() => {
        const cache = byFloor.current;
        const mapId = `${map.dataset}/${map.house}`;
        if (layerMap.current !== mapId) {
            cache.clear();
            layerMap.current = mapId;
        }
        let layers = cache.get(cells.floorIndex);
        if (layers === undefined) {
            layers = {
                base: makeLayer(cells.gw, cells.gh),
                semantic: makeLayer(cells.gw, cells.gh),
                fog: makeLayer(cells.gw, cells.gh),
            };
            paintBase(layers.base, cells);
            commit(layers.semantic);
            cache.set(cells.floorIndex, layers);
        }
        setBuilt(layers);
    }, [cells, map.dataset, map.house]);

    // Paint complete survey state when layers appear or the survey grows.
    // Callers use `semanticRef` only for cells named by deltas.
    const surveyed = (map.surveyed ?? []).find(
        (layer) => layer.floor_index === cells.floorIndex,
    );
    // Complete map state is authoritative for fog as well as semantic paint. Callers may add
    // immediate client-side cone cells, but need not duplicate persisted capture bookkeeping.
    const persistedSeen = useMemo(() => sweptCells(surveyed), [surveyed]);
    const surveyedCells = useMemo(
        () => new Set([...(seen ?? []), ...persistedSeen, ...(visible ?? [])]),
        [seen, persistedSeen, visible],
    );
    const surveyBounds = useMemo(() => {
        let minX = Infinity;
        let minZ = Infinity;
        let maxX = -Infinity;
        let maxZ = -Infinity;
        for (const group of [persistedSeen, seen, visible]) {
            for (const cell of group ?? []) {
                if (cell < 0 || cell >= cells.gw * cells.gh) continue;
                const point = cells.worldOf(cell);
                minX = Math.min(minX, point.x - cells.voxel / 2);
                minZ = Math.min(minZ, point.z - cells.voxel / 2);
                maxX = Math.max(maxX, point.x + cells.voxel / 2);
                maxZ = Math.max(maxZ, point.z + cells.voxel / 2);
            }
        }
        return Number.isFinite(minX) ? {minX, minZ, maxX, maxZ} : null;
    }, [cells, persistedSeen, seen, visible]);

    useEffect(() => {
        if (built === null) return;
        built.semantic.image.data.fill(0);
        commit(built.semantic);
        if (surveyed === undefined || surveyed === null) return;
        paintSemantic(
            built.semantic,
            palette,
            surveyed.cells ?? [],
            surveyed.classes ?? [],
            surveyed.wall_cells ?? [],
            surveyed.floor_cells ?? [],
            surveyed.free_cells ?? [],
            surveyed.contact_cells ?? [],
        );
    }, [built, palette, surveyed]);

    useEffect(() => {
        semanticRef?.((floor: number) => byFloor.current.get(floor)?.semantic ?? null);
        return () => semanticRef?.(null);
    }, [semanticRef]);

    useEffect(() => {
        if (built === null) return;
        if (fog) {
            paintFog(
                built.fog,
                new Set([...(seen ?? []), ...persistedSeen]),
                visible ?? new Set(),
            );
        }
        else clearFog(built.fog);
    }, [built, fog, persistedSeen, seen, visible]);

    useEffect(() => {
        let running = true;
        function draw(): void {
            if (!running) return;
            frame.current = requestAnimationFrame(draw);
            const canvas = canvasRef.current;
            if (canvas === null || built === null) return;
            const context = canvas.getContext('2d');
            if (context === null) return;

            const ratio = window.devicePixelRatio || 1;
            const width = canvas.clientWidth;
            const height = canvas.clientHeight;
            if (canvas.width !== Math.round(width * ratio)) canvas.width = Math.round(width * ratio);
            if (canvas.height !== Math.round(height * ratio)) {
                canvas.height = Math.round(height * ratio);
            }
            context.setTransform(ratio, 0, 0, ratio, 0, 0);
            context.clearRect(0, 0, width, height);
            // The unseen tint covers the whole viewport, not the floor's own rectangle: a
            // surround in another colour draws where the house ends, which no capture revealed.
            if (fog) {
                context.fillStyle = LAYER_HEX.unseen;
                context.fillRect(0, 0, width, height);
            }

            const now = moving.current;
            if (now.pose === null) {
                drawnPose.current = null;
            } else if (!now.smoothPose || drawnPose.current === null) {
                drawnPose.current = {...now.pose};
            } else {
                const shown = drawnPose.current;
                shown.x += (now.pose.x - shown.x) * 0.22;
                shown.z += (now.pose.z - shown.z) * 0.22;
                shown.heading = shown.heading === null || now.pose.heading === null
                    ? now.pose.heading
                    : shown.heading + angleDelta(shown.heading, now.pose.heading) * 0.22;
            }
            const shownPose = drawnPose.current;
            let targetScale = now.zoom ?? fitScale(cells, width, height);
            let wanted: {x: number; z: number};
            if (fog) {
                const x = shownPose?.x ?? surveyBounds?.minX ?? 0;
                const z = shownPose?.z ?? surveyBounds?.minZ ?? 0;
                const minX = Math.min(surveyBounds?.minX ?? x, x);
                const minZ = Math.min(surveyBounds?.minZ ?? z, z);
                const maxX = Math.max(surveyBounds?.maxX ?? x, x);
                const maxZ = Math.max(surveyBounds?.maxZ ?? z, z);
                const surveyCentre = {x: (minX + maxX) / 2, z: (minZ + maxZ) / 2};
                targetScale = now.zoom ?? Math.min(
                    width / (maxX - minX + 2),
                    height / (maxZ - minZ + 2),
                    140,
                ) * 0.94;
                wanted = holdFogFrame(
                    shownPose, width, height, drawnScale.current ?? targetScale,
                    camera.current, surveyCentre,
                );
            } else {
                wanted = holdFrame(
                    cells, shownPose, width, height,
                    drawnScale.current ?? targetScale, camera.current,
                );
            }
            drawnScale.current = drawnScale.current === null
                ? targetScale
                : drawnScale.current + (targetScale - drawnScale.current) * EASE;
            const scale = drawnScale.current;
            if (camera.current === null) {
                camera.current = {...wanted};
            } else {
                camera.current.x += (wanted.x - camera.current.x) * EASE;
                camera.current.z += (wanted.z - camera.current.z) * EASE;
            }
            const cx = camera.current.x;
            const cz = camera.current.z;
            view.current = {cx, cz, scale};
            const toScreenX = (x: number): number => width / 2 + (x - cx) * scale;
            const toScreenY = (z: number): number => height / 2 + (z - cz) * scale;

            const left = toScreenX(cells.minX);
            const top = toScreenY(cells.minZ);
            const drawnWidth = cells.gw * cells.voxel * scale;
            const drawnHeight = cells.gh * cells.voxel * scale;
            context.imageSmoothingEnabled = false;
            context.drawImage(built.base.canvas, left, top, drawnWidth, drawnHeight);
            context.drawImage(built.semantic.canvas, left, top, drawnWidth, drawnHeight);
            if (frontierLayer !== null) {
                context.drawImage(frontierLayer, left, top, drawnWidth, drawnHeight);
            }


            context.drawImage(built.fog.canvas, left, top, drawnWidth, drawnHeight);
            drawTrail(context, now.trail, now.trailSubtask, toScreenX, toScreenY);
            for (const stop of now.stops) drawStop(context, stop, toScreenX, toScreenY);
            drawRoute(context, now.route, cells, surveyedCells, toScreenX, toScreenY);
            if (now.mark !== null) drawMark(context, now.mark, toScreenX, toScreenY);
            const cameraPose = now.conePose === undefined ? shownPose : now.conePose;
            if (shownPose !== null || cameraPose !== null) {
                // Clipped to the grid: a cone reaching past the house's own bounds claims
                // visibility over ground the map has nothing to say about.
                context.save();
                context.beginPath();
                context.rect(left, top, drawnWidth, drawnHeight);
                context.clip();
                if (cameraPose !== null) {
                    const angle = now.coneDeg === undefined
                        ? VIEW_ANGLE : (now.coneDeg * Math.PI) / 180;
                    drawCone(context, cameraPose, angle, toScreenX, toScreenY, scale);
                }
                if (shownPose !== null) {
                    drawPlayer(context, shownPose, toScreenX, toScreenY, scale);
                }
                context.restore();
            }
        }
        frame.current = requestAnimationFrame(draw);
        return () => {
            running = false;
            cancelAnimationFrame(frame.current);
        };
    }, [cells, map, palette, built, fog, surveyBounds, surveyedCells, frontierLayer]);

    return (
        <canvas
            ref={canvasRef}
            className={className ?? 'h-full w-full border border-rule bg-ground'}
            onWheel={(event) => {
                if (onZoom === undefined) return;
                event.preventDefault();
                // From what is on screen, so the first wheel step off the fitted view carries on
                // from the fitted scale rather than jumping to a default.
                const from = view.current?.scale ?? zoom ?? 26;
                onZoom(Math.max(6, Math.min(140, from * (event.deltaY < 0 ? 1.12 : 1 / 1.12))));
            }}
            onClick={(event) => {
                const seen = view.current;
                if (onPick === undefined || seen === null) return;
                const box = event.currentTarget.getBoundingClientRect();
                const x = seen.cx + (event.clientX - box.left - box.width / 2) / seen.scale;
                const z = seen.cz + (event.clientY - box.top - box.height / 2) / seen.scale;
                // The canvas is wider than the house, and a click on the surround names no
                // cell and sends the walker nowhere.
                const spans =
                    x >= cells.minX &&
                    z >= cells.minZ &&
                    x < cells.minX + cells.gw * cells.voxel &&
                    z < cells.minZ + cells.gh * cells.voxel;
                if (spans) onPick({x, z});
            }}
        />
    );
}

/** Shortest signed turn from one heading to another. */
function angleDelta(from: number, to: number): number {
    return ((to - from + Math.PI * 3) % (Math.PI * 2)) - Math.PI;
}


/** Keep a fogged map fixed until the player reaches the camera's dead zone. */
function holdFogFrame(
    pose: Pose | null,
    width: number,
    height: number,
    scale: number,
    held: {x: number; z: number} | null,
    initial: {x: number; z: number},
): {x: number; z: number} {
    if (held === null) return initial;
    if (pose === null) return {...held};
    return {
        x: pushed(held.x, pose.x, (width / scale / 2) * DEAD_ZONE),
        z: pushed(held.z, pose.z, (height / scale / 2) * DEAD_ZONE),
    };
}


/**
 * Where the camera sits: where it already was, unless that hides the player or the floor's edge.
 *
 * Two rules, in order. The player is kept inside a `DEAD_ZONE` box about the middle of the
 * viewport, so walking moves the dot and leaves the map alone until the dot reaches that box's
 * edge, from where it pushes the camera along. Then the camera is clamped to the floor's own
 * bounds, and centred outright on the axis where the floor is smaller than the viewport -- a
 * floor that fits on screen is drawn in one place for the whole walk.
 */
function holdFrame(
    cells: Cells,
    pose: Pose | null,
    width: number,
    height: number,
    scale: number,
    held: {x: number; z: number} | null,
): {x: number; z: number} {
    const centre = centreOf(cells);
    if (pose === null) return centre;
    const across = cells.gw * cells.voxel;
    const down = cells.gh * cells.voxel;
    const viewAcross = width / scale;
    const viewDown = height / scale;
    let x = held?.x ?? centre.x;
    let z = held?.z ?? centre.z;
    x = pushed(x, pose.x, (viewAcross / 2) * DEAD_ZONE);
    z = pushed(z, pose.z, (viewDown / 2) * DEAD_ZONE);
    x = bounded(x, centre.x, cells.minX, across, viewAcross);
    z = bounded(z, centre.z, cells.minZ, down, viewDown);
    return {x, z};
}

/** `at`, moved the least that puts `player` within `reach` of it. */
function pushed(at: number, player: number, reach: number): number {
    return Math.min(Math.max(at, player - reach), player + reach);
}

/** `at` kept inside a span of `extent` from `low`, or `centre` where the viewport is wider. */
function bounded(at: number, centre: number, low: number, extent: number, viewport: number): number {
    if (extent <= viewport) return centre;
    return Math.min(Math.max(at, low + viewport / 2), low + extent - viewport / 2);
}

/** The grid's own centre in world metres. */
function centreOf(cells: Cells): {x: number; z: number} {
    return {
        x: cells.minX + (cells.gw * cells.voxel) / 2,
        z: cells.minZ + (cells.gh * cells.voxel) / 2,
    };
}

/** Pixels per metre that fits the whole floor in the canvas, with a margin. */
function fitScale(cells: Cells, width: number, height: number): number {
    const across = cells.gw * cells.voxel;
    const down = cells.gh * cells.voxel;
    return Math.min(width / across, height / down) * 0.94;
}

type Project = (value: number) => number;



/** The walked path; a chained episode's in the walker's red, each subtask fainter the further
    back it is, each leg by the pose it reaches. */
function drawTrail(
    context: CanvasRenderingContext2D,
    trail: number[][],
    trailSubtask: readonly number[] | undefined,
    toScreenX: Project,
    toScreenY: Project,
): void {
    if (trail.length < 2) return;
    context.lineWidth = 2;
    const first = trailSubtask?.[0] ?? 0;
    const last = trailSubtask?.[trail.length - 1] ?? first;
    let colour = '';
    trail.forEach((pose, index) => {
        const x = toScreenX(pose[0]);
        const y = toScreenY(pose[2]);
        if (index === 0) return;
        const next = trailSubtask?.[index] === undefined
            ? MARKS.trail : subtaskColour(trailSubtask[index], first, last);
        if (next !== colour) {
            if (colour) context.stroke();
            colour = next;
            context.strokeStyle = colour;
            context.beginPath();
            context.moveTo(toScreenX(trail[index - 1][0]), toScreenY(trail[index - 1][2]));
        }
        context.lineTo(x, y);
    });
    context.stroke();
}

/** One closed subtask's stop: a gold five-point star holding the subtask's number, filled
    where the stop solved the subtask and outlined where it did not. */
function drawStop(
    context: CanvasRenderingContext2D,
    stop: SubtaskStop,
    toScreenX: Project,
    toScreenY: Project,
): void {
    const x = toScreenX(stop.x);
    const y = toScreenY(stop.z);
    context.beginPath();
    for (let point = 0; point < 10; point += 1) {
        const radius = point % 2 === 0 ? 11 : 5.5;
        const angle = -Math.PI / 2 + (point * Math.PI) / 5;
        const px = x + radius * Math.cos(angle);
        const py = y + radius * Math.sin(angle);
        if (point === 0) context.moveTo(px, py);
        else context.lineTo(px, py);
    }
    context.closePath();
    if (stop.solved) {
        context.fillStyle = MARKS.stop;
        context.fill();
    } else {
        context.strokeStyle = MARKS.stop;
        context.lineWidth = 1.5;
        context.stroke();
    }
    context.fillStyle = stop.solved ? '#0a1c34' : MARKS.stop;
    context.font = 'bold 8px ui-monospace, monospace';
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.fillText(String(stop.number), x, y + 1);
    context.textAlign = 'start';
    context.textBaseline = 'alphabetic';
}

/** The route still to walk, clipped where a point lies outside the survey. */
function drawRoute(
    context: CanvasRenderingContext2D,
    route: {x: number; z: number}[],
    cells: Cells,
    surveyed: Set<number>,
    toScreenX: Project,
    toScreenY: Project,
): void {
    const known = route.findIndex((point) => !surveyed.has(cells.cellAt(point.x, point.z)));
    const shown = known === -1 ? route : route.slice(0, known);
    if (shown.length === 0) return;
    context.strokeStyle = MARKS.markRing;
    context.setLineDash([4, 3]);
    context.lineWidth = 1.5;
    context.beginPath();
    shown.forEach((point, index) => {
        const x = toScreenX(point.x);
        const y = toScreenY(point.z);
        if (index === 0) context.moveTo(x, y);
        else context.lineTo(x, y);
    });
    context.stroke();
    context.setLineDash([]);
    const end = shown[shown.length - 1];
    context.beginPath();
    context.arc(toScreenX(end.x), toScreenY(end.z), 5, 0, Math.PI * 2);
    context.stroke();
}

/** One chosen point: a ring, a cross through it, and its label beside it. */
function drawMark(
    context: CanvasRenderingContext2D,
    mark: {x: number; z: number; label?: string},
    toScreenX: Project,
    toScreenY: Project,
): void {
    const x = toScreenX(mark.x);
    const y = toScreenY(mark.z);
    context.strokeStyle = MARKS.markInner;
    context.lineWidth = 1.5;
    context.beginPath();
    context.arc(x, y, 7, 0, Math.PI * 2);
    context.moveTo(x - 11, y);
    context.lineTo(x - 3, y);
    context.moveTo(x + 3, y);
    context.lineTo(x + 11, y);
    context.moveTo(x, y - 11);
    context.lineTo(x, y - 3);
    context.moveTo(x, y + 3);
    context.lineTo(x, y + 11);
    context.stroke();
    if (mark.label === undefined || mark.label === '') return;
    context.fillStyle = MARKS.markInner;
    context.font = '10px ui-monospace, monospace';
    context.fillText(mark.label, x + 13, y - 6);
}

/** The camera frustum projected onto the floor, ``angle`` radians wide. */
function drawCone(
    context: CanvasRenderingContext2D,
    pose: Pose,
    angle: number,
    toScreenX: Project,
    toScreenY: Project,
    scale: number,
): void {
    if (pose.heading === null) return;
    const x = toScreenX(pose.x);
    const y = toScreenY(pose.z);
    // Screen y runs the same way world z does, so a world direction (dx, dz) draws at
    // atan2(dz, dx). `forwardOf` gives (sin h, cos h), which reduces to this.
    const screenAngle = Math.PI / 2 - pose.heading;
    const half = angle / 2;
    const reach = VIEW_RADIUS_M * scale;
    // The cone the fog is swept by, drawn as its two edges rather than a filled wedge, so the
    // semantic cells inside it stay their own colour.
    context.save();
    context.strokeStyle = MARKS.cone;
    context.lineWidth = 1.4;
    context.setLineDash([4, 4]);
    context.beginPath();
    context.moveTo(x, y);
    context.lineTo(x + Math.cos(screenAngle - half) * reach, y + Math.sin(screenAngle - half) * reach);
    context.moveTo(x, y);
    context.lineTo(x + Math.cos(screenAngle + half) * reach, y + Math.sin(screenAngle + half) * reach);
    context.stroke();
    context.restore();
}

/** The body position, with an arrow where its heading is recorded. */
function drawPlayer(
    context: CanvasRenderingContext2D,
    pose: Pose,
    toScreenX: Project,
    toScreenY: Project,
    scale: number,
): void {
    context.save();
    context.translate(toScreenX(pose.x), toScreenY(pose.z));
    context.rotate(pose.heading === null ? 0 : Math.PI / 2 - pose.heading);
    const radius = Math.max(10, scale * 0.4);
    context.beginPath();
    if (pose.heading === null) {
        context.arc(0, 0, radius * 0.65, 0, Math.PI * 2);
    } else {
        context.moveTo(radius, 0);
        context.lineTo(-radius * 0.7, radius * 0.75);
        context.lineTo(-radius * 0.3, 0);
        context.lineTo(-radius * 0.7, -radius * 0.75);
    }
    context.closePath();
    context.fillStyle = MARKS.playerFill;
    context.fill();
    context.restore();
}

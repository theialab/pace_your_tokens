'use client';

/**
 * The episode page's live-house panel: the floor the episode is standing on, as of the
 * scrubbed step.
 *
 * No control names the floor. A live episode's seed picks the floor its body is placed on,
 * through `agent.sim.sim.Scene.place_start`, and the panel reads the floor off the
 * scrubbed pose.
 *
 * The replay carries the body's pose; archived captures carry the camera pose and
 * surveyed cells. The cone stays at the capture pose when a step then walks.
 *
 * A step-0 frame holds the spawn pose alone, which is the trail every live episode starts with.
 *
 * The frontiers the record holds are its final ones, edged in the model map's frontier colour on
 * the replay's last step alone.
 *
 * A chained episode's trail fades subtask by subtask, and each subtask closed by the scrubbed
 * step is pinned where its trail ends, a filled star where it was solved and an outlined one
 * otherwise. The last subtask closes on the replay's last step.
 *
 * A floor with no surveyed cell by the scrubbed step reads as a line of text, not a blank map.
 */

import {useCallback, useEffect, useMemo, useRef, useState} from 'react';

import {LiveMapCanvas} from '@/components/LiveMapCanvas';
import {useClient} from '@/lib/a11/provider';
import {Cells, floorFor, sweptCells, surveyedThrough} from '@/lib/live/grid';
import {loadLiveMap, readCaptures, type CaptureDelta} from '@/lib/live/client';
import type {LiveMap as LiveMapData, Frontier, Subtask} from '@/lib/a11/types';
import type {SubtaskStop} from '@/lib/live/render';
import type {ReplayFrame} from '@/lib/replay';
import {unplayed} from '@/lib/batch-summary';

export function LiveMap({
    episodeId,
    frame,
    subtasks = [],
    lastStep = false,
    frontiers,
    frontierColour,
}: {
    episodeId: string;
    frame: ReplayFrame;
    subtasks?: readonly Subtask[];
    lastStep?: boolean;
    /** The record's final frontiers, drawn on the last step. */
    frontiers?: readonly Frontier[];
    frontierColour?: string;
}) {
    const {client} = useClient();
    const [map, setMap] = useState<LiveMapData | null>(null);
    const [failure, setFailure] = useState<string | null>(null);
    // Null fits the revealed floor to the panel; a wheel turn fixes a scale from there.
    const [zoom, setZoom] = useState<number | null>(null);

    useEffect(() => {
        if (client === null) return;
        let live = true;
        loadLiveMap(client, {episodeId})
            .then((loaded) => {
                if (live) setMap(loaded);
            })
            .catch((thrown: unknown) => {
                if (live) setFailure(thrown instanceof Error ? thrown.message : String(thrown));
            });
        return () => {
            live = false;
        };
    }, [client, episodeId]);

    // Captures are requested once the floorplan is in: they share its socket and are often ten
    // times its size, so the map draws first and the scrubber's per-step survey follows.
    // `null` until they arrive, and the map stays under fog until then.
    const mapReady = map !== null;
    const [captures, setCaptures] = useState<CaptureDelta[] | null>(null);
    const [captureFailure, setCaptureFailure] = useState<string | null>(null);
    useEffect(() => {
        if (client === null || !mapReady) return;
        let live = true;
        setCaptures(null);
        setCaptureFailure(null);
        readCaptures(client, episodeId)
            .then((held) => {
                if (live) setCaptures(held);
            })
            .catch((thrown: unknown) => {
                if (live) {
                    setCaptureFailure(thrown instanceof Error ? thrown.message : String(thrown));
                }
            });
        return () => {
            live = false;
        };
    }, [client, episodeId, mapReady]);

    const pose = frame.pose;
    const grids = map?.grids ?? [];
    const floorIndex = pose === null ? 0 : floorFor(grids, pose[1]);
    const [floorTrail, floorSubtask] = useMemo(() => {
        const kept = frame.trail.flatMap((step, index) =>
            floorFor(grids, step[1]) === floorIndex ? [index] : []);
        return [
            kept.map((index) => frame.trail[index]),
            frame.trailSubtask.length ? kept.map((index) => frame.trailSubtask[index]) : undefined,
        ];
    }, [frame.trail, frame.trailSubtask, grids, floorIndex]);
    const stops = useMemo(
        () => subtaskStops(frame, subtasks, lastStep, floorTrail, floorSubtask),
        [frame, subtasks, lastStep, floorTrail, floorSubtask],
    );
    const cells = useMemo(
        () => (grids[floorIndex] === undefined ? null : new Cells(grids[floorIndex])),
        [grids, floorIndex],
    );

    // The map as this step left it. Each capture stored the cells it set, so folding those up
    // to the step's own count draws what the walk had opened by then rather than the survey the
    // whole episode ended with. An episode that stored none falls back to its final layer.
    const atStep = useMemo(
        () =>
            captures !== null && captures.length === 0
                ? null
                : surveyedThrough(captures ?? [], floorIndex, frame.capture),
        [captures, floorIndex, frame.capture],
    );
    const drawn = useMemo(
        () =>
            map === null || atStep === null
                ? map
                : {...map, surveyed: [atStep, ...(map.surveyed ?? []).filter(
                      (one) => one.floor_index !== floorIndex,
                  )]},
        [map, atStep, floorIndex],
    );
    // A sweep ending on a heading it already captured takes no new capture there, so the view
    // is the capture at the latest one's position facing nearest the body, not the latest one.
    const captured = useMemo(() => {
        const latest = captures?.find((one) => one.sequence === frame.capture);
        if (captures === null || latest === undefined || frame.heading === null) return latest;
        const at = String(latest.position);
        let best = latest;
        let gap = Infinity;
        const earlier = captures.filter((one) => one.sequence <= frame.capture);
        for (const one of earlier.sort((a, b) => b.sequence - a.sequence)) {
            if (String(one.position) !== at) break;
            if (one.heading === undefined) continue;
            const turn = Math.abs(Math.atan2(
                Math.sin(one.heading - frame.heading), Math.cos(one.heading - frame.heading),
            ));
            if (turn < gap) [best, gap] = [one, turn];
        }
        return best;
    }, [captures, frame.capture, frame.heading]);
    const conePose = useMemo(() => {
        if (captured !== undefined) {
            if (captured.floor_index !== floorIndex || captured.position?.length !== 3
                || captured.heading === undefined) return null;
            return {x: captured.position[0], z: captured.position[2], heading: captured.heading};
        }
        if (captures?.length !== 0 || pose === null || frame.heading === null) return null;
        return {x: pose[0], z: pose[2], heading: frame.heading};
    }, [captured, floorIndex, captures, pose, frame.heading]);
    const {seen, visible} = useMemo(() => {
        if (cells === null) return {seen: new Set<number>(), visible: new Set<number>()};
        const layer = atStep ?? (map?.surveyed ?? []).find((one) => one.floor_index === floorIndex);
        const visible = captured?.floor_index === floorIndex
            ? sweptCells(captured)
            : new Set<number>();
        return {seen: sweptCells(layer), visible};
    }, [cells, floorIndex, map?.surveyed, atStep, captured]);

    const noSemantic = useCallback(() => undefined, []);

    if (failure !== null) {
        return <p className="card px-3 py-2 text-muted">{failure}</p>;
    }
    if (map === null || cells === null) {
        return <p className="text-muted">reading the floorplan...</p>;
    }
    if (seen.size === 0) {
        return (
            <p className="text-muted">
                {captures === null && captureFailure === null
                    ? 'reading captures...'
                    : `no map yet: nothing surveyed on this floor by step ${frame.step}.`}
            </p>
        );
    }
    return (
        <div className="flex min-h-0 flex-1 flex-col gap-1.5">
            <div className="flex flex-wrap items-center gap-3 text-micro text-muted">
                <span>
                    floor {floorIndex + 1}/{grids.length}, {cells.gw}x{cells.gh} at{' '}
                    {cells.voxel.toFixed(2)}m
                </span>
                {captureFailure !== null ? (
                    <span className="text-unk">captures unread — {captureFailure}</span>
                ) : captures === null ? (
                    <span>reading captures...</span>
                ) : null}
                <span>
                    {frame.trail.length} pose{frame.trail.length === 1 ? '' : 's'} to step{' '}
                    {frame.step}
                </span>
            </div>
            <div
                className="max-h-full min-h-0 w-full"
                style={{aspectRatio: `${cells.gw} / ${cells.gh}`}}
            >
                <LiveMapCanvas
                    map={drawn ?? map}
                    frontiers={lastStep ? frontiers : undefined}
                    frontierColour={frontierColour}
                    floorIndex={floorIndex}
                    cells={cells}
                    seen={seen}
                    visible={visible}
                    pose={
                        pose === null
                            ? null
                            : {x: pose[0], z: pose[2], heading: frame.heading}
                    }
                    conePose={conePose}
                    coneDeg={captured?.hfov_deg}
                    trail={floorTrail}
                    trailSubtask={floorSubtask}
                    stops={stops}
                    known={frame.known}
                    zoom={zoom}
                    onZoom={setZoom}
                    semanticRef={noSemantic}
                />
            </div>
        </div>
    );
}


/** Where each subtask closed by `frame` stopped: the last pose of its trail on this floor. */
function subtaskStops(
    frame: ReplayFrame,
    subtasks: readonly Subtask[],
    lastStep: boolean,
    trail: number[][],
    trailSubtask: number[] | undefined,
): SubtaskStop[] {
    if (trailSubtask === undefined || frame.subtask === null) return [];
    const played = subtasks.flatMap((subtask, index) =>
        unplayed(subtask) ? [] : [index]);
    return played.flatMap((index) => {
        const closed = index < (frame.subtask ?? 0) || (lastStep && index === frame.subtask);
        // A subtask that moved nothing stopped where the one before it left the body.
        let end = trailSubtask.length - 1;
        while (end >= 0 && trailSubtask[end] > index) end -= 1;
        const score = subtasks[index].navigation_metrics;
        if (!closed || end < 0 || !score) return [];
        const pose = trail[end];
        return [{x: pose[0], z: pose[2], number: played.indexOf(index) + 1, solved: score.sr === 1}];
    });
}

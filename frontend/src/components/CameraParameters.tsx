'use client';

/**
 * Choose the camera a new HM3D-Live episode is played with.
 *
 * A panel behind a summary, styled as `@/components/LlmParameters`. The choice rides as
 * `NewEpisode.camera_rig` or `BatchSweep.camera_rig`; the episode records it, and every capture
 * render with it. `CAMERA_RIGS` mirrors `agent.sim.CAMERA_RIGS`.
 */

import type {CameraRigName} from '@/lib/a11/types';

export const CAMERA_RIGS: Record<CameraRigName, {label: string; note: string}> = {
    habitat: {
        label: 'Habitat camera',
        note: "habitat-lab's challenge camera: 0.88 m up, 79° wide, 640×480, level",
    },
    wide: {
        label: 'Wide camera',
        note: "Wide camera: 1.5 m up, 120° wide, 1280×1280, tilted 30° down",
    },
    stretch: {
        label: 'Stretch camera',
        note: "The Stretch camera of HM3D and GOAT-Bench: 1.31 m up, 42° wide, 360×640, level",
    },
};

/** The rig a new episode is played with. */
export type CameraChoice = CameraRigName;

function described(choice: CameraChoice): {label: string; note: string} {
    return CAMERA_RIGS[choice];
}

export function CameraParameters({
    value,
    onChange,
}: {
    value: CameraChoice;
    onChange: (next: CameraChoice) => void;
}) {
    return (
        <details className="relative">
            <summary className="tb-btn cursor-pointer list-none">
                camera parameters
                <span className="text-muted">, {described(value).label}</span>
            </summary>
            <div className="absolute left-0 top-full z-20 mt-1 w-80 space-y-2 border border-border bg-panel p-2.5">
                <p className="ct text-muted">
                    The camera new HM3D-Live episodes record and capture with. Models receive
                    frames at most 512 px on their longer side.
                </p>
                {(Object.keys(CAMERA_RIGS) as CameraChoice[]).map((rig) => (
                    <label key={rig} className="flex items-start gap-1.5">
                        <input
                            type="radio"
                            name="camera-rig"
                            className="mt-0.5"
                            checked={value === rig}
                            onChange={() => onChange(rig)}
                        />
                        <span className="space-y-0.5">
                            <span className="ct block text-ink">{described(rig).label}</span>
                            <span className="ct block text-muted">{described(rig).note}</span>
                        </span>
                    </label>
                ))}
            </div>
        </details>
    );
}

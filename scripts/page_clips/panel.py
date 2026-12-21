"""A recorded run's timeline and its map panel, as the Compare clips draw them.

`Timeline` replays one run in real seconds from its records: it walks at the paper's robot speed
(`STEP_M` in `STEP_S`), turns in place for `TURN_VIDEO_S` of video per 30 degrees, taken from the
wait before it, and stands still for the recorded wall-clock time between one call and the next.
Waits, walks and the robot's own turning add up to the recorded run, which `Timeline` asserts.
`Panel` draws one run's map at a given real second: the faint floor plan with the surveyed map
filling in from captures, the trail fading in by metres walked, the body arrow with its view cone,
and the task stars, which appear as their task starts. `build_shared` holds what every panel of
one house shares: one crop, one floor plan and one scale of metres.
"""

from __future__ import annotations

import asyncio
import bisect
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import LineCollection
from matplotlib.figure import Figure
from matplotlib.patches import Polygon, Rectangle
from PIL import Image

import layers as tm
import records
from agent import sim
from agent.mapping import replay_video, visual_memory
from agent.records.store import EpisodeStore
from agent.benchmarks import goat, hm3d
from agent.sim import world

#: The metres a camera's view cone reaches.
VIEW_RADIUS_M = 5.0

# The current task's star against the others'.
CURRENT_SCALE = 1.6

UPSAMPLE = tm.UPSAMPLE
# The paper's robot walking speed: a 0.25 m step in 0.83 s.
STEP_M, STEP_S = .25, .83
WALK_M_S = STEP_M / STEP_S
# A turn in place shows for this many seconds of video per 30 degrees, up to the cap, and
# runs at the paper's robot speed, 30 degrees in 0.28 s, where no wait lends it time.
TURN_VIDEO_S, TURN_CAP_S = .3, 1.5
TURN_RAD_S = math.radians(30) / .28
# Encoder flags that tag the video's colours, so a browser shows white as white.
COLOUR_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
               "-color_range", "tv"]



def votes_through(where: Path, floor: int, gw: int, gh: int):
    """Yield each capture's sequence with the votes of every capture up to it."""
    votes = np.zeros((gh, gw, 3), np.int32)
    captures = where / "dashboard" / "captures"
    for sequence in sorted(int(p.stem) for p in captures.glob("*.json") if p.stem.isdigit()):
        capture = json.loads((captures / f"{sequence}.json").read_text())
        if capture.get("floor_index") in (None, floor) and "cells" in capture:
            cells = np.asarray(capture["cells"])
            np.add.at(votes, (cells // gw, cells % gw, np.minimum(capture["classes"], 2)), 1)
        yield sequence, votes.copy()



class Timeline:
    """One run's body in real seconds: keyframes of pose, heading, metres and capture, the
    interval before each flagged as a wait, and each task's start and end."""

    def __init__(self, episode_id: str, played, start_at: float,
                 speed: float, pooled: bool = False) -> None:
        log, history = list(played.graph.log), played.live_pose_history
        captures = {one["sequence"]: one for one in visual_memory.deltas(records.episode_dir(episode_id))}
        first = history[0]
        ref = played.ovon
        raw = (goat.episode(ref.split, played.house, ref.index) if ref.benchmark == "goat_bench"
               else hm3d.episode(ref.split, played.house, ref.index))
        spawn = sim.heading_of(raw["start_rotation"])
        self.speed, self.pooled = speed, pooled
        self.t, self.x, self.z, self.h, self.arc, self.seq = [0.0], [first[0]], [first[2]], [spawn], [0.0], [0]
        self.wait: list[bool] = []
        self.stats: list[dict] = []
        self.waited = self.moved = self.turned = self.recorded_s = 0.0
        self.starts: list[float] = []
        self.ends: list[float] = []
        pose, walked, heading, before, previous = list(first), 1, spawn, 0, start_at
        old = spawn
        entries = []
        for index, entry in enumerate(log):
            owner = max((k for k, one in enumerate(played.subtasks)
                         if one.start is not None and one.start.log <= index), default=0)
            gap = max(entry.at - previous, 0.0)
            previous = max(previous, entry.at)
            reached = max(walked, min(entry.trail, len(history)))
            route = [pose] + [list(one) for one in history[walked:reached]]
            walked = reached
            length = sum(math.dist(a, b) for a, b in zip(route, route[1:]))
            # Captures at either end of the route are views taken turning in place there.
            pre, post, mid = [], [], []
            for seq in range(before + 1, entry.capture + 1):
                one = captures.get(seq) or {}
                if len(one.get("position") or []) < 3:
                    continue
                arc = replay_video.arc_of(route, one["position"]) if len(route) > 1 else 0.0
                (pre if arc < .05 else post if arc > length - .05 else mid).append(
                    (arc, seq, one.get("heading")))
            plan: list[tuple] = []
            # The robot's own turning is what the recorded run implies without the views:
            # the headings of its walks, then the call's final heading.
            robot_rad, plain = 0.0, old
            seen = before
            if pre:
                heading = self.plan_turn(plan, heading, [h for _, _, h in pre if h is not None],
                                         max(seq for _, seq, _ in pre), True)
                seen = max(seen, pre[-1][1])
            if len(route) > 1:
                gone = 0.0
                for point, travel, arc in replay_video.along(route, STEP_M):
                    seen = max([seen, *(seq for at, seq, _ in mid if at <= arc)])
                    heading = self.plan_turn(plan, heading, [travel], None)
                    robot_rad += abs((travel - plain + math.pi) % (2 * math.pi) - math.pi)
                    plain = travel
                    metres = math.hypot(point[0] - pose[0], point[2] - pose[2])
                    # A step takes the chord's time; the metres walked follow the route's arc.
                    plan.append(("walk", metres / WALK_M_S, point, heading, arc - gone, seen))
                    gone, pose = arc, point
            if post:
                heading = self.plan_turn(plan, heading, [h for _, _, h in post if h is not None],
                                         max(seq for _, seq, _ in post), True)
            if entry.heading is not None:
                heading = self.plan_turn(plan, heading, [entry.heading], None)
                robot_rad += abs((entry.heading - plain + math.pi) % (2 * math.pi) - math.pi)
                plain = entry.heading
            old = plain
            before = max(before, entry.capture)
            entries.append(dict(owner=owner, gap=gap, robot=robot_rad / TURN_RAD_S, plan=plan,
                                before=before))
        pooled_rate = self.pool(entries) if pooled else None
        subtask, borrow = -1, 0.0
        for number, one in enumerate(entries):
            while subtask < one["owner"]:
                subtask += 1
                self.starts.append(self.t[-1])
                self.ends.append(0.0)
            gap, robot, plan = one["gap"], one["robot"], one["plan"]
            wanted = sum(item[1] for item in plan if item[0] == "turn")
            views = [item for item in plan if item[0] == "turn" and item[4]]
            angle = sum(a for item in views for _, a in item[2])
            if pooled_rate is None:
                # A turn borrows video time from the wait before it, up to what it wants; with
                # no wait it plays at the robot's own turn speed. The entry's length is kept.
                shown = min(wanted, gap + robot)
                wait = gap + robot - shown
                scale = {id(item): shown / wanted for item in plan if item[0] == "turn"}
            else:
                # The views turn at one steady rate; a turn longer than its wait runs on into
                # the next call's wait, which comes up short by what it borrowed.
                spin = angle / pooled_rate
                free = gap - borrow
                wait = max(free - spin, 0.0)
                nonviews = wanted - sum(item[1] for item in views)
                scale = {id(item): (item[1] and robot / nonviews) if not item[4] else
                         spin * sum(a for _, a in item[2]) / angle / item[1]
                         for item in plan if item[0] == "turn"}
                shown = spin + robot
                borrow = max(spin - free, 0.0)
            self.stats.append(dict(gap=gap, robot=robot, spin_deg=math.degrees(angle),
                                   spin_s=(spin if pooled_rate is not None else
                                           sum(i[1] * scale[id(i)] for i in views))))
            self.step(wait, None, None, None, None, None, True)
            for item in plan:
                if item[0] == "walk":
                    _, seconds, point, face, metres, seen_now = item
                    self.step(seconds, point[0], point[2], face, metres, seen_now, False)
                else:
                    _, seconds, ways, seen_now, _ = item
                    total = sum(a for _, a in ways)
                    for face, a in ways:
                        self.step(seconds * scale[id(item)] * a / total, None, None, face,
                                  0.0, None, False)
                    self.turned += seconds * scale[id(item)]
                    self.seq[-1] = seen_now if seen_now is not None else self.seq[-1]
            self.recorded_s += gap + robot + sum(i[1] for i in plan if i[0] == "walk")
            self.step(0.0, None, None, None, 0.0, one["before"], False)
            self.ends[subtask] = self.t[-1]
        self.end = self.t[-1]
        # Waits, walks and turns at robot speed add up to the recorded run, whatever the turns
        # borrow.
        assert abs(self.end - self.recorded_s) < 1e-3, (self.end, self.recorded_s)
        self.times = np.array(self.t)
        self.table = np.array([self.x, self.z, self.h,
                               np.cumsum(self.arc)])
        self.captured = self.seq

    @staticmethod
    def pool(entries: list[dict]) -> float:
        """The slowest steady rate, in radians per second, at which every call's views turn
        within the waits up to it, a turn running on into the next call's wait when it must."""
        spins = [sum(a for item in one["plan"] if item[0] == "turn" and item[4]
                     for _, a in item[2]) for one in entries]

        def fits(rate: float) -> bool:
            borrow = 0.0
            for one, angle in zip(entries, spins):
                borrow = max(borrow + angle / rate - one["gap"], 0.0)
            return borrow < 1e-9

        low, high = 1e-3, 1e4
        for _ in range(80):
            middle = math.sqrt(low * high)
            low, high = (low, middle) if fits(middle) else (middle, high)
        return high

    def plan_turn(self, plan: list, heading: float, targets: list[float],
                  seen: int | None, views: bool = False) -> float:
        if views and self.pooled and targets:
            targets = self.sweep(heading, targets)
        return self.plan_ways(plan, heading, targets, seen, views)

    @staticmethod
    def sweep(heading: float, views: list[float]) -> list[float]:
        """Headings of one turn in a single direction that passes every view and ends on the
        last, whichever way is shorter, in place of the views in the order they were taken."""
        best = None
        for sign in (1, -1):
            offsets = [(sign * (view - heading)) % (2 * math.pi) for view in views]
            end = offsets[-1] if offsets[-1] >= max(offsets) else offsets[-1] + 2 * math.pi
            if best is None or end < best[0]:
                best = (end, sign, sorted(offsets))
        end, sign, offsets = best
        return [heading + sign * one for one in offsets if one < end] + [heading + sign * end]

    def plan_ways(self, plan: list, heading: float, targets: list[float],
                  seen: int | None, views: bool = False) -> float:
        """Add to ``plan`` one turn through ``targets``, each the short way, and return the
        heading it ends on. A turn lasts `TURN_VIDEO_S` of video per 30 degrees, at most
        `TURN_CAP_S`, so it reads on screen at the video's speed."""
        ways, total = [], 0.0
        for target in targets:
            move = target - heading
            if not (views and self.pooled):
                move = (move + math.pi) % (2 * math.pi) - math.pi
            if abs(move) > 1e-3:
                heading += move
                total += abs(move)
                ways.append((heading, abs(move)))
        if ways:
            seconds = min(TURN_VIDEO_S * total / math.radians(30), TURN_CAP_S) * self.speed
            plan.append(("turn", seconds, ways, seen, views))
        return heading

    def step(self, seconds: float, x, z, heading, metres, seen, waiting: bool) -> None:
        """Append one interval of ``seconds``: the body ends it at the given pose, on the
        previous one where None."""
        self.x.append(self.x[-1] if x is None else x)
        self.z.append(self.z[-1] if z is None else z)
        self.h.append(self.h[-1] if heading is None else heading)
        self.arc.append(metres or 0.0)
        self.seq.append(self.seq[-1] if seen is None else seen)
        self.t.append(self.t[-1] + seconds)
        self.wait.append(waiting)
        if waiting:
            self.waited += seconds
        else:
            self.moved += seconds

    def at(self, real: float) -> tuple[float, float, float, float, int, bool]:
        """The body at ``real`` seconds: x, z, heading, metres walked, capture, waiting."""
        real = min(real, self.end)
        index = min(max(bisect.bisect_right(self.t, real) - 1, 0), len(self.wait) - 1)
        share = 0.0
        if self.t[index + 1] > self.t[index]:
            share = (real - self.t[index]) / (self.t[index + 1] - self.t[index])
        h0, h1 = self.table[2][index], self.table[2][index + 1]
        walked = self.table[3][index] + (self.table[3][index + 1] - self.table[3][index]) * share
        return (self.table[0][index] + (self.table[0][index + 1] - self.table[0][index]) * share,
                self.table[1][index] + (self.table[1][index + 1] - self.table[1][index]) * share,
                h0 + (h1 - h0) * share, walked, self.seq[index], self.wait[index] and real < self.end)


class Panel:
    """One run's map, drawn on a figure of its own and cached until its state changes."""

    def __init__(self, title: str, episode_id: str, shared: dict, *, pooled: bool = False,
                 arrow_scale: float = 1.0, line_scale: float = 1.0, look_px: float | None = None) -> None:
        self.title, self.shared = title, shared
        self.px, self.tasks = shared["px"], shared["tasks"]
        # marks and lines scale with the panel's width, or with ``look_px`` when given, so panels
        # of different widths can share one scale
        self.look = 1.45 * (look_px or self.px) / 100 / 2.2
        self.played = records.load(episode_id)
        self.scored = shared["rows"][episode_id]["subtasks"][:self.tasks]
        self.found = [bool(one.get("sr")) for one in self.scored]
        grid, bounds = shared["grid"], shared["bounds"]
        self.grid = grid
        where = records.episode_dir(episode_id)
        conversation = asyncio.run(EpisodeStore().conversation(episode_id))
        stamps = [one.created_at_millis / 1000 for one in conversation if one.created_at_millis]
        log = self.played.graph.log
        origin = min([log[0].at, *stamps[:1]])
        self.timeline = Timeline(episode_id, self.played, origin, shared["speed"], pooled)
        self.where, self.key, self.pixels = where, None, None
        self.votes = votes_through(where, shared["floor"], grid["gw"], grid["gh"])
        self.pending, self.counts, self.folded = next(self.votes, None), None, -1
        self.image = None
        self.waiting = self.done = False
        fig = Figure(figsize=(self.px / 100, shared["map_px"] / 100), dpi=100,
                     facecolor="white")
        self.canvas = FigureCanvasAgg(fig)
        self.fig = fig
        ax = fig.add_axes((0, 0, 1, shared["map_px"] / fig.bbox.height))
        self.ax = ax
        x0, x1, y0, y1 = bounds
        self.map = ax.imshow(np.ones((2, 2, 3)), extent=(x0, x1, y1, y0),
                             interpolation="nearest", zorder=0)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_aspect("equal")
        ax.axis("off")
        self.trail_lc = LineCollection([], lw=tm.TEASER_LINE_PT * self.look * line_scale, capstyle="round",
                                       joinstyle="round", zorder=3)
        ax.add_collection(self.trail_lc)
        self.path_points, self.path_arc, self.path_colours = self.trail(episode_id)
        start = self.cell(self.played.live_pose_history[0])
        ring = tm.MARKER_PT[1] * tm.TEASER_START_SCALE * self.look
        ax.plot(*start, marker="o", ms=ring, mfc="none", mec=tm.INK, mew=ring * tm.RING_WIDTH,
                zorder=100)
        self.notch = np.array([(1, 0), (-.7, .75), (-.3, 0), (-.7, -.75)]) * self.cells(17 * arrow_scale)
        self.body = Polygon(self.notch, closed=True, fc="black", ec="white", lw=1.2, zorder=302)
        ax.add_patch(self.body)
        self.cone = Polygon(np.zeros((50, 2)), closed=True, fc=tm.TRAIL, ec="none", alpha=.18,
                            zorder=110)
        ax.add_patch(self.cone)

        rig = sim.CAMERA_RIGS[self.played.live_camera_rig]
        self.sweep = np.linspace(-1, 1, 48) * math.radians(rig.hfov_deg) / 2
        reach = VIEW_RADIUS_M / grid["voxel_m"]
        self.marks = np.linspace(0, reach, int(reach * tm.UPSAMPLE))
        self.stars = self.place_stars()
        self.done = False

    def cells(self, points: float) -> float:
        """The map cells ``points`` span on this panel."""
        x0, x1, _, _ = self.shared["bounds"]
        return points / 72 * 100 * (x1 - x0) / self.px

    def cell(self, pose) -> tuple[float, float]:
        grid = self.grid
        return (pose[0] - grid["min_x"]) / grid["voxel_m"], (pose[2] - grid["min_z"]) / grid["voxel_m"]

    def trail(self, episode_id: str):
        """The whole walk smoothed, its cumulative metres and each segment's colour."""
        points = tm.smooth(np.array([self.cell(p) for p in self.played.live_pose_history]))
        along = np.r_[0, np.cumsum(np.hypot(*np.diff(points, axis=0).T))] * self.grid["voxel_m"]
        share = np.minimum(along[1:] / self.shared["longest"], 1)
        low, high = tm.TEASER_OPACITY
        return points, along, tm.faded(tm.TRAIL, (low + (high - low) * share)[:, None])

    def place_stars(self) -> dict[int, tuple]:
        """Each task's star as the teaser clusters them: by task, its marker and centre."""
        shared, grid = self.shared, self.grid
        masks, accepted = shared["masks"], shared["accepted"]
        rows_at: dict[int, list[tuple[int, bool]]] = {}
        for index, (subtask, one, ids) in enumerate(zip(self.played.subtasks, self.scored,
                                                         accepted)):
            ids = [one_id for one_id in ids if one_id in masks]
            if not ids:
                continue
            x, _, z = self.played.live_pose_history[subtask.end.trail - 1 if one.get("sr") else 0][:3]
            at = np.array([z - grid["min_z"], x - grid["min_x"]]) / grid["voxel_m"] * tm.UPSAMPLE
            near = min(ids, key=lambda key: np.min(np.hypot(*(np.argwhere(masks[key]) - at).T)))
            centre = np.argwhere(masks[near]).mean(0)
            near = next((key for key in rows_at if np.hypot(
                *(np.argwhere(masks[key]).mean(0) - centre)) < tm.UPSAMPLE), near)
            rows_at.setdefault(near, []).append((index, bool(one.get("sr"))))
        size = tm.MARKER_PT[1] * tm.STAR_SCALE * self.look
        x0, x1, y0, y1 = shared["bounds"]
        pt = self.px / (x1 - x0) * 72 / 100
        out = {}
        for semantic_id, row in rows_at.items():
            row = sorted(row, key=lambda pair: pair[1])
            rows_xy, cols_xy = np.nonzero(masks[semantic_id])
            at = (cols_xy.mean() / tm.UPSAMPLE, rows_xy.mean() / tm.UPSAMPLE)
            shake = np.random.default_rng(semantic_id)
            turn = shake.uniform(0, 2 * np.pi)
            reach = size * tm.STAR_STEP * (len(row) > 1) * shake.uniform(.8, 1.1, len(row))
            angle = (turn + 2 * np.pi * np.arange(len(row)) / len(row)
                     + shake.uniform(-.4, .4, len(row)))
            offset = np.c_[np.cos(angle), -np.sin(angle)] * reach[:, None] / pt
            half = size * .8 * CURRENT_SCALE / 2 / pt   # whole at its larger current size too, not clipped by the axes
            low, high = offset.min(0) - half, offset.max(0) + half
            centre = np.clip(at, [x0, y0] - low, [x1, y1] - high)
            for place, (index, _) in enumerate(row):
                star, = self.ax.plot(*(centre + offset[place]), marker=(5, 1, shake.uniform(-20, 20)),
                                     ms=size * .8, mfc="white",
                                     mec=tm.INK, mew=.3 * self.look, zorder=90, visible=False)
                out[index] = (star, size * .8)
        return out

    def votes_at(self, sequence: int) -> np.ndarray:
        """The votes of every capture up to ``sequence``, restarting if time moved back."""
        if sequence < self.folded:
            self.votes = votes_through(self.where, self.shared["floor"],
                                       self.grid["gw"], self.grid["gh"])
            self.pending, self.counts, self.folded = next(self.votes, None), None, -1
        while self.pending is not None and self.pending[0] <= sequence:
            self.counts = self.pending[1]
            self.pending = next(self.votes, None)
        self.folded = sequence
        if self.counts is None:
            return np.zeros((self.grid["gh"], self.grid["gw"], 3), np.int32)
        return self.counts

    def refresh_map(self, sequence: int) -> None:
        counts = self.votes_at(sequence)
        x0, x1, y0, y1 = self.shared["window"]
        image, space = tm.vote_image(counts[y0:y1, x0:x1])
        plan = self.shared["plan"]
        shown = tm.over_plan(image, space, (plan[0], plan[1]))
        pixels = Image.fromarray((shown * 255).astype(np.uint8)).resize(
            (self.px, self.shared["map_px"]), Image.BOX)
        self.map.set_data(np.asarray(pixels))

    def draw(self, real: float) -> np.ndarray:
        """The panel's pixels at ``real`` seconds."""
        line = self.timeline
        x, z, heading, walked, sequence, waiting = line.at(real)
        done = real >= line.end
        self.done = done
        ended = sum(real >= end for end in line.ends)
        began = sum(real >= start for start in line.starts)
        self.walked, self.waiting = walked, waiting
        key = (round(x, 3), round(z, 3), round(heading, 3), round(walked, 3), sequence, ended,
               began, waiting, done)
        if key == self.key:
            return self.pixels
        if self.key is None or sequence != self.key[4]:
            self.refresh_map(sequence)
        self.key = key
        cx, cz = (x - self.grid["min_x"]) / self.grid["voxel_m"], (z - self.grid["min_z"]) / self.grid["voxel_m"]
        points, along, colours = self.path_points, self.path_arc, self.path_colours
        # The raw walk's share maps onto the smoothed polyline's length.
        share = min(walked / max(line.table[3][-1], 1e-6), 1)
        reach = share * along[-1]
        n = max(int(np.searchsorted(along, reach, side="right")) - 1, 0)
        segments = np.stack([points[:-1], points[1:]], 1)[:n]
        if n < len(points) - 1:
            partial = (reach - along[n]) / max(along[n + 1] - along[n], 1e-9)
            tip = points[n] + (points[n + 1] - points[n]) * partial
            segments = np.concatenate([segments, [[points[n], tip]]])
        self.trail_lc.set_segments(segments)
        self.trail_lc.set_colors(colours[:len(segments)])
        along_h = np.array([math.sin(heading), math.cos(heading)])
        across = np.array([along_h[1], -along_h[0]])
        self.body.set_xy((cx, cz) + self.notch[:, :1] * along_h + self.notch[:, 1:] * across)
        arc = heading + self.sweep
        shared = self.shared
        rx = cx + self.marks[None] * np.sin(arc)[:, None]
        rz = cz + self.marks[None] * np.cos(arc)[:, None]
        blocked = shared["blocked"]
        px = np.clip((rx * tm.UPSAMPLE).astype(int), 0, blocked.shape[1] - 1)
        pz = np.clip((rz * tm.UPSAMPLE).astype(int), 0, blocked.shape[0] - 1)
        hit = blocked[pz, px]
        hit[:, :2 * tm.UPSAMPLE] = False
        ends = np.where(hit.any(1), hit.argmax(1), len(self.marks) - 1)
        rows = np.arange(len(arc))
        self.cone.set_xy(np.vstack([(cx, cz), np.c_[rx[rows, ends], rz[rows, ends]], (cx, cz)]))
        for index, (star, size) in self.stars.items():
            star.set_visible(index < began)
            solved = index < ended and self.found[index]
            current = index == began - 1 and index >= ended
            star.set_markerfacecolor(tm.FOUND_GOAL if solved else tm.INK)
            star.set_markersize(size * CURRENT_SCALE if current else size)
            star.set_zorder(95 if current else 90 + solved)
        self.cone.set_visible(not done)
        self.canvas.draw()
        self.pixels = np.array(self.canvas.buffer_rgba())[..., :3]
        return self.pixels


def build_shared(house: str, episode_ids: list[str], tasks: int, speed: float, px: int) -> dict:
    """What the panels of ``episode_ids`` in ``house`` share: one crop of the floor, one faint plan,
    the walls that stop a view cone and the longest walk, in metres, which every trail's fade
    runs to. Panels are ``px`` pixels wide."""
    rows = records.episode_rows()
    played = records.load(episode_ids[-1])
    floor = played.live.floor_index or 0
    grid = world.live_map_grids(tm.DATASET, house, "stretch")[floor]
    gw, gh = grid["gw"], grid["gh"]
    masks, accepted = tm.target_masks(house, played, tasks, grid)
    targets = np.zeros((gh * tm.UPSAMPLE, gw * tm.UPSAMPLE), bool)
    for mask in masks.values():
        targets |= mask
    plan_image, plan_space = tm.floor_plan(grid, episode_ids, floor, tasks)
    whole, every = tm.background(grid, episode_ids, floor, tasks)
    x0, x1, y0, y1 = tm.crop(every, targets)
    window = (max(math.floor(x0), 0), min(math.ceil(x1), gw), max(math.floor(y0), 0),
              min(math.ceil(y1), gh))
    plan = (plan_image[window[2] * tm.UPSAMPLE:window[3] * tm.UPSAMPLE,
                       window[0] * tm.UPSAMPLE:window[1] * tm.UPSAMPLE],
            plan_space[window[2]:window[3], window[0]:window[1]])
    longest = max(sum(np.hypot(*np.diff(np.array(
        [[(p[0] - grid["min_x"]), (p[2] - grid["min_z"])] for p in records.load(eid).live_pose_history]),
        axis=0).T)) for eid in episode_ids)
    return dict(speed=speed, rows=rows, grid=grid, floor=floor, masks=masks, accepted=accepted,
                bounds=window, window=window, plan=plan, tasks=tasks, px=px,
                map_px=round(px * (window[3] - window[2]) / (window[1] - window[0])),
                blocked=(whole.mean(-1) < .8) | (tm.soft(every) < .5), longest=longest)

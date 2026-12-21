"""Shape what a live house puts on an action port.

Several actions read and write these values, so they sit beside the projection they describe.
The other shared home, `agent.types`, is imported at module scope by
`agent.engine`, which loads no numpy, and these models read the survey on
`agent.state.EpisodeState`.

**Large values use msgpack.** `OccupancyGrid.blocked` bit-packs one boolean per cell.
`CaptureDelta` and `SurveyedCells` carry parallel typed arrays.
Their ports declare `"application/x-msgpack"`, and handlers finalize with that mimetype.
A11 registers its msgpack codec in the Python and browser registries, preserving byte fields.

Every other value here stays a pydantic model on a port named after the model.
"""

from __future__ import annotations

import time

from pydantic import BaseModel, Field

from agent.mapping import nav
from agent.sim import world
from agent import state as state_models
from agent.mapping import mapshot, object_groups, projection
from agent.sim import CAMERA_RIGS, heading_of, session, sim


def pack_bits(rows: list[list[bool]], width: int) -> bytes:
    """Row-major booleans as one bit per cell, LSB first inside each byte.

    ``frontend/src/lib/live/grid.ts::unpackBits`` is the reader.
    """
    total = len(rows) * width
    out = bytearray((total + 7) // 8)
    for row_index, row in enumerate(rows):
        base = row_index * width
        for column, value in enumerate(row):
            if value:
                cell = base + column
                out[cell >> 3] |= 1 << (cell & 7)
    return bytes(out)



class SceneNode(BaseModel):
    """One room, frontier, or placeable object in the dashboard graph."""

    id: str
    type: str = Field(
        description="One of room, stairs, outdoor, structure, or object."
    )
    label: str = Field(default="", exclude_if=lambda v: not v)
    room_id: str | None = Field(
        default=None,
        description="The room this node sits in. Absent on a room node, which is its own.",
        exclude_if=lambda v: v is None,
    )
    category: str | None = Field(default=None, exclude_if=lambda v: v is None)
    structure_kind: str | None = Field(
        default=None,
        description="wall, floor, ceiling, door or window, on a structure node.",
        exclude_if=lambda v: v is None,
    )


class SceneEdge(BaseModel):
    """One containment edge inside a room, or one doorway between rooms."""

    source: str
    target: str
    type: str = Field(
        description=(
            "``on``, ``in`` or ``hanging_on`` inside a room; ``connected`` between rooms."
        )
    )
    tree: bool = Field(
        default=False,
        description="Set on a containment edge, clear on a doorway.",
        exclude_if=lambda v: not v,
    )


class SceneGraph(BaseModel):
    """The rooms and objects a survey has seen, projected for the dashboard."""

    dataset: str
    house: str
    nodes: list[SceneNode] = Field(default_factory=list, exclude_if=lambda v: not v)
    edges: list[SceneEdge] = Field(default_factory=list, exclude_if=lambda v: not v)


class OccupancyGrid(BaseModel):
    """One floor's navmesh-derived walkability, at the resolution it was baked at.

    ``min_x``/``min_z`` are the real world position of cell (0, 0), so a world-metres pose, a
    view cone and this grid share one coordinate system with no fitting step.
    """

    floor_index: int = Field(description="Index into the house's floors, bottom first.")
    floor_y: float = Field(description="World height of this floor's walkable surface.")
    gw: int = Field(description="Cells across.")
    gh: int = Field(description="Cells down.")
    min_x: float = Field(description="World x of cell (0, 0)'s low corner, in metres.")
    min_z: float = Field(description="World z of cell (0, 0)'s low corner, in metres.")
    voxel_m: float = Field(description="Cell edge in metres.")
    blocked: bytes = Field(
        default=b"",
        description="One bit per cell, row-major, set where the navmesh is not walkable.",
        exclude_if=lambda v: not v,
    )


class SurveyedCells(BaseModel):
    """One floor's cells an episode's captures have evidence for, as parallel arrays.

    `CaptureDelta` carries the same shape for one capture. A reader draws fields in declaration
    order: classes first, then walls.
    """

    floor_index: int = Field(description="Which grid every index below is against.")
    cells: list[int] = Field(
        default_factory=list,
        description="Cell indices carrying a winning class.",
        exclude_if=lambda v: not v,
    )
    classes: list[int] = Field(
        default_factory=list,
        description="The winning class index for each entry of ``cells``.",
        exclude_if=lambda v: not v,
    )
    wall_cells: list[int] = Field(
        default_factory=list, description="Cells wall geometry landed in.", exclude_if=lambda v: not v
    )
    nav_wall_cells: list[int] = Field(
        default_factory=list,
        description="Cells carrying body-height obstacle geometry, which obstruct.",
        exclude_if=lambda v: not v,
    )
    floor_cells: list[int] = Field(
        default_factory=list, description="Cells walkable surface landed in.", exclude_if=lambda v: not v
    )
    free_cells: list[int] = Field(
        default_factory=list,
        description="Obstacle: cells along bearings where depth returned nothing.",
        exclude_if=lambda v: not v,
    )
    contact_cells: list[int] = Field(
        default_factory=list,
        description="Cells a collision kept the body's centre out of.",
        exclude_if=lambda v: not v,
    )
    captures: int = Field(default=0, description="Captures folded in so far.")


class LiveMap(BaseModel):
    """Everything a top-down view of a live house draws before any walking happens."""

    dataset: str = Field(description="Always ``HM3D-Live``.")
    house: str = Field(description="The materialized house id.")
    scene_id: str = Field(
        default="", description="The HM3D scene behind it.", exclude_if=lambda v: not v
    )
    classes: list[str] = Field(
        default_factory=list,
        description="Class names in the order a capture's ``klass`` indexes into.",
        exclude_if=lambda v: not v,
    )
    palette: list[str] = Field(
        default_factory=list,
        description="One ``#rrggbb`` per class, in the same order.",
        exclude_if=lambda v: not v,
    )
    grids: list[OccupancyGrid] = Field(
        default_factory=list,
        description="One walkability grid per floor.",
        exclude_if=lambda v: not v,
    )
    trajectory: list[list[float]] = Field(
        default_factory=list,
        description="Poses an episode walked, ``[x, y, z]`` each, oldest first.",
        exclude_if=lambda v: not v,
    )
    surveyed: list[SurveyedCells] | None = Field(
        default=None,
        description="One classified-cell layer per surveyed floor. Absent for a bare house.",
        exclude_if=lambda v: v is None,
    )


class CaptureDelta(BaseModel):
    """What one capture added, as parallel arrays over cell indices.

    ``cells[i]`` took class ``classes[i]``. The three cell sets carry no disjointness
    guarantee, against the votes or against each other, so a reader unions them in the order it
    draws them.
    """

    floor_index: int = Field(description="Which grid every index below is against.")
    position: list[float] = Field(
        default_factory=list, description="Where the capture was taken.", exclude_if=lambda v: not v
    )
    heading: float = Field(default=0.0, description="Direction of view in radians.")
    pitch_degrees: float = Field(
        default=0.0,
        description="Camera tilt the capture was taken at, up positive, from level.",
        exclude_if=lambda v: v == 0.0,
    )
    hfov_deg: float | None = Field(
        default=None,
        description="Horizontal field of view of the rig the capture was taken with, in degrees.",
        exclude_if=lambda v: v is None,
    )
    cells: list[int] = Field(
        default_factory=list,
        description="Cell indices whose winning class changed or was set.",
        exclude_if=lambda v: not v,
    )
    classes: list[int] = Field(
        default_factory=list,
        description="The winning class index for each entry of ``cells``.",
        exclude_if=lambda v: not v,
    )
    wall_cells: list[int] = Field(
        default_factory=list, description="Cells wall geometry landed in.", exclude_if=lambda v: not v
    )
    nav_wall_cells: list[int] = Field(
        default_factory=list,
        description="Cells carrying body-height obstacle geometry, which obstruct.",
        exclude_if=lambda v: not v,
    )
    floor_cells: list[int] = Field(
        default_factory=list, description="Cells walkable surface landed in.", exclude_if=lambda v: not v
    )
    free_cells: list[int] = Field(
        default_factory=list,
        description="Obstacle: cells along bearings where depth returned nothing.",
        exclude_if=lambda v: not v,
    )
    contact_cells: list[int] = Field(
        default_factory=list,
        description="Cells a collision kept the body's centre out of.",
        exclude_if=lambda v: not v,
    )
    visible: list[str] = Field(
        default_factory=list,
        description="Node ids this capture alone rendered above the pixel floor.",
        exclude_if=lambda v: not v,
    )
    areas: list[state_models.LiveArea] = Field(
        default_factory=list,
        description=(
            "The floor's area partition after a capture that re-segmented it. Empty on every"
            " other capture, so a replay carries the latest partition up to its own capture."
        ),
        exclude_if=lambda v: not v,
    )


class LiveSurvey(BaseModel):
    """What one live episode's captures have accumulated, as a page reads it.

    The per-cell semantic layer arrives separately as `CaptureDelta` values. The complete
    semantic graph lets a page recover every discovered room and object after a missed capture.
    """

    dataset: str = Field(description="Always ``HM3D-Live``.")
    house: str = Field(description="The scene being surveyed.")
    captures: int = Field(default=0, description="Captures folded in so far.")
    position: list[float] = Field(
        default_factory=list,
        description="Where the agent stands.",
        exclude_if=lambda v: not v,
    )
    heading: float = Field(default=0.0, description="Direction of view there.")
    hfov_deg: float = Field(
        description="Horizontal field of view of the episode's camera rig, in degrees."
    )
    floor_index: int = Field(default=0, description="Which floor's grid the cells index into.")
    room: str = Field(
        default="",
        description="Raw region id the agent stands in.",
        exclude_if=lambda v: not v,
    )
    graph: SceneGraph = Field(
        description="Every room and object the survey has seen, and the frontiers it has walked."
    )
    seen_now: list[str] = Field(
        default_factory=list,
        description="Graph node ids the most recent capture rendered.",
        exclude_if=lambda v: not v,
    )
    openings: list[state_models.Frontier] = Field(
        default_factory=list,
        description="Every way out the survey has found, across every room.",
        exclude_if=lambda v: not v,
    )
    area_names: dict[str, str] = Field(
        default_factory=dict,
        description="Raw area id to its current model-authored name.",
        exclude_if=lambda value: not value,
    )
    areas: list[state_models.LiveArea] = Field(
        default_factory=list,
        description="Current sensor-derived area partitions across floors.",
    )
    area_colours: dict[str, str] = Field(
        default_factory=dict,
        description=(
            "Raw area id to the ``#rrggbb`` fill of the `mapshot.AREA_HUES` hue"
            " `LiveState.area_hues` recorded for it, the colour the model's map gives it. An"
            " area no model map has drawn is absent."
        ),
        exclude_if=lambda value: not value,
    )
    frontier_colour: str = Field(
        default=f"#{bytes(mapshot.FRONTIER_RGB).hex()}",
        description="The ``#rrggbb`` colour frontier cells take on the model's map.",
    )
    route: list[list[float]] = Field(
        default_factory=list,
        description="The navmesh route being walked now, `[x, y, z]` per point.",
        exclude_if=lambda v: not v,
    )


class SensorReading(BaseModel):
    """The three current sensor frames, and how old they are.

    The serving process renders a fresh dashboard-only sample every five seconds while it holds
    the simulator, and publishes a gameplay capture as soon as that changes.

    ``age_ms`` is measured when the value is sent. A reader counts up from it without requiring
    synchronized clocks; ``taken_at`` is the backend's seconds-since-epoch for absolute time.
    """

    episode_id: str = Field(description="The episode the sensor render belongs to.")
    capture: int = Field(
        description="The episode's capture count when these frames were rendered."
    )
    taken_at: float = Field(description="The backend's wall clock at the render, in seconds.")
    age_ms: int = Field(
        description="Milliseconds between the render and this value being sent."
    )
    room: str = Field(
        default="",
        description="Raw region id the frames were rendered in.",
        exclude_if=lambda v: not v,
    )
    colour: bytes = Field(
        default=b"", description="The colour sensor's view, JPEG.", exclude_if=lambda v: not v
    )
    depth: bytes = Field(
        default=b"",
        description="The depth sensor's view, greyscale over `sim.DEPTH_RANGE_M`, near bright.",
        exclude_if=lambda v: not v,
    )


class PoseUpdate(BaseModel):
    """Where the body stands now, published free of the record write rate.

    `sync_state` sends one of these whenever `agent.sim.session.latest_pose` reports a
    new ``sequence``. A walk writes a pose per tick, so a reader animates the body without one
    record write per frame.

    ``elapsed_s`` is the simulation clock every live step message carries: seconds since the
    serving process opened the house.
    """

    episode_id: str = Field(description="The episode the pose belongs to.")
    sequence: int = Field(description="Counts up per episode, oldest lowest.")
    position: list[float] = Field(description="Where the body stands, ``[x, y, z]``.")
    rotation: list[float] = Field(description="Which way it faces, ``[x, y, z, w]``.")
    heading: float = Field(description="The same direction in radians.")
    floor_index: int = Field(default=0, description="The floor its height falls on.")
    room: str = Field(
        default="",
        description="Raw region id the pose falls in.",
        exclude_if=lambda v: not v,
    )
    distance_m: float = Field(default=0.0, description="Metres the current walk has covered.")
    remaining_m: float = Field(default=0.0, description="Metres of the current walk left.")
    walking: bool = Field(default=False, description="A walk is in progress at this pose.")
    elapsed_s: float = Field(
        default=0.0, description="Seconds since the process opened the house."
    )


class MapState(BaseModel):
    """One live episode's complete map, as the backend holds it.

    A reader draws from this value and applies each `MapDelta`. After a revision mismatch, the
    reader requests another state.

    ``revision`` is the episode aggregate's persisted integer revision, in
    nanoseconds. It orders states and deltas without a separate counter. Steps, captures, and
    walks all update that record.
    """

    episode_id: str = Field(description="The episode this state is of.")
    revision: int = Field(
        description="The record's modification time in nanoseconds, which orders every emission."
    )
    map: LiveMap = Field(
        description="The geometry, the trail walked, and every cell the captures classified."
    )
    survey: LiveSurvey = Field(
        description="The graph the captures built, the ways out found, and where the body is."
    )


class MapDelta(BaseModel):
    """What changed in one live episode's map, and which state it applies to.

    ``since`` names the required source revision. A reader holding another revision requests a
    complete state. ``revision`` names the resulting revision.

    The cell arrays use the `CaptureDelta` shape and carry changed cells only. `survey` carries
    the complete graph, frontiers, and pose when any of them changes.
    """

    episode_id: str = Field(description="The episode this delta is of.")
    since: int = Field(description="The revision this applies to.")
    revision: int = Field(description="The revision it brings a reader to.")
    captures: int = Field(default=0, description="Captures folded in so far.")
    layers: list[CaptureDelta] = Field(
        default_factory=list,
        description="Changed semantic and surveyed cells, grouped by their floor.",
        exclude_if=lambda v: not v,
    )
    trail: list[list[float]] = Field(
        default_factory=list,
        description="Poses appended to the trail, oldest first.",
        exclude_if=lambda v: not v,
    )
    openings: list[state_models.Frontier] = Field(
        default_factory=list,
        description="Every frontier of each room whose set changed, sent as a complete room set.",
        exclude_if=lambda v: not v,
    )
    rooms_changed: list[str] = Field(
        default_factory=list,
        description="Raw region ids whose frontiers this delta replaces.",
        exclude_if=lambda v: not v,
    )
    survey: LiveSurvey | None = Field(
        default=None,
        description="The complete graph, ways out, and pose when any of them changed.",
        exclude_if=lambda v: v is None,
    )

    def is_empty(self) -> bool:
        """Whether this delta carries no changes."""
        return not (
            self.layers
            or self.trail
            or self.openings
            or self.survey is not None
        )


def grids_of(dataset: str, house: str, body: str = "habitat") -> list[OccupancyGrid]:
    """``house``'s per-floor walkability grids for ``body``, bit-packed.

    Reads `agent.sim.world.live_map_grids`, whose ``blocked`` is a list of rows of
    booleans as materialization wrote it.
    """
    out = []
    for index, grid in enumerate(world.live_map_grids(dataset, house, body)):
        width = int(grid["gw"])
        out.append(
            OccupancyGrid(
                floor_index=index,
                floor_y=float(grid["floor_y"]),
                gw=width,
                gh=int(grid["gh"]),
                min_x=float(grid["min_x"]),
                min_z=float(grid["min_z"]),
                voxel_m=float(grid["voxel_m"]),
                blocked=pack_bits(grid.get("blocked", []), width),
            )
        )
    return out


def live_graph(state: state_models.EpisodeState) -> SceneGraph:
    """``state``'s rooms, objects and walked frontiers, in the `SceneGraph` shape.

    Reads `agent.mapping.nav.project`, the same fog-of-war projection ``nav_state.md`` renders,
    and adds proximity links between observed objects. Physical nesting and model-declared
    clusters remain intact. A surveyed area
    the episode has not yet entered still draws as a bare room; one holding a label glimpsed
    through a doorway draws that label nested under it, the same as an entered room's contents.
    The viewpoints stay actions (directional `look`, `walk`) rather than nodes
    here.

    Only areas in the current projection become room nodes. The visit order retains obsolete
    segmentation ids to keep display numerals stable, but those ids carry no current room or edge.

    A room's node id is its raw area id and its label is the display id ``nav_state.md`` uses.
    An object's id is ``<room>/<label>``, where the label is the one that document renders,
    since a live episode's objects carry no id `nav_state.md` names. `live_survey` carries room
    type guesses separately so a panel can draw them beside the stable area id.
    """
    view = nav.project(state)
    rooms = nav.rendered_rooms(state)
    for room in state.live.openings:
        if room not in rooms:
            rooms.append(room)
    nodes = [
        SceneNode(id=room, type="room", label=nav.room_display_id(state, room))
        for room in rooms
    ]
    edges = []
    raw_rooms = nav.rendered_rooms(state)
    for raw_room, room in zip(raw_rooms, view.rooms, strict=True):
        labels = nav.display_ids(state, raw_room)

        def emit(node: state_models.KnownNode, parent_id: str, raw_room: str = raw_room) -> None:
            if node.unconfirmed:
                return
            node_id = f"{raw_room}/{node.label}"
            category = node.label.rsplit("_", 1)[0] if node.label[-1:].isdigit() else node.label
            if world.is_surface_category(category):
                for child in node.children:
                    emit(child, parent_id)
                return
            nodes.append(
                SceneNode(
                    id=node_id,
                    type="object",
                    label=category,
                    room_id=raw_room,
                    category=category,
                )
            )
            edges.append(SceneEdge(
                source=parent_id,
                target=node_id,
                type="in" if parent_id == raw_room else "on",
                tree=True,
            ))
            for child in node.children:
                emit(child, node_id)

        for root in room.nodes:
            emit(root, raw_room)
        for group in object_groups.groups(
            state, raw_room, object_groups.observed_ids(state, raw_room)
        ):
            anchor = f"{raw_room}/{labels[group.members[0]]}"
            edges.extend(
                SceneEdge(
                    source=anchor, target=f"{raw_room}/{labels[member]}", type="near",
                )
                for member in group.members[1:]
            )
    unplaced_labels = nav.display_ids(state, "")
    provisional = nav.provisional_object_areas(state)
    for node_id in nav.known_ids(state, ""):
        instance = state.live.instances.get(node_id)
        label = unplaced_labels.get(node_id, node_id)
        if instance is not None and instance.surface_kind is not None:
            continue
        room = provisional.get(node_id)
        graph_id = f"unplaced/{node_id}"
        nodes.append(SceneNode(
            id=graph_id,
            type="object",
            label=label,
            room_id=room,
            category=instance.category if instance is not None else label,
        ))
        if room is not None:
            edges.append(SceneEdge(
                source=room, target=graph_id, type="unconfirmed", tree=True,
            ))
    for pair in sorted(state.graph.traversed_edges):
        edges.append(SceneEdge(source=pair[0], target=pair[1], type="connected"))
    for pair in sorted(nav.visible_area_edges(state) - state.graph.traversed_edges):
        edges.append(SceneEdge(source=pair[0], target=pair[1], type="visible"))
    return SceneGraph(dataset=state.dataset, house=state.house, nodes=nodes, edges=edges)


def in_view(state: state_models.EpisodeState, episode_id: str) -> list[str]:
    """The graph nodes the newest capture rendered: what the body is looking at now.

    The capture is the view cone, so this is the cone expressed in `live_graph`'s own ids --
    see `agent.sim.session.nodes_for`. Empty where the process holds no capture for
    this episode, which is every archived episode and every restart.
    """
    latest = session.latest_capture(episode_id) if episode_id else None
    if latest is None:
        return []
    return session.nodes_for(state, set(session.visible_instance_ids(state, latest.capture)))


def live_survey(
    state: state_models.EpisodeState,
    seen_now: list[str] | None = None,
    episode_id: str = "",
) -> LiveSurvey:
    """``state``'s survey as a page reads it, the per-cell layer left behind."""
    grids = world.live_map_grids(state.dataset, state.house, state.body)
    position = list(state.live.position or [])
    floor_index = (
        state.live.floor_index
        if state.live.floor_index is not None
        else sim.floor_for(grids, position[1] if len(position) > 1 else 0.0)
    )
    return LiveSurvey(
        dataset=state.dataset,
        house=state.house,
        captures=state.live.captures,
        position=position,
        heading=heading_of(state.live.rotation) or 0.0,
        hfov_deg=CAMERA_RIGS[state.live.camera_rig].hfov_deg,
        floor_index=floor_index,
        room=state.graph.location,
        graph=live_graph(state),
        areas=[area for floor in state.live.areas.values() for area in floor],
        area_colours=area_colours(state.live),
        seen_now=list(seen_now if seen_now is not None else in_view(state, episode_id)),
        openings=[
            frontier for frontiers in state.live.openings.values() for frontier in frontiers
        ],
        area_names={
            room: claim.display_name for room, claim in state.graph.area_names.items()
        },
        route=session.latest_route(episode_id) if episode_id else [],
    )


def area_colours(live_state: state_models.LiveState) -> dict[str, str]:
    """Each area id `LiveState.area_hues` names, on any floor, to its hue's ``#rrggbb``."""
    palette = {name: f"#{bytes(rgb).hex()}" for name, rgb in mapshot.AREA_HUES}
    return {
        area: palette[hue]
        for hues in live_state.area_hues.values() for area, hue in hues.items()
        if hue in palette
    }


def sensor_reading(episode_id: str, latest: session.LatestCapture) -> SensorReading:
    """One held capture as the value a reader draws, aged at the moment of sending."""
    return SensorReading(
        episode_id=episode_id,
        capture=latest.sequence,
        taken_at=latest.taken_at,
        age_ms=max(0, round((time.time() - latest.taken_at) * 1000)),
        room=latest.room,
        colour=latest.colour,
        depth=latest.depth,
    )


def sensor_sample(
    episode_id: str,
    capture: int,
    room: str,
    frames: dict[str, bytes],
) -> SensorReading:
    """One dashboard-only render as a current sensor reading."""
    now = time.time()
    return SensorReading(
        episode_id=episode_id,
        capture=capture,
        taken_at=now,
        age_ms=0,
        room=room,
        colour=frames.get("colour", b""),
        depth=frames.get("depth", b""),
    )


def pose_update(
    episode_id: str, pose: session.LivePose, elapsed_s: float | None
) -> PoseUpdate:
    """One held pose as the value a reader draws."""
    return PoseUpdate(
        episode_id=episode_id,
        sequence=pose.sequence,
        position=list(pose.position),
        rotation=list(pose.rotation),
        heading=pose.heading,
        floor_index=pose.floor_index,
        room=pose.room,
        distance_m=pose.distance_m,
        remaining_m=pose.remaining_m,
        walking=pose.walking,
        elapsed_s=0.0 if elapsed_s is None else round(elapsed_s, 2),
    )


def map_state(
    episode_id: str, state: state_models.EpisodeState, revision: int, live_map: LiveMap
) -> MapState:
    """``state``'s complete map at ``revision``.

    ``live_map`` supplies static geometry that a stream can reuse across states.
    """
    return MapState(
        episode_id=episode_id,
        revision=revision,
        map=live_map,
        survey=live_survey(state, episode_id=episode_id),
    )


def map_delta(
    episode_id: str,
    before: state_models.EpisodeState,
    after: state_models.EpisodeState,
    since: int,
    revision: int,
) -> MapDelta:
    """What changed between two readings of one episode's record.

    Survey state is additive: stronger pixel evidence may replace a cell class, cell sets grow,
    and the trail lengthens. The cell arrays contain new or changed entries from ``after``; the
    trail contains appended poses.

    ``survey`` carries the complete graph, frontiers, and pose when any of them changed.
    """
    layers = []
    floor_indexes = sorted(
        set(after.live.evidence.semantic)
        | set(after.live.evidence.wall_cells)
        | set(after.live.evidence.nav_wall_cells)
        | set(after.live.evidence.floor_cells)
        | set(after.live.evidence.free_cells)
        | set(after.live.evidence.contact_cells if after.live else {})
    )
    for floor_index in floor_indexes:
        before_semantic = before.live.evidence.semantic.get(floor_index, {})
        after_semantic = after.live.evidence.semantic.get(floor_index, {})
        changed = [
            cell
            for cell, klass in sorted(after_semantic.items())
            if before_semantic.get(cell) != klass
        ]
        layer = CaptureDelta(
            floor_index=floor_index,
            cells=changed,
            classes=[after_semantic[cell] for cell in changed],
            wall_cells=sorted(
                after.live.evidence.wall_cells.get(floor_index, set())
                - before.live.evidence.wall_cells.get(floor_index, set())
            ),
            nav_wall_cells=sorted(
                after.live.evidence.nav_wall_cells.get(floor_index, set())
                - before.live.evidence.nav_wall_cells.get(floor_index, set())
            ),
            floor_cells=sorted(
                after.live.evidence.floor_cells.get(floor_index, set())
                - before.live.evidence.floor_cells.get(floor_index, set())
            ),
            free_cells=sorted(
                after.live.evidence.free_cells.get(floor_index, set())
                - before.live.evidence.free_cells.get(floor_index, set())
            ),
            contact_cells=sorted(
                (after.live.evidence.contact_cells.get(floor_index, set()) if after.live else set())
                - (before.live.evidence.contact_cells.get(floor_index, set()) if before.live else set())
            ),
        )
        if (
            layer.cells or layer.wall_cells or layer.nav_wall_cells or layer.floor_cells
            or layer.free_cells or layer.contact_cells
        ):
            layers.append(layer)
    rooms_changed = [
        room
        for room in sorted(after.live.openings)
        if [one.model_dump() for one in after.live.openings.get(room) or []]
        != [one.model_dump() for one in before.live.openings.get(room) or []]
    ]
    moved = (
        after.live.position != before.live.position
        or after.live.rotation != before.live.rotation
        or after.graph.location != before.graph.location
        or len(after.live.instances) != len(before.live.instances)
        or bool(rooms_changed)
        or after.graph.traversed_edges != before.graph.traversed_edges
        or after.live.areas != before.live.areas
        or after.graph.area_names != before.graph.area_names
    )
    trail = list(after.live.pose_history or [])[len(before.live.pose_history or []) :]
    return MapDelta(
        episode_id=episode_id,
        since=since,
        revision=revision,
        captures=after.live.captures,
        layers=layers,
        trail=trail,
        openings=[
            frontier for room in rooms_changed for frontier in after.live.openings.get(room) or []
        ],
        rooms_changed=rooms_changed,
        survey=live_survey(after, episode_id=episode_id) if moved or trail else None,
    )


def capture_delta(
    capture: projection.Capture,
    state: state_models.EpisodeState,
    grid: dict[str, float | int],
) -> CaptureDelta:
    """The cells one capture touched, each carrying the survey's winning class for it.

    `agent.sim.session` settles each cell on the class with the most accumulated pixel
    evidence, and the page draws that winning class.
    """
    cells, classes = [], []
    seen: set[int] = set()
    for vote in capture.votes:
        cell = session.cell_of(grid, vote.x, vote.z)
        if cell < 0 or cell in seen:
            continue
        seen.add(cell)
        cells.append(cell)
        classes.append(
            state.live.evidence.semantic.get(capture.floor_index, {}).get(cell, vote.klass)
        )
    return CaptureDelta(
        floor_index=capture.floor_index,
        position=capture.position,
        heading=capture.heading,
        pitch_degrees=capture.pitch_degrees,
        hfov_deg=CAMERA_RIGS[state.live.camera_rig].hfov_deg,
        cells=cells,
        classes=classes,
        wall_cells=capture.wall_cells,
        nav_wall_cells=capture.nav_wall_cells,
        floor_cells=capture.floor_cells,
        free_cells=capture.free_cells,
        visible=session.visible_instance_ids(state, capture),
    )

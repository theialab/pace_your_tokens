"""Declare and run `get_live_map`: the top-down geometry of a live house, and what a survey
has painted on it.

Everything a map draws before a single capture lands -- the per-floor walkability grids -- plus
a named episode's walked trajectory and classified cells. Areas travel with the episode's live
survey (`sync_state`). Each response contains the complete picture needed to redraw the map.

``dataset``/``house`` read a house directly for corpus checks and materialized houses with no
episode.

The reply rides msgpack: `agent.mapping.wire` says which fields make that necessary.
"""

from __future__ import annotations

import a11

from pydantic import BaseModel, Field

from agent import engine, types
from agent.sim import world
from agent.actions import deadline
from agent.mapping import object_category, wire
from agent.sim import sim


class LiveMapRequest(BaseModel):
    """Which live house to read, by the episode in it or by the house itself."""

    model_config = types.STRICT

    episode_id: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description=(
            "A live episode whose house to read. The reply then also carries what that"
            " episode walked and what its captures painted. Give this or `dataset`+`house`."
        ),
    )
    dataset: str = Field(
        default="",
        exclude_if=lambda v: not v,
        description="A live dataset, for a house carrying no episode yet.",
    )
    house: str = Field(
        default="", exclude_if=lambda v: not v, description="The house id, beside `dataset`."
    )

GET_LIVE_MAP_SCHEMA = a11.ActionSchema(
    name="get_live_map",
    description=(
        "The top-down geometry of an HM3D-Live house: one navmesh-derived walkability grid\n"
        "per floor. Named by an\n"
        "episode, the reply also carries the poses that episode walked and the cells its\n"
        "captures have classified. A house-scoped read supports the complete pre-start floor\n"
        "preview; an episode remains fixed to the floor chosen when it opened."
    ),
    inputs={
        "request": a11.ActionPortSchema(name="request", type=f"{LiveMapRequest.__module__}.{LiveMapRequest.__qualname__}", typeinfo=LiveMapRequest, required=True, unary=True, description="Which live house to read."),
    },
    outputs={
        "map": a11.ActionPortSchema(
            name="map",
            type="application/x-msgpack",
            typeinfo=wire.LiveMap,
            required=True,
            unary=True,
            description="The house's grids and object footprints.",
        ),
    },
)


async def get_live_map(action: a11.Action) -> None:
    """One live house's map, named by an episode or by the house itself."""
    request = await action["request"].consume(LiveMapRequest, timeout=deadline.remaining(action))
    trajectory: list[list[float]] = []
    state = None
    if request.episode_id:
        state = engine.load_state(request.episode_id)
        dataset, house, named = state.dataset, state.house, request.episode_id
        trajectory = [list(pose[:3]) for pose in state.live.pose_history or []]
    elif request.dataset and request.house:
        dataset, house = request.dataset, request.house
        named = f"{dataset}/{house}"
    else:
        raise a11.Status(
            code=a11.StatusCode.INVALID_ARGUMENT,
            message="get_live_map needs either an episode_id or a dataset and a house",
        ).to_exception()
    live_map = _live_map(dataset, house, trajectory, state)
    await action.logf(
        "get_live_map %s: %s/%s, %d floors, %d poses, %d surveyed cells",
        named,
        dataset,
        house,
        len(live_map.grids),
        len(live_map.trajectory),
        sum(
            len(set(layer.cells) | set(layer.wall_cells) | set(layer.floor_cells))
            for layer in live_map.surveyed or []
        ),
    )
    await action["map"].finalize(live_map, mimetype="application/x-msgpack")


def live_map_of(episode_id: str, state) -> wire.LiveMap:
    """One episode's complete map, geometry and survey together.

    `sync_state` reads the static geometry once and reuses it in every emitted state.
    """
    trajectory = [list(pose[:3]) for pose in state.live.pose_history or []]
    return _live_map(state.dataset, state.house, trajectory, state)


def _live_map(
    dataset: str, house: str, trajectory: list[list[float]], state
) -> wire.LiveMap:
    """The house's geometry, the trail walked, and what the captures classified."""
    return wire.LiveMap(
        dataset=dataset,
        house=house,
        scene_id=world.scene_id(dataset, house),
        classes=list(sim.SEMANTIC_CLASSES),
        palette=[
            object_category.hex_of(object_category.class_rgb(name))
            for name in sim.SEMANTIC_CLASSES
        ],
        grids=wire.grids_of(dataset, house, state.body if state is not None else "habitat"),
        trajectory=trajectory,
        surveyed=_surveyed(state),
    )


def _surveyed(state) -> list[wire.SurveyedCells] | None:
    """What one episode's captures have classified, or ``None`` where no episode was named.

    The value contains the complete survey as MessagePack parallel arrays.
    """
    if state is None or not state.is_surveyed():
        return None
    floors = sorted(
        set(state.live.evidence.semantic)
        | set(state.live.evidence.wall_cells)
        | set(state.live.evidence.nav_wall_cells)
        | set(state.live.evidence.floor_cells)
        | set(state.live.evidence.free_cells)
        | set(state.live.evidence.contact_cells)
    )
    return [
        wire.SurveyedCells(
            floor_index=floor,
            cells=sorted(state.live.evidence.semantic.get(floor, {})),
            classes=[
                state.live.evidence.semantic[floor][cell]
                for cell in sorted(state.live.evidence.semantic.get(floor, {}))
            ],
            wall_cells=sorted(state.live.evidence.wall_cells.get(floor, set())),
            nav_wall_cells=sorted(state.live.evidence.nav_wall_cells.get(floor, set())),
            floor_cells=sorted(state.live.evidence.floor_cells.get(floor, set())),
            free_cells=sorted(state.live.evidence.free_cells.get(floor, set())),
            contact_cells=sorted(state.live.evidence.contact_cells.get(floor, set())),
            captures=state.live.captures,
        )
        for floor in floors
    ]

import math
from io import BytesIO

import pytest
from PIL import Image

from agent import sim, state as models
from agent.mapping import mapshot, object_category
from agent.sim import sim as sim_module


def test_cone_only_floor_has_distinct_colour() -> None:
    image, _ = mapshot.render(
        grid={
            "floor_y": 0.0,
            "gw": 3,
            "gh": 1,
            "min_x": 0.0,
            "min_z": 0.0,
            "voxel_m": 1.0,
            "blocked": [[False, False, False]],
        },
        floor_index=0,
        semantic={1: 0},
        wall_cells={1},
        floor_cells={0, 1},
        surveyed={0, 1},
        palette=[(200, 10, 20)],
        width_px=3,
    )

    pixels = Image.open(BytesIO(image)).convert("RGB")
    assert pixels.getpixel((0, 0)) == mapshot.CONE_FLOOR_RGB
    assert pixels.getpixel((1, 0)) == (200, 10, 20)
    assert pixels.getpixel((2, 0)) == mapshot.UNSEEN_RGB


def test_no_return_cells_cover_the_navmesh_away_from_floor() -> None:
    image, _ = mapshot.render(
        grid={
            "floor_y": 0.0,
            "gw": 4,
            "gh": 1,
            "min_x": 0.0,
            "min_z": 0.0,
            "voxel_m": 1.0,
            "blocked": [[False, False, False, False]],
        },
        floor_index=0,
        semantic={},
        wall_cells=set(),
        floor_cells={0},
        free_cells={0, 1, 3},
        surveyed={0, 1, 3},
        palette=[],
        width_px=4,
    )

    pixels = Image.open(BytesIO(image)).convert("RGB")
    assert pixels.getpixel((0, 0)) == mapshot.CONE_FLOOR_RGB
    assert pixels.getpixel((1, 0)) == mapshot.WALKABLE_RGB
    assert pixels.getpixel((3, 0)) == mapshot.NO_RETURN_RGB


def test_no_return_cells_are_named_in_the_legend() -> None:
    entries = mapshot._entries(
        semantic={}, wall_cells=set(), floor_cells=set(), palette=[], classes=["wall"],
        trailed=False, standing=False, free_cells={4},
    )

    assert (mapshot.NO_RETURN_RGB, mapshot.NO_RETURN_LABEL) in entries


def test_named_classes_draw_a_legend_band_under_the_floor() -> None:
    grid = {
        "floor_y": 0.0,
        "gw": 3,
        "gh": 1,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "blocked": [[False, False, False]],
    }
    bare, without = mapshot.render(
        grid=grid,
        floor_index=0,
        semantic={1: 0},
        wall_cells=set(),
        floor_cells={0, 1},
        surveyed={0, 1},
        palette=[(200, 10, 20)],
        width_px=240,
    )
    drawn, legend = mapshot.render(
        grid=grid,
        floor_index=0,
        semantic={1: 0},
        wall_cells=set(),
        floor_cells={0, 1},
        surveyed={0, 1},
        palette=[(200, 10, 20)],
        width_px=240,
        classes=["seating"],
    )

    assert without.legend_px == 0
    assert legend.legend_px > 0
    assert legend.height_px == without.height_px
    # The floor keeps its own size and the band is added under it.
    assert Image.open(BytesIO(drawn)).size == (
        Image.open(BytesIO(bare)).width,
        Image.open(BytesIO(bare)).height + legend.legend_px,
    )


def test_a_margin_crops_the_picture_to_the_survey() -> None:
    """The window is the evidence plus the margin, padded past the grid where it reaches."""
    grid = {
        "floor_y": 0.0,
        "gw": 40,
        "gh": 40,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "blocked": [[False] * 40 for _ in range(40)],
    }
    surveyed = {20 * 40 + 20}
    image, legend = mapshot.render(
        grid=grid,
        floor_index=0,
        semantic={},
        wall_cells=set(),
        floor_cells=surveyed,
        surveyed=surveyed,
        palette=[],
        width_px=64,
        margin_m=3.0,
        agent=[20.5, 0.0, 20.5],
    )

    # One surveyed cell, three metres of margin, widened to the smallest span drawn.
    assert (legend.gw, legend.gh) == (8, 8)
    assert (legend.min_x, legend.min_z) == (17.0, 17.0)
    assert Image.open(BytesIO(image)).width == legend.width_px


def test_a_window_reaching_past_the_floor_pads_with_unseen() -> None:
    """A survey against the floor's edge keeps its margin, so the frame is never the boundary."""
    grid = {
        "floor_y": 0.0,
        "gw": 4,
        "gh": 4,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "blocked": [[False] * 4 for _ in range(4)],
    }
    _image, legend = mapshot.render(
        grid=grid,
        floor_index=0,
        semantic={},
        wall_cells=set(),
        floor_cells={0},
        surveyed={0},
        palette=[],
        width_px=64,
        margin_m=2.0,
    )

    assert legend.min_x < 0.0 and legend.min_z < 0.0
    assert legend.gw > 4 and legend.gh > 4


def test_an_anchored_window_keeps_a_stationary_agent_at_the_same_pixel() -> None:
    grid = {
        "floor_y": 0.0,
        "gw": 40,
        "gh": 40,
        "min_x": 0.0,
        "min_z": 0.0,
        "voxel_m": 1.0,
        "blocked": [[False] * 40 for _ in range(40)],
    }
    agent = [20.5, 0.0, 20.5]

    legends = [
        mapshot.render(
            grid=grid,
            floor_index=0,
            semantic={},
            wall_cells=set(),
            floor_cells=evidence,
            surveyed=evidence,
            palette=[],
            width_px=180,
            margin_m=2.0,
            agent=agent,
            frame_anchor=agent,
        )[1]
        for evidence in ({20 * 40 + 20}, {20 * 40 + 20, 4 * 40 + 35})
    ]

    assert legends[1].gw > legends[0].gw
    assert legends[1].gh > legends[0].gh
    assert [mapshot.world_to_pixel(legend, agent) for legend in legends] == [
        (90.0, 90.0),
        (90.0, 90.0),
    ]


def test_pixel_grid_draws_labelled_lines_and_keeps_the_legend() -> None:
    grid = {
        "floor_y": 0.0, "gw": 8, "gh": 8, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0,
        "blocked": [[False] * 8 for _ in range(8)],
    }
    drawn = {
        grid_px: mapshot.render(
            grid=grid, floor_index=0, semantic={}, wall_cells=set(),
            floor_cells=set(range(64)), surveyed=set(range(64)), palette=[],
            width_px=256, grid_px=grid_px,
        )
        for grid_px in (None, 64)
    }

    assert drawn[None][1] == drawn[64][1]
    plain = Image.open(BytesIO(drawn[None][0])).convert("RGB")
    lined = Image.open(BytesIO(drawn[64][0])).convert("RGB")
    assert lined.getpixel((64, 200)) == mapshot.GRID_LINE_RGB
    assert lined.getpixel((200, 128)) == mapshot.GRID_LINE_RGB
    assert plain.getpixel((64, 200)) == mapshot.CONE_FLOOR_RGB
    assert lined.getpixel((100, 100)) == plain.getpixel((100, 100))


def test_collision_points_are_drawn_and_named_in_the_legend() -> None:
    image, _legend = mapshot.render(
        grid={
            "floor_y": 0.0, "gw": 3, "gh": 1, "min_x": 0.0, "min_z": 0.0, "voxel_m": 1.0,
            "blocked": [[False, False, False]],
        },
        floor_index=0,
        semantic={},
        wall_cells=set(),
        floor_cells={0, 1, 2},
        surveyed={0, 1, 2},
        palette=[],
        width_px=3,
        contact_cells={1},
    )
    entries = mapshot._entries(
        semantic={}, wall_cells=set(), floor_cells=set(), palette=[], classes=["wall"],
        trailed=False, standing=False, contact_cells={1},
    )

    assert Image.open(BytesIO(image)).convert("RGB").getpixel((1, 0)) == mapshot.CONTACT_RGB
    assert (mapshot.CONTACT_RGB, mapshot.CONTACT_LABEL) in entries


MAP_GRID = {"floor_y": 0.0, "gw": 200, "gh": 200, "min_x": -4.0, "min_z": -4.0, "voxel_m": 0.04}


def _block(col0: int, col1: int, row0: int, row1: int) -> set[int]:
    return {row * 200 + col for row in range(row0, row1) for col in range(col0, col1)}


def _map_state(
    floor: set[int],
    areas: list[models.LiveArea] | None = None,
    frontiers: list[models.Frontier] | None = None,
    **live: object,
) -> models.EpisodeState:
    start = [-4.0 + 30 * 0.04, 0.0, -4.0 + 30 * 0.04]
    return models.EpisodeState(
        dataset="HM3D-Live", house="map-test", seed=1,
        graph=models.GraphState(location=""),
        live=models.LiveState(
            floor_index=0, position=start, rotation=[0.0, 0.0, 0.0, 1.0],
            pose_history=[start], look_poses=[[*start, math.pi]],
            evidence=models.SurveyEvidence(floor_cells={0: floor}),
            areas={0: areas or []},
            openings={"area_1": frontiers or []},
            **live,
        ),
    )


def _colours(image: bytes) -> set[tuple[int, int, int]]:
    picture = Image.open(BytesIO(image)).convert("RGB")
    return {colour for _count, colour in picture.getcolors(1 << 20)}


def _area(name: str, cells: set[int], position: list[float] | None = None) -> models.LiveArea:
    return models.LiveArea(id=name, cells=sorted(cells), position=position or [])


def test_episode_map_window_reads_observed_cells_alone() -> None:
    state = _map_state(_block(10, 60, 20, 45))
    image, legend = mapshot.episode_map(state, [MAP_GRID])
    again, _ = mapshot.episode_map(state, [{**MAP_GRID, "gh": 5000}])

    assert again == image
    # 2 m by 1 m of floor plus 0.25 m of fog on every side, at 4 cm a pixel.
    assert legend.width_px in (63, 64)
    assert legend.height_px in (38, 39)
    assert Image.open(BytesIO(image)).size == (legend.width_px, legend.height_px)
    u, v = legend.pixel(0.0, 0.0)
    assert legend.point(u - 0.5, v - 0.5) == pytest.approx((0.0, 0.0))


def test_episode_map_halves_its_pixels_at_eight_centimetres() -> None:
    state = _map_state(_block(10, 60, 20, 45))
    _image, legend = mapshot.episode_map(state, [MAP_GRID], metres_per_px=0.08)
    assert legend.width_px in (32, 33)


def test_free_ray_cells_draw_inside_the_window_and_never_widen_it() -> None:
    state = _map_state(_block(10, 60, 20, 45))
    _image, plain = mapshot.episode_map(state, [MAP_GRID])
    # A no-return ray 4 m past the floor's east edge, and one inside the floor's box.
    state.live.evidence.free_cells[0] = _block(60, 160, 30, 31) | _block(20, 30, 30, 31)
    _image, rayed = mapshot.episode_map(state, [MAP_GRID])
    assert (rayed.width_px, rayed.height_px) == (plain.width_px, plain.height_px)


def test_the_arrow_stays_whole_at_the_window_edge() -> None:
    state = _map_state(_block(30, 60, 30, 60))
    image, legend = mapshot.episode_map(state, [MAP_GRID])
    picture = Image.open(BytesIO(image)).convert("RGB")
    border = [picture.getpixel((u, v)) for u in range(legend.width_px)
              for v in (0, legend.height_px - 1)]
    border += [picture.getpixel((u, v)) for v in range(legend.height_px)
               for u in (0, legend.width_px - 1)]
    assert mapshot.MODEL_ARROW_RGB in _colours(image)
    assert mapshot.MODEL_ARROW_RGB not in border


def test_area_keeps_its_hue_after_a_new_area_appears() -> None:
    left, right = _block(10, 30, 10, 30), _block(30, 50, 10, 30)
    state = _map_state(left | right, [_area("area_1", left), _area("area_2", right)])
    _image, first = mapshot.episode_map(state, [MAP_GRID])
    state.live.area_hues[0] = first.areas
    # The record on disk keeps them.
    restored = models.EpisodeState.from_json_text(state.to_json_text())
    assert restored.live.area_hues == {0: first.areas}

    below = _block(10, 50, 30, 50)
    restored.live.evidence.floor_cells[0] |= below
    restored.live.areas[0] = [_area("area_0", below), *restored.live.areas[0]]
    _image, second = mapshot.episode_map(restored, [MAP_GRID])

    assert second.areas["area_1"] == first.areas["area_1"]
    assert second.areas["area_2"] == first.areas["area_2"]
    assert second.areas["area_0"] not in (first.areas["area_1"], first.areas["area_2"])


def test_stored_hue_holds_over_the_deterministic_pick() -> None:
    cells = _block(10, 30, 10, 30)
    state = _map_state(cells, [_area("area_1", cells)])
    assert mapshot.area_hues(state.live, MAP_GRID, 0) == {"area_1": "blue"}
    state.live.area_hues[0] = {"area_1": "red", "area_9": "teal"}
    assert mapshot.area_hues(state.live, MAP_GRID, 0) == {"area_1": "red"}


def test_hue_repeats_only_once_every_hue_is_in_use() -> None:
    state = _map_state(set(), [
        _area("area_1", _block(0, 10, 0, 10)),
        # Across a 0.4 m strip of fog: touching.
        _area("area_2", _block(20, 30, 0, 10)),
        # Far from both.
        _area("area_3", _block(0, 10, 190, 200)),
    ])
    hues = mapshot.area_hues(state.live, MAP_GRID, 0)
    assert len(set(hues.values())) == 3


def test_hue_repeats_farthest_once_every_hue_is_taken() -> None:
    count = len(mapshot.AREA_HUES) + 1
    # A row of areas 0.4 m apart, each touching its neighbours alone.
    state = _map_state(set(), [
        _area(f"area_{n}", _block(n * 15, n * 15 + 5, 0, 5)) for n in range(count)
    ])
    hues = mapshot.area_hues(state.live, MAP_GRID, 0)
    assert hues[f"area_{count - 1}"] == hues["area_0"]


def test_touching_areas_never_share_a_hue_across_a_wall() -> None:
    # Ten areas around a hub, each 0.2 m from it across a wall; the hub takes a hue first.
    hub = _block(90, 110, 90, 110)
    spokes = [_block(80 + 35 * (n % 2), 85 + 35 * (n % 2), 90 + 4 * (n // 2), 93 + 4 * (n // 2))
              for n in range(10)]
    state = _map_state(set(), [
        _area("area_0", hub), *(_area(f"area_{n + 1}", cells) for n, cells in enumerate(spokes)),
    ])
    state.live.area_hues[0] = {f"area_{n + 1}": "blue" for n in range(10)}
    hues = mapshot.area_hues(state.live, MAP_GRID, 0)
    gaps = mapshot._gaps(MAP_GRID, state.live.areas[0])
    for one, near in gaps.items():
        for other, metres in near.items():
            if metres <= mapshot.TOUCH_M:
                assert hues[one] != hues[other], (one, other)


def test_plain_map_draws_no_area_or_frontier_colour() -> None:
    cells = _block(10, 50, 10, 40)
    edge = models.Frontier(id="area_1/1", cells=sorted(_block(49, 50, 15, 30)))
    state = _map_state(cells, [_area("area_1", cells)], [edge])
    marks = {rgb for _name, rgb in mapshot.AREA_HUES} | {mapshot.FRONTIER_RGB}

    full, _legend = mapshot.episode_map(state, [MAP_GRID])
    plain, legend = mapshot.episode_map(state, [MAP_GRID], areas=False, frontiers=False)

    assert _colours(full) & marks == {mapshot.AREA_HUES[0][1], mapshot.FRONTIER_RGB}
    assert not _colours(plain) & marks
    assert mapshot.MODEL_FLOOR_RGB in _colours(plain)
    assert legend.areas == {}


def test_added_word_cells_paint_the_added_mark_and_goals_paint_none() -> None:
    added = sim_module.SEMANTIC_CLASSES.index(object_category.ADDED_WORD)
    chair = sim_module.SEMANTIC_CLASSES.index("seating")
    semantic = {cell: added for cell in _block(15, 18, 15, 18)}
    semantic.update({cell: chair for cell in _block(30, 33, 15, 18)})
    state = _map_state(_block(10, 60, 10, 40), perception="detector")
    state.live.evidence.semantic = {0: semantic}
    state.mission = models.Mission(
        instruction="Can you find the chair?",
        goal=models.SearchGoal(category="chair", targets=[]),
    )

    image, legend = mapshot.episode_map(state, [MAP_GRID])
    assert mapshot.ADDED_RGB in _colours(image)
    assert "detected word #00e6ff" in legend.key()

    state.live.evidence.semantic = {0: {cell: chair for cell in _block(30, 33, 15, 18)}}
    plain, legend = mapshot.episode_map(state, [MAP_GRID])
    assert mapshot.ADDED_RGB not in _colours(plain)
    assert "detected word #00e6ff" in legend.key()


@pytest.mark.parametrize("heading", [math.pi, 0.7, -2.0])
def test_body_arrow_points_up_while_facing_the_start_facing(heading: float) -> None:
    state = _map_state(_block(10, 60, 10, 50))
    state.live.rotation = sim.coeffs_of(heading)
    state.live.origin = models.EpisodeFrame(
        position=list(state.live.pose_history[0][:3]), heading=heading,
    )
    image, legend = mapshot.episode_map(state, [MAP_GRID])
    picture = Image.open(BytesIO(image)).convert("RGB")
    u, v = (round(value) for value in legend.pixel(0.0, 0.0))
    above = sum(picture.getpixel((u, v - d)) == mapshot.MODEL_ARROW_RGB for d in range(3, 11))
    below = sum(picture.getpixel((u, v + d)) == mapshot.MODEL_ARROW_RGB for d in range(3, 11))
    assert above > below
    edge = [picture.getpixel((u, v - d)) for d in range(9, 17)]
    assert mapshot.MODEL_ARROW_OUTLINE_RGB in edge
    assert mapshot.AGENT_RGB not in _colours(image)


def test_episode_map_tags_each_area_in_its_open_fill() -> None:
    west, east = _block(10, 60, 20, 60), _block(60, 110, 20, 60)
    state = _map_state(west | east, areas=[_area("west", west), _area("east", east)])
    image, legend = mapshot.episode_map(state, [MAP_GRID])
    _plain, untagged = mapshot.episode_map(state, [MAP_GRID], areas=False)

    def white(png: bytes) -> int:
        counts = dict((colour, count) for count, colour in
                      Image.open(BytesIO(png)).convert("RGB").getcolors(1 << 20))
        return counts.get(mapshot.AREA_TAG_BG_RGB, 0)

    assert white(image) > white(_plain) + 100
    picture = Image.open(BytesIO(image)).convert("RGB")
    tagged = [u for u in range(picture.width) if any(
        picture.getpixel((u, v)) == mapshot.AREA_TAG_BG_RGB for v in range(picture.height)
    )]
    assert min(tagged) < picture.width / 2 < max(tagged)
    assert legend.width_px == untagged.width_px

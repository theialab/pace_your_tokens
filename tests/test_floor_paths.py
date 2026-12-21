"""Shortest paths over surveyed floor."""

from agent.mapping.floor_paths import FloorPaths, navmesh_obstacles, routing_cells, walked_cells


def test_object_goals_use_the_reachable_centre() -> None:
    grid = dict(gw=30, gh=1, min_x=0, min_z=0, voxel_m=0.04)
    paths = FloorPaths(grid, set(range(30)), [0.02, 0.0, 0.02])

    goals = paths.object_goals([0.82, 0.0, 0.02])

    assert goals == {20}


def test_object_goals_choose_from_allowed_floor_before_selecting_clearance() -> None:
    grid = dict(gw=30, gh=1, min_x=0, min_z=0, voxel_m=0.04)
    paths = FloorPaths(grid, set(range(30)), [0.02, 0.0, 0.02])

    goals = paths.object_goals([0.82, 0.0, 0.02], allowed={10, 11, 12})

    assert goals == {12}


def test_route_starts_from_a_body_cell_marked_as_a_nav_wall() -> None:
    grid = dict(gw=5, gh=1, min_x=0, min_z=0, voxel_m=1.0,
                blocked=[[False] * 5])
    start = [0.5, 0.0, 0.5]

    cells = routing_cells(grid, {0, 1, 2, 3, 4}, {0}, start, 0.18)
    distance, points = FloorPaths(grid, cells, start).route({4})

    assert distance == 4.0
    assert points[-1] == [4.5, 0.0, 0.5]
    grid["blocked"][0][1] = True
    blocked = routing_cells(grid, {0, 1, 2, 3, 4}, {0, 1}, start, 0.18)
    assert FloorPaths(grid, blocked, start).route({4}) == (None, [])


def test_a_raster_blocked_pose_routes_back_along_its_physical_trail() -> None:
    grid = dict(gw=10, gh=1, min_x=0, min_z=0, voxel_m=0.1,
                blocked=[[False] * 5 + [True] + [False] * 4])
    start = [0.55, 0.0, 0.05]
    trail = [[0.45, 0.0, 0.05], start]
    blocked = navmesh_obstacles(grid, {5})
    cells = routing_cells(
        grid, set(range(10)), blocked, start, 0.0,
        unknown_walkable=True, contacts={6}, walked=walked_cells(grid, trail),
    )

    assert FloorPaths(grid, cells, start).route({0})[0] is not None
    assert FloorPaths(grid, cells, start).route({9}) == (None, [])
    assert 6 not in cells
    without_trail = routing_cells(
        grid, set(range(10)), blocked, start, 0.0,
        unknown_walkable=True, contacts={6},
    )
    assert FloorPaths(grid, without_trail, start).route({0})[0] is not None
    assert FloorPaths(grid, without_trail, start).route({9}) == (None, [])


def test_navmesh_obstacles_filter_only_observed_cells_that_reject_standing() -> None:
    grid = dict(gw=3, gh=1, blocked=[[False, True, False]])

    assert navmesh_obstacles(grid, {0, 1}) == {1}
    assert navmesh_obstacles(dict(gw=3, gh=1), {0, 1}) == {0, 1}


def test_surveyed_floor_beside_a_raster_edge_stays_routable() -> None:
    grid = dict(gw=5, gh=5, min_x=0, min_z=0, voxel_m=0.04,
                blocked=[[row == 2 and col == 2 for col in range(5)] for row in range(5)])

    cells = routing_cells(grid, set(range(25)), set(), [0.02, 0.0, 0.02], 0.18)

    assert cells == set(range(25)) - {12}


def test_an_unsurveyed_raster_edge_takes_no_clearance() -> None:
    grid = dict(gw=5, gh=1, min_x=0, min_z=0, voxel_m=0.04,
                blocked=[[False, False, True, False, False]])

    cells = routing_cells(grid, {0, 1, 3, 4}, set(), [0.02, 0.0, 0.02], 0.18)

    assert cells == {0, 1, 3, 4}


def test_a_body_on_a_cell_beside_the_edge_routes_out() -> None:
    grid = dict(gw=5, gh=3, min_x=0, min_z=0, voxel_m=0.04,
                blocked=[[col == 2 for col in range(5)], [False] * 5, [False] * 5])
    start = [0.06, 0.0, 0.02]

    cells = routing_cells(grid, set(range(15)), set(), start, 0.18)

    assert 1 in cells
    assert FloorPaths(grid, cells, start).route({4})[0] is not None


def test_a_one_cell_doorway_between_raster_edges_stays_open() -> None:
    grid = dict(gw=9, gh=3, min_x=0, min_z=0, voxel_m=0.04,
                blocked=[[col == 4 and row != 1 for col in range(9)] for row in range(3)])
    start = [0.02, 0.0, 0.06]

    cells = routing_cells(grid, set(range(27)), set(), start, 0.18)

    assert 13 in cells
    assert FloorPaths(grid, cells, start).route({17})[0] is not None


def test_a_coarse_grid_takes_no_edge_clearance() -> None:
    grid = dict(gw=3, gh=1, min_x=0, min_z=0, voxel_m=1.0,
                blocked=[[False, False, True]])

    cells = routing_cells(grid, {0, 1, 2}, set(), [0.5, 0.0, 0.5], 0.18)

    assert cells == {0, 1}


def test_a_body_walked_into_a_raster_blocked_band_routes_out_along_its_walk() -> None:
    grid = dict(gw=5, gh=5, min_x=0, min_z=0, voxel_m=0.1,
                blocked=[[row <= 1 or col <= 1 for col in range(5)] for row in range(5)])
    start = [0.15, 0.0, 0.15]
    trail = [[0.45, 0.0, 0.45], [0.215, 0.0, 0.205], start]

    stranded = routing_cells(grid, set(range(25)), set(), start, 0.17, unknown_walkable=True)
    cells = routing_cells(
        grid, set(range(25)), set(), start, 0.17,
        unknown_walkable=True, walked=walked_cells(grid, trail),
    )

    assert FloorPaths(grid, stranded, start).route({24}) == (None, [])
    assert {6, 7, 12} <= cells
    assert FloorPaths(grid, cells, start).route({24})[0] is not None
    assert 0 not in cells


def test_a_walked_cell_beside_a_contact_keeps_the_way_back() -> None:
    grid = dict(gw=5, gh=3, min_x=0, min_z=0, voxel_m=0.1,
                blocked=[[row != 1 for col in range(5)] for row in range(3)])
    start = [0.45, 0.0, 0.15]
    walked = walked_cells(grid, [[0.05, 0.0, 0.15], start])

    stranded = routing_cells(grid, set(range(15)), set(), start, 0.17, contacts={2})
    cells = routing_cells(grid, set(range(15)), set(), start, 0.17, contacts={2}, walked=walked)

    assert FloorPaths(grid, stranded, start).route({5}) == (None, [])
    assert FloorPaths(grid, cells, start).route({5})[0] is not None
    assert 2 not in cells


def test_walked_cells_follow_each_leg_and_break_off_the_floor() -> None:
    grid = dict(gw=4, gh=4, min_x=0, min_z=0, voxel_m=1.0)

    assert walked_cells(grid, [[0.5, 0.0, 0.5], [2.5, 0.0, 0.5]]) == {0, 1, 2}
    assert walked_cells(grid, [[0.5, 0.0, 0.5], None, [2.5, 0.0, 2.5]]) == {0, 10}
    assert walked_cells(grid, [[0.5, 0.0, 0.5], [1.5, 0.0, 1.5]]) == {0, 1, 4, 5}

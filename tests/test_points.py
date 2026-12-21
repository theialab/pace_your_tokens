"""Episode-frame points, the shared target set and `recall` over them."""

import math

import pytest
from a11 import status as a11_status

from agent import types
from agent.episode import text_map
from agent.records import repository
from agent.sim import world
from agent.actions.skills import finish as finish_action
from agent import state as models
from agent.episode import outcomes, points, render, steps
from agent.episode import recall as episode_recall
from agent.sim import session
from agent.records.repository import EpisodeRepository
from agent.episode.session import EpisodeSession

GRID = dict(gw=10, gh=6, min_x=0.0, min_z=0.0, voxel_m=0.5, floor_y=0.0)


def instance(node_id, category, room, cells, low, high, supporter=""):
    return models.LiveInstance(
        node_id=node_id, category=category, room=room, pixels=1, supporter=supporter,
        evidence_cells={0: cells}, aabb_min=low, aabb_max=high,
    )


@pytest.fixture
def house(monkeypatch, tmp_path):
    """A 5 by 3 m floor: A0 west of x=2.5, A1 east of it; the body starts facing -z."""
    west = [cell for cell in range(60) if cell % 10 < 5]
    east = [cell for cell in range(60) if cell % 10 >= 5]
    state = models.EpisodeState(
        dataset="HM3D-Live", house="points", seed=1,
        graph=models.GraphState(location="west", visited_rooms={"west"},
                                visit_order=["west", "east"]),
        live=models.LiveState(
            floor_index=0, position=[1.25, 0.0, 2.75], rotation=[0.0, 0.0, 0.0, 1.0],
            pose_history=[[1.25, 0.0, 2.75]],
            evidence=models.SurveyEvidence(floor_cells={0: set(range(60))}),
            areas={0: [models.LiveArea(id="west", core=[22], cells=west),
                       models.LiveArea(id="east", core=[27], cells=east)]},
            openings={"east": [models.Frontier(id="east/7", cells=[9, 19, 29],
                                                  gained_m2=1.2)]},
            instances={
                "table": instance("table", "table", "west", [22, 23, 32, 33],
                                  [1.0, 0.0, 1.0], [2.0, 0.75, 2.0]),
                "mug": instance("mug", "mug", "west", [23], [1.65, 0.75, 1.15],
                                [1.85, 0.85, 1.35], supporter="table"),
                "dresser": instance("dresser", "dresser", "west", [40, 41],
                                    [0.0, 0.0, 2.0], [1.0, 1.0, 2.5]),
                "book": instance("book", "book", "west", [41], [0.6, 0.3, 2.1], [0.8, 0.5, 2.3]),
                "chair_a": instance("chair_a", "chair", "east", [27], [3.6, 0.0, 1.1],
                                    [3.9, 0.9, 1.4]),
                "chair_b": instance("chair_b", "chair", "east", [57], [3.6, 0.0, 2.6],
                                    [3.9, 0.9, 2.9]),
            },
        ),
    )
    state.graph.area_names["west"] = models.AreaName(alias="living_room_1", name="living room")
    monkeypatch.setattr(world, "house_index", lambda *_: {
        "live": True, "rooms": {}, "nodes": {}, "edges": [], "live_map_grids": [GRID],
    })
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create("points", state)
    return state


def test_an_opened_episode_records_its_start(house):
    assert house.live.origin == models.EpisodeFrame(position=[1.25, 0.0, 2.75], heading=-math.pi)
    restored = models.EpisodeState.from_json_text(house.to_json_text())
    assert restored.live.origin == house.live.origin



@pytest.mark.parametrize("heading", [0.0, 0.7, math.pi, -2.1])
def test_the_frame_round_trips_and_faces_along_plus_y(heading):
    origin = models.EpisodeFrame(position=[2.0, 0.3, -1.0], heading=heading)
    for x, y in [(0.0, 0.0), (1.5, -2.25), (-3.0, 4.0)]:
        back = points.to_frame(origin, points.to_world(origin, x, y))
        assert back == pytest.approx((x, y))
    ahead = [2.0 + math.sin(heading), 0.3, -1.0 + math.cos(heading)]
    assert points.to_frame(origin, ahead) == pytest.approx((0.0, 1.0))


def test_identity_facing_puts_plus_x_on_world_plus_x():
    origin = models.EpisodeFrame(position=[0.0, 0.0, 0.0], heading=math.pi)
    assert points.to_frame(origin, [1.0, 0.0, 0.0]) == pytest.approx((1.0, 0.0))
    assert points.to_frame(origin, [0.0, 0.0, -1.0]) == pytest.approx((0.0, 1.0))


def test_the_point_grammar_formats_to_a_decimetre_and_parses_back():
    assert points.format_point(2.14, -0.36) == "@(2.1,-0.4)"
    assert points.format_point(-0.04, 0.0) == "@(0.0,0.0)"
    assert points.parse_point("@(3.6,-3.0)") == (3.6, -3.0)
    assert points.parse_point("@ 3, -3") == (3.0, -3.0)
    assert points.parse_point("chair@(3.6,-3.0)") is None
    assert points.parse_point("A2") is None
    assert points.parse_pose("@(1.0,-2.5) facing=90") == (1.0, -2.5, 90.0)


def test_a_things_point_is_its_own_cell_nearest_its_mean(house):
    grid = GRID
    assert points.area_point(grid, points.areas(house)["west"]) == [1.25, 0.0, 1.25]
    assert points.link_point(house, grid, "east", "west") == [2.25, 0.0, 1.25]
    assert points.frontier_point(grid, house.live.openings["east"][0]) == [4.75, 0.0, 0.75]
    assert points.token(house, grid, house.live.instances["dresser"]) == "dresser@(-1.0,0.5)"


def test_targets_resolve_by_kind(house):
    assert points.resolve(house, "@(0.5,1.5)").point == [1.75, 0.0, 1.25]
    assert points.resolve(house, "A0").ref == "A0"
    assert points.resolve(house, "A0@(0.0,1.5)").ref == "A0"
    assert points.resolve(house, "F7").opening == "east/7"
    assert points.resolve(house, "F7@(4.8,0.8)").opening == "east/7"
    assert points.resolve(house, "F7 @ 0.0, 0.0").opening == "east/7"
    assert points.resolve(house, "A1:F7").ref == "F7"
    assert points.resolve(house, "A1:F7").ref == "F7"
    link = points.resolve(house, "A1:A0")
    assert (link.ref, link.area, link.other) == ("A0:A1", "west", "east")
    assert points.resolve(house, "A0:A1@(1.0,1.5)").ref == "A0:A1"
    assert points.resolve(house, "A0:A1 @(0.0,0.0)").kind == "link"
    assert points.resolve(house, "chair").node_id == "chair_b"
    assert points.resolve(house, "chair", bare="category").kind == "category"
    with pytest.raises(a11_status.StatusException):
        points.resolve(house, "F8")
    with pytest.raises(a11_status.StatusException):
        points.resolve(house, "chair@(0.0,0.0)")


@pytest.mark.parametrize("text", ["@(10.0,0.0)", "@(0.0,-5.0)", "@(-0.5,4.0)"])
def test_a_point_outside_the_map_is_refused(house, text):
    with pytest.raises(a11_status.StatusException) as refused:
        points.resolve(house, text)
    assert refused.value.status.code == a11_status.StatusCode.INVALID_ARGUMENT
    assert refused.value.status.message == f"{text} lies outside the map"


def test_a_token_resolves_after_its_point_moved(house):
    quoted = points.resolve(house, "chair@(2.5,1.5)")
    assert (quoted.node_id, quoted.ref) == ("chair_a", "chair@(2.5,1.5)")
    house.live.instances["chair_a"].evidence_cells = {0: [17, 27]}
    moved = points.resolve(house, "chair@(2.5,1.5)")
    assert (moved.node_id, moved.ref) == ("chair_a", "chair@(2.5,2.0)")
    assert points.resolve(house, "chair@(2.5,2.4)").node_id == "chair_a"


def test_a_token_reads_under_its_area_where_the_setting_shows_areas(house):
    house.settings = types.AgentSettings.of("agent-graph")
    chair = points.resolve(house, "A1:chair@(2.5,1.5)")
    assert (chair.node_id, chair.ref) == ("chair_a", "A1:chair@(2.5,1.5)")
    assert points.resolve(house, "chair@(2.5,1.5)").ref == "A1:chair@(2.5,1.5)"
    assert points.resolve(house, "A0:chair@(2.5,1.5)").node_id == "chair_a"

    house.settings = types.AgentSettings(view=types.RoundView(areas=False))
    assert points.resolve(house, "A1:chair@(2.5,1.5)").ref == "chair@(2.5,1.5)"


def test_objects_seen_list_under_their_area_where_the_setting_shows_areas(house):
    house.live.instances["mug"].room = ""
    flat = text_map.object_lines(house)
    assert flat[0].startswith("book@") and len(flat) == 5

    house.settings = types.AgentSettings.of("agent-graph")
    lines = text_map.object_lines(house)
    assert [line for line in lines if not line.startswith("  ")] == [
        'A0 "living room?"', "A1", "no area",
    ]
    assert lines[1].startswith("  book@") and lines[-1].startswith("  mug@")
    assert not any(":" in line for line in lines if line.startswith("  "))


def test_objects_seen_count_the_unnoted_objects_of_a_category_and_list_the_noted(house):
    house.settings = types.AgentSettings.of("agent-graph")
    house.live.instances["chair_c"] = instance(
        "chair_c", "chair", "east", [37], [4.6, 0.0, 1.6], [4.9, 0.9, 1.9],
    )
    house.graph.object_notes["chair_a"] = models.Note(note="ruled out")
    noted = points.noted_token(house, GRID, house.live.instances["chair_a"], within="east")

    assert "  chair x2 " + noted in text_map.object_lines(house)
    house.graph.object_notes["chair_b"] = models.Note(note="ruled out")
    assert any(line.startswith("  chair@") and line.count('"') == 4
               for line in text_map.object_lines(house))


def test_an_object_its_views_named_twice_reads_and_resolves_by_either_name(house):
    dresser = house.live.instances["dresser"]
    dresser.labels = ["chest freezer", "dresser"]

    assert points.token(house, GRID, dresser) == "chest_freezer@(-1.0,0.5)"
    assert points.resolve(house, "dresser@(-1.0,0.5)").node_id == "dresser"
    assert points.resolve(house, "dresser/chest_freezer@(-1.0,0.5)").node_id == "dresser"
    dresser.labels = ["chest freezer", "cabinet", "dresser"]
    house.live.detected = ["dresser"]
    assert points.token(house, GRID, dresser) == "chest_freezer/dresser@(-1.0,0.5)"
    with pytest.raises(a11_status.StatusException):
        points.resolve(house, "cabinet@(-1.0,0.5)")
    with pytest.raises(a11_status.StatusException):
        points.resolve(house, "cabinet")
    assert points.resolve(house, "chest freezer").node_id == "dresser"
    assert all("dresser" not in line for entry in episode_recall.recall(
        house, ["cabinet"], 1.0).entries for line in entry.lines)
    dresser.category = "cabinet"
    assert points.resolve(house, "cabinet@(-1.0,0.5)").node_id == "dresser"


def test_an_object_tasks_goal_class_reads_and_resolves_like_a_detect_word(house):
    dresser = house.live.instances["dresser"]
    dresser.labels = ["chest freezer", "cabinet", "dresser"]
    house.mission = models.Mission(
        instruction="Could you find a cabinet?",
        goal=models.SearchGoal(category="cabinet", targets=[]),
    )

    assert points.token(house, GRID, dresser) == "chest_freezer/cabinet@(-1.0,0.5)"
    assert points.resolve(house, "cabinet").node_id == "dresser"


def test_a_token_reads_the_latest_added_word_its_object_carries(house):
    dresser = house.live.instances["dresser"]
    dresser.labels = ["chest freezer", "dresser", "cabinet"]
    house.live.detected = ["dresser", "cabinet"]

    assert points.token(house, GRID, dresser) == "chest_freezer/cabinet@(-1.0,0.5)"
    assert points.resolve(house, "cabinet").node_id == "dresser"
    with pytest.raises(a11_status.StatusException):
        points.resolve(house, "dresser")


def test_a_task_goal_word_reads_and_resolves_like_a_detect_word(house):
    dresser = house.live.instances["dresser"]
    dresser.labels = ["chest freezer", "cabinet", "dresser"]
    house.live.vocabulary = ["cabinet"]

    assert points.token(house, GRID, dresser) == "chest_freezer/cabinet@(-1.0,0.5)"
    assert points.resolve(house, "cabinet").node_id == "dresser"
    assert [line.split()[0] for line in episode_recall.recall(
        house, ["cabinet"], 1.0).entries[0].lines] == ["A0:chest_freezer/cabinet@(-1.0,0.5)"]


def _answers(state, *answer):
    request = finish_action.FinishRequest(episode_id="points", reason="seen", answer=list(answer))
    return finish_action._concrete_answers(request, state)


def test_finish_resolves_its_answer_as_move_and_reveal_do(house):
    assert _answers(house) == []
    assert _answers(house, "chair@(2.5,1.5)") == ["chair_a"]
    assert _answers(house, "chair") == ["chair_b"]
    assert _answers(house, "A0") == ["A0"]
    assert _answers(house, "@(0.5,1.5)") == ["@(0.5,1.5)"]
    assert steps._resolve_answers(house, ["@(0.5,1.5)"]) == [
        types.NodeRef(kind="unknown", node_id="", room="", label="@(0.5,1.5)"),
    ]
    for wrong, why in (("F7", "cannot answer with 'F7'"), ("lamp", "lamp: no observed object")):
        with pytest.raises(a11_status.StatusException, match=why) as refused:
            _answers(house, wrong)
        assert "graph" not in refused.value.status.message
    with pytest.raises(a11_status.StatusException, match=r"name an object category@\(x,y\), a point"
                       r" @\(x,y\) or an area A<n>, or leave answer empty"):
        _answers(house, "chair", "A0")
    house.settings = types.AgentSettings(targets=["point", "object", "frontier"])
    with pytest.raises(a11_status.StatusException) as refused:
        _answers(house, "A0")
    assert "A<n>" not in refused.value.status.message

def lines(state, entry, radius=1.0):
    return episode_recall.recall(state, [entry], radius).entries[0].lines


def test_recall_reads_each_entry_kind(house):
    assert lines(house, "@(0.5,1.5)", 0.5) == [
        "@(0.5,1.5) A0 radius=0.5m", "frontiers none", "objects mug@(0.5,1.5), table@(0.0,1.5)",
    ]
    assert lines(house, "A0") == [
        'A0@(0.0,1.5) "living room?"',
        " book@(-0.5,0.5)",
        " dresser@(-1.0,0.5)",
        " mug@(0.5,1.5) on table@(0.0,1.5)",
        " table@(0.0,1.5)",
        "frontiers none",
        "links A0:A1@(1.0,1.5)",
    ]
    assert lines(house, "F7") == [
        "F7@(3.5,2.0) A1 stop-look grew it 1.2m²", "objects within 1.0m chair@(2.5,1.5)",
    ]
    assert lines(house, "A1:A0") == [
        "A0:A1@(1.0,1.5)", "A0 side mug@(0.5,1.5), table@(0.0,1.5)", "A1 side none",
    ]
    assert lines(house, "table@(0.0,1.5)") == ["table@(0.0,1.5) A0", " holds mug@(0.5,1.5)"]
    assert lines(house, "book@(-0.5,0.5)") == ["book@(-0.5,0.5) A0", " holds none"]
    assert lines(house, "chair") == ["A1:chair@(2.5,0.0)", "A1:chair@(2.5,1.5)"]
    assert lines(house, "mug") == ["A0:mug@(0.5,1.5) on table@(0.0,1.5)"]
    missing = episode_recall.recall(house, ["sofa"], 1.0).entries[0]
    assert missing.kind == "missing" and "sofa" in missing.lines[0]


async def test_the_recall_action_reads_without_a_step(house):
    session = EpisodeSession("points", model_views=True)
    ports = await session.call_ports("recall", request={"of": ["A1", "chair"], "radius": 0.5})
    assert [entry.kind for entry in ports["recall"].entries] == ["area", "category"]
    assert ports["report"] == ports["recall"].render()
    assert ports["report"].startswith("A1@")
    assert "goal" not in ports["report"]


def _rotated_box(degrees: float, width: int = 200) -> set[int]:
    """Wall cells of a 4 by 3 m box at 4 cm, turned ``degrees`` in the grid."""
    angle = math.radians(degrees)
    cells = set()
    corners = [(-50, -37), (50, -37), (50, 37), (-50, 37)]
    for (x0, z0), (x1, z1) in zip(corners, corners[1:] + corners[:1]):
        for step in range(201):
            x = x0 + (x1 - x0) * step / 200
            z = z0 + (z1 - z0) * step / 200
            col = round(100 + x * math.cos(angle) - z * math.sin(angle))
            row = round(100 + x * math.sin(angle) + z * math.cos(angle))
            cells.add(row * width + col)
    return cells


@pytest.mark.parametrize("facing_deg", [0.0, 40.0, -100.0, 170.0])
def test_the_frame_turns_to_the_wall_axis_nearest_the_start_facing(facing_deg) -> None:
    grid = dict(gw=200, gh=200, min_x=0.0, min_z=0.0, voxel_m=0.04)
    heading = session.wall_heading(grid, _rotated_box(20.0), math.radians(facing_deg))
    turned = math.degrees(heading)
    # The box's walls run at grid angles 20 and 110, headings 70 and -20 and their opposites.
    assert min(abs((turned - axis + 180) % 360 - 180) for axis in (70, -20, -110, 160)) < 1.5
    assert abs((turned - facing_deg + 180) % 360 - 180) <= 45 + 1.5


def test_too_few_walls_leave_the_frame_start_facing() -> None:
    grid = dict(gw=200, gh=200, min_x=0.0, min_z=0.0, voxel_m=0.04)
    assert session.wall_heading(grid, set(range(10)), 0.5) is None


def test_the_frame_turns_only_before_the_first_round() -> None:
    grid = dict(gw=200, gh=200, min_x=0.0, min_z=0.0, voxel_m=0.04)
    state = models.EpisodeState(
        dataset="HM3D-Live",
        house="house",
        seed=1,
        live=models.LiveState(
            floor_index=0, position=[0.0, 0.0, 0.0],
            origin=models.EpisodeFrame(position=[0.0, 0.0, 0.0], heading=0.3),
        ),
        graph=models.GraphState(location=""),
    )
    state.model_tool_call_rounds = 1
    session._align_frame(state, grid, _rotated_box(20.0))
    assert state.live.origin.heading == 0.3 and not state.live.origin.aligned
    state.model_tool_call_rounds = 0
    session._align_frame(state, grid, _rotated_box(20.0))
    assert state.live.origin.aligned
    aligned = state.live.origin.heading
    session._align_frame(state, grid, _rotated_box(35.0))
    assert state.live.origin.heading == aligned


def test_a_point_on_an_object_stays_a_point(house):
    on_chair = points.resolve_offered(house, "@(2.5,1.5)")
    assert (on_chair.kind, on_chair.node_id) == ("point", "")
    assert points.resolve_offered(house, "chair@(2.5,1.5)").node_id == "chair_a"


def test_an_answer_reads_the_names_its_token_shows(house):
    house.live.instances["chair_a"].labels = ["armchair", "chair"]
    grid = points.floor_grid(house)
    shown = points.token(house, grid, house.live.instances["chair_a"])
    assert shown.split(":")[-1].startswith("armchair@")

    answer = steps._resolve_answers(house, ["chair_a"])
    assert [(one.node_id, one.label) for one in answer] == [("chair_a", "armchair")]
    closed = outcomes.FinishOutcome(episode_id="points", answer=answer, next_task="find a bed")
    assert render.finish(closed) == "task closed with armchair; next task: find a bed"

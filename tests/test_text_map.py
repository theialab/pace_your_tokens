"""The three tiers render observed structure in one notation and one link grammar."""

import a11
import pytest
from a11 import status as a11_status

from agent import engine, sim, types
from agent.episode import text_map
from agent.mapping import nav
from agent.records import repository
from agent.sim import world
from agent.episode import points, queries, steps
from agent import state as models
from agent.actions import play_episode
from agent.mapping import open_floor, wire
from agent.records.repository import EpisodeRepository
from agent.episode.session import EpisodeSession
from test_graph_queries import observed
from test_hypotheses import four_frontiers


@pytest.fixture
def two_areas(monkeypatch, tmp_path):
    """A 7 by 5 m floor split into A0 (west) and A1 (east), with one frontier in each."""
    grid = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)
    west = sorted(cell for cell in range(35) if cell % 7 < 4)
    east = sorted(cell for cell in range(35) if cell % 7 >= 4)
    state = models.EpisodeState(
        dataset="HM3D-Live", house="two-areas", seed=1,
        graph=models.GraphState(location="west", visited_rooms={"west"},
                                visit_order=["west", "east"]),
        live=models.LiveState(
            floor_index=0, position=[1.5, 0.0, 2.5], rotation=[0.0, 0.0, 0.0, 1.0],
            evidence=models.SurveyEvidence(floor_cells={0: set(range(35))}),
            areas={0: [
                models.LiveArea(id="west", core=[15], cells=west, position=[1.5, 0.0, 2.5]),
                models.LiveArea(id="east", core=[19], cells=east, position=[5.0, 0.0, 2.5]),
            ]},
            openings={
                "west": [models.Frontier(id="west/1", cells=[0], position=[0.5, 0.0, 0.5],
                                            since_capture=1)],
                "east": [models.Frontier(id="east/1", cells=[34], position=[6.5, 0.0, 4.5],
                                            walked=True)],
            },
        ),
    )
    monkeypatch.setattr(world, "house_index", lambda *_: {
        "live": True, "rooms": {}, "nodes": {}, "edges": [], "live_map_grids": [grid],
    })
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create("two-areas", state)
    return state


def test_a_round_turn_preserves_state(observed):
    state, _, episodes = observed
    state.communication_budget = models.CommunicationBudget()
    episodes.update("query-test", lambda saved: setattr(saved, "communication_budget", state.communication_budget))
    saved = episodes.read("query-test").state
    assert saved.communication_budget == state.communication_budget
    assert saved.live.instances.keys() == state.live.instances.keys()


async def test_compact_recall_is_read_only(four_frontiers):
    before = engine.load_state("reserve-test").revision
    session = EpisodeSession("reserve-test", model_views=True)
    ports = await session.call_ports("recall", request={"of": ["A0"]})
    assert ports["recall"].entries[0].kind == "area"
    after = engine.load_state("reserve-test")
    assert after.revision == before and after.graph.steps == 0
    assert after.graph.log[-1].value == ports["recall"]
    assert after.graph.log[-1].report == ports["report"]


async def test_an_area_recall_lists_its_frontiers(four_frontiers):
    session = EpisodeSession("reserve-test", model_views=True)
    area = await session.call_ports("recall", request={"of": ["A0"]})
    listed = area["recall"].entries[0].lines[-2].removeprefix("frontiers ").split(", ")
    assert [ref.split("@")[0] for ref in listed] == [f"F{number}" for number in range(1, 5)]
    facts = queries.frontier_facts(engine.load_state("reserve-test"))
    assert all(item.width_m > 0 for item in facts.values())


def test_a_frontier_reads_under_its_area(four_frontiers):
    state = four_frontiers
    assert models.split_frontier_ref("A0:F2") == ("A0", 2)
    assert models.split_frontier_ref("A0:fan_2") is None
    assert nav.reference_token("A0:F2: unseen space") == "A0:F2"
    current = nav.resolve_room_edge_ref(state, "A0:F1")
    assert current[1] is not None
    assert any(line.startswith("F1@") for _owner, line in
               text_map.frontier_entries(state, types.RoundView()))


def test_frontier_aims_use_measured_range_and_camera_pan(four_frontiers):
    state = four_frontiers
    state.communication_budget = models.CommunicationBudget()
    targets = open_floor.stationary_targets(state)
    aims = [item for item in targets if item.direction.startswith("aim:")]
    assert aims
    assert all(abs(item.bearing_degrees) <= sim.CAMERA_RIGS[state.live.camera_rig].pan_limit_deg for item in aims)
    assert all(item.direction.startswith("aim:A0:F") for item in aims)
    for target in aims:
        assert engine.look_sweep_degrees(state, target.direction) == target.bearing_degrees
    state.live.look_poses.append([*state.live.position, aims[0].heading, 0.0])
    assert not any(item.direction == aims[0].direction for item in open_floor.stationary_targets(state))
    state.communication_budget.aim_distance_m = 0.5
    assert not any(item.direction.startswith("aim:") for item in open_floor.stationary_targets(state))


def _turn_text(question) -> str:
    return a11.from_chunk(question.content[0])["content"][0]["text"]


def _turn_images(question) -> list[str]:
    return [block["mime_type"] for block in a11.from_chunk(question.content[0])["content"]
            if block.get("type") == "image"]


def test_a_round_turn_carries_the_pose_labels_links_and_map(two_areas):
    def label(saved):
        saved.graph.area_names["west"] = models.AreaName(alias="hall_1", name="hall")
    repository.episodes.update("two-areas", label)
    state = engine.load_state("two-areas")
    state.mission = models.Mission(instruction="find somewhere to sit")

    question, shown = play_episode.round_turn("two-areas", state, types.RoundView())

    hues = engine.load_state("two-areas").live.area_hues[0]
    assert hues["west"] != hues["east"]
    assert _turn_text(question).splitlines() == [
        "@(0.0,0.0) facing=0",
        "A0:A1@(2.0,0.0)",
        'A0 "hall?"',
        "  F1@(-1.0,2.0)",
        "A1",
    ]
    assert shown.areas == ['A0 "hall?"', "A1"]
    assert shown.frontiers == ["F1@(-1.0,2.0)"]
    assert _turn_images(question) == ["image/png"]
    assert question.backend_specific_metadata[play_episode.turn.ROUND] == b"1"
    assert play_episode.turn.TASK not in question.backend_specific_metadata

    again, kept = play_episode.round_turn("two-areas", state, types.RoundView(), shown=shown)
    assert _turn_text(again).splitlines()[1:] == [
        "A0:A1@(2.0,0.0)", 'A0 "hall?"', "  F1@(-1.0,2.0)", "A1", play_episode.MAP_UNCHANGED_LINE,
    ]
    assert _turn_images(again) == []
    assert kept == shown
    state.graph.area_names["east"] = models.AreaName(alias="den_1", name="den")
    grown, _shown = play_episode.round_turn("two-areas", state, types.RoundView(), shown=shown)
    assert _turn_text(grown).splitlines()[2:5] == ['A0 "hall?"', "  F1@(-1.0,2.0)", 'A1 "den?"']
    asked, _shown = play_episode.round_turn(
        "two-areas", state, types.RoundView(), "call finish",
    )
    assert _turn_text(asked).startswith("request: call finish\n\n@(0.0,0.0)")
    assert _turn_text(asked).endswith("\nA0 \"hall?\"\n  F1@(-1.0,2.0)\nA1 \"den?\"")


def test_frontiers_no_area_holds_close_the_list_under_a_no_area_line(monkeypatch):
    monkeypatch.setattr(text_map.points, "areas", lambda _state: ["west"])
    monkeypatch.setattr(text_map, "_by_id", lambda _state, raws: list(raws))
    monkeypatch.setattr(text_map.points, "area_name", lambda _state, _raw: "A0")

    entries = [("west", "F1@(1.0,2.0)"), ("", "F2@(-3.0,0.5)")]

    assert text_map.area_lines(None, entries) == [
        "A0", "  F1@(1.0,2.0)", "no area", "  F2@(-3.0,0.5)",
    ]
    assert text_map.area_lines(None, entries[:1]) == ["A0", "  F1@(1.0,2.0)"]


def test_a_round_turn_matches_nothing_against_the_goal(observed):
    state = engine.load_state("query-test")
    state.mission = models.Mission(instruction="find a chair")
    first, _shown = text_map.round_text(state, types.RoundView())
    state.mission.instruction = "find a quiet reading corner"
    assert text_map.round_text(state, types.RoundView())[0] == first
    assert "chair" not in first and "rev" not in first and "route" not in first


def test_each_preset_chooses_the_parts_of_its_round_turn(two_areas, monkeypatch):
    state = engine.load_state("two-areas")
    plain = types.RoundView(areas=False, frontiers=False)
    view = types.RoundView(areas=False, map=False, frame=True)
    monkeypatch.setattr(play_episode.visual_memory, "latest_frame", lambda *_: b"jpeg")
    monkeypatch.setattr(play_episode.mapshot, "fit_frame", lambda frame: frame)

    mapped, _shown = play_episode.round_turn("two-areas", state, plain)
    framed, _shown = play_episode.round_turn("two-areas", state, view)
    hidden, _shown = play_episode.round_turn("two-areas", state, types.RoundView())

    assert _turn_text(mapped).splitlines() == ["@(0.0,0.0) facing=0"]
    assert _turn_images(mapped) == ["image/png"]
    assert _turn_text(framed).splitlines() == ["@(0.0,0.0) facing=0", "F1@(-1.0,2.0)"]
    assert _turn_images(framed) == ["image/jpeg"]
    assert "\nA0\n  F1@(-1.0,2.0)\nA1" in _turn_text(hidden)


def test_the_opening_turn_opens_the_task_with_the_opening_look(observed):
    state = engine.load_state("query-test")
    state.mission = models.Mission(instruction="find somewhere to sit")
    summary = "rev=1 step=1 here=A0\nnew none"
    question, _shown = play_episode.opening_turn("query-test", state, summary, "brief")
    assert question.id
    assert question.backend_specific_metadata[play_episode.turn.TASK] == b"1"
    assert _turn_text(question).startswith(
        f"{summary}\n\ntask: find somewhere to sit\n\nbriefing: brief\n\n@"
    )

    bare, _shown = play_episode.opening_turn("query-test", state)
    assert _turn_text(bare).startswith("task: find somewhere to sit\n\n@")


def test_a_task_opening_names_the_words_the_detector_already_searches_for(observed):
    state = engine.load_state("query-test")
    state.mission = models.Mission(instruction="find the fridge")

    assert "detector words added" not in text_map.detect_text(state)
    state.live.vocabulary = ["fridge", "chest freezer"]
    text = text_map.detect_text(state, briefing="searched the kitchen")
    assert "\n\ndetector words added: fridge, chest freezer\n\nrequest: " in text
    assert text.index("briefing: ") < text.index("detector words added")


def test_text_accounting_excludes_encoded_image_bytes():
    from_payload = play_episode._turn_text("graph evidence")
    before = play_episode.turn.text_estimate(from_payload)
    value = a11.from_chunk(from_payload.content[0])
    value["content"].append({"type": "image", "data": "x" * 100000})
    from_payload.content = [a11.to_chunk(value)]
    assert play_episode.turn.text_estimate(from_payload) < before + 100


def test_an_object_reads_as_its_category_and_placement(observed):
    state = engine.load_state("query-test")
    assert nav.resolve_object_handle(state, "chair@90/3.0") == "A0/chair_1"
    assert nav.resolve_object_handle(state, "chair@0/3.0") == "A0/chair_2"
    assert nav.resolve_object_handle(state, "chair @80/2.5") == "A0/chair_1"
    assert nav.resolve_object_handle(state, "chair") in {"A0/chair_1", "A0/chair_2"}
    assert nav.resolve_object_handle(state, "A0") == "A0"
    assert engine.path("query-test", "chair@90/3.0").target == "A0/chair_1"
    with pytest.raises(a11_status.StatusException, match="no observed sofa"):
        nav.resolve_object_handle(state, "sofa@10/1.0")
    with pytest.raises(a11_status.StatusException, match="no known area"):
        nav.resolve_object_handle(state, "~chair@90/3.0")


def test_a_placement_with_its_revision_names_a_fixed_point(observed):
    def moved(saved):
        saved.graph.spend("look", "looked", pose=list(saved.live.position))
        saved.live.position = [saved.live.position[0] + 3.0, *saved.live.position[1:]]
    repository.episodes.update("query-test", moved)
    state = engine.load_state("query-test")
    revision = state.graph.log[-1].revision
    assert nav.resolve_object_handle(state, f"chair@90/3.0 rev={revision}") == "A0/chair_1"
    assert nav.resolve_object_handle(state, f"chair@90/3.0 rev={revision + 5}") == "A0/chair_1"
    with pytest.raises(a11_status.StatusException, match="no recorded body pose at rev=0"):
        nav.resolve_object_handle(state, "chair@90/3.0 rev=0")


def test_a_frontier_line_reads_its_id_and_point(two_areas):
    state = engine.load_state("two-areas")
    assert text_map.frontier_entries(state, types.RoundView()) == [("west", "F1@(-1.0,2.0)")]
    text, _shown = text_map.round_text(state, types.RoundView(areas=False))
    assert text.splitlines()[1:] == ["F1@(-1.0,2.0)"]
    text, _shown = text_map.round_text(state, types.RoundView())
    assert text.splitlines()[2:] == ["A0", "  F1@(-1.0,2.0)", "A1"]


def test_an_area_prints_the_share_searched_for_each_word(two_areas):
    def add_words(saved):
        saved.live.vocabulary = ["kettle", "toy car"]
        saved.live.evidence.vocabulary_cells = {0: {
            **{cell: 2 for cell in range(35) if cell % 7 < 4},
            **{cell: 1 for cell in range(35) if cell % 7 >= 4 and cell // 7 < 4},
        }}
    repository.episodes.update("two-areas", add_words)
    state = engine.load_state("two-areas")

    # A1 was searched for kettle over 12 of its 15 cells, and for toy car over none; A0 over
    # all of its cells for both, so it prints neither.
    view = state.view()
    assert view.room("A0").unsearched == {}
    assert view.room("A1").unsearched == {"kettle": 80, "toy car": 0}


def test_a_fixed_detector_class_is_no_vocabulary_addition(two_areas):
    repository.episodes.update("two-areas", lambda saved: setattr(saved.live, "perception", "detector"))

    repository.episodes.update(
        "two-areas",
        lambda saved: steps.add_vocabulary(
            saved, ["book", "flower_pot", "Flower pot", "potted_plant"],
        ),
        revise=False,
    )

    assert engine.load_state("two-areas").live.vocabulary == ["flower pot"]


def test_compact_area_ids_resolve_and_show_guessed_names(observed):
    before = len(engine.load_state("query-test").graph.log)
    assert engine.note("query-test", {"A0": "hallway"}, "observed layout") == [
        'A0 "hallway?"',
    ]
    state = engine.load_state("query-test")
    assert len(state.graph.log) == before and state.graph.steps == 0
    assert state.graph.area_names["raw"].reason == "observed layout"
    assert nav.resolve_room_display_id(state, "A0") == "raw"
    assert nav.resolve_room_display_id(state, "hallway_1") is None
    assert nav.resolve_object_handle(state, "A0:F1") == "A0:F1"
    assert engine.path("query-test", "A0").target == "A0"
    assert wire.live_graph(state).nodes[0].label == "A0"
    targets = open_floor.stationary_targets(state)
    for target in targets:
        if target.direction.startswith("aim:"):
            assert engine.look_sweep_degrees(state, target.direction) == target.bearing_degrees


def test_a_read_snapshot_projects_the_view_from_the_record(observed):
    state = engine.load_state("query-test")
    assert repository.episodes.read("query-test").view == state.view()


def test_a_category_with_other_characters_reads_as_one_word(observed):
    def renamed(saved):
        saved.live.instances["a"].category = "door/window"
        saved.live.instances["a"].label = "door/window_1"
    repository.episodes.update("query-test", renamed)
    state = engine.load_state("query-test")
    assert nav.resolve_object_handle(state, "door_window@90/3.0").endswith("/door/window_1")


def test_a_placement_with_no_category_names_a_spot_on_the_floor(observed):
    state = engine.load_state("query-test")
    point = nav.resolve_object_handle(state, "@90/2.0")
    assert point == "point@3.50,1.50"
    route = engine.path("query-test", "@90/2.0")
    assert route.status == "reachable" and route.target == point

    def moved(saved):
        saved.graph.spend("look", "looked", pose=list(saved.live.position))
        saved.live.position = [saved.live.position[0] + 1.0, *saved.live.position[1:]]
    repository.episodes.update("query-test", moved)
    state = engine.load_state("query-test")
    revision = state.graph.log[-1].revision
    assert nav.resolve_object_handle(state, f"@90/2.0 rev={revision}") == point


# ── Presets ───────────────────────────────────────────────


def _settle(episode_id: str, settings: types.AgentSettings) -> models.EpisodeState:
    """Record ``settings`` on an episode on detector perception, and read it back."""
    repository.episodes.update(
        episode_id, lambda saved: setattr(saved.live, "perception", "detector"),
    )
    engine.set_settings(episode_id, settings)
    return engine.load_state(episode_id)


def test_agent_graph_offers_each_verb_as_its_own_tool(two_areas):
    offered = ["detect", "recall", "path", "move", "reveal", "finish", "note"]
    settings = types.AgentSettings.of("agent-graph")
    _settle("two-areas", settings)
    session = EpisodeSession("two-areas", model_views=True)
    assert session.offered == offered
    assert sorted(definition["name"] for definition in session.tool_definitions()) == sorted(
        offered,
    )
    state = engine.load_state("two-areas")
    assert state.settings == types.AgentSettings.of("agent-graph")
    assert models.EpisodeState.from_json_text(state.to_json_text()).settings == state.settings
    prompt = play_episode.system_instructions(state)
    assert "`recall`" in prompt and "`reveal`" in prompt and "notes" in prompt
    fields = {
        definition["name"]: set(definition["input_schema"]["properties"])
        for definition in session.tool_definitions()
    }
    assert "notes" not in fields["move"] and "notes" not in fields["finish"]
    assert "## Semantic map" in prompt and "## Camera frame" not in prompt


async def test_move_and_reveal_refuse_a_target_kind_the_setting_withholds(two_areas):
    partial = types.AgentSettings().model_copy(update={"targets": ["point", "object", "frontier"]})
    state = _settle("two-areas", partial)
    assert points.resolve_offered(state, "F1").kind == "frontier"
    for text, kind in (("A1", "an area A<n>"), ("A0:A1", "a link A1:A2")):
        with pytest.raises(a11_status.StatusException) as refused:
            points.resolve_offered(state, text)
        assert refused.value.status.code == a11.StatusCode.INVALID_ARGUMENT
        assert refused.value.status.message == (
            f"{text} names {kind}; agent-graph takes a point @(x,y), an object, a frontier F<n>"
        )

    session = EpisodeSession("two-areas", model_views=True)
    with pytest.raises(a11_status.StatusException, match="A1 names an area"):
        await session.call("move", request={"to": "A1", "reason": "enter the east area"})
    assert engine.load_state("two-areas").graph.log[-1].refused
    ports = await session.call_ports("reveal", request={"targets": ["A1"], "reason": "see it"})
    assert ports["result"].frames[0].missing.startswith("A1 names an area A<n>; agent-graph takes")

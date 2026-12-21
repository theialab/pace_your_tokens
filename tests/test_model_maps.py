"""Read the maps and prose recorded model turns sent, and the marks and frames beside them."""

from types import SimpleNamespace

import a11
from a11 import status as a11_status
import pytest
from a11.sdk import llm

from agent import actions, types
from agent.episode import session
from agent.actions import play_episode, play_episode_schema, turn
from agent.actions.dashboard import get_model_maps
from agent.episode import queries
from agent.state import KnownNode, LiveState, NavigationProgress, NavStateDoc, RoomView
from agent.mapping import visual_memory, mapshot, wire


def test_model_map_store_keeps_the_exact_sent_bytes(tmp_path) -> None:
    visual_memory.keep_model_map(tmp_path, 2, "look", b"EXACT PNG")

    assert visual_memory.model_maps(tmp_path) == [(2, "look", b"EXACT PNG")]


def test_model_tools_send_only_the_concise_result() -> None:
    regular = actions.build_episode_registry().get_schema("move")
    topdown = actions.build_episode_registry(topdown=True).get_schema("move")

    assert regular.outputs["view"].type.endswith("NavStateDoc")
    assert regular.output_to_json_field == {"report": "$"}
    assert topdown.outputs["view"].type.endswith("NavStateDoc")
    assert topdown.output_to_json_field == {"report": "$"}


@pytest.fixture
def report_view() -> NavStateDoc:
    return NavStateDoc(
        dataset="HM3D-Live", house="house", location="area_0",
        rooms=[RoomView(
            display_id="area_0", label="unknown area", unknown_remaining=True,
            nodes=[KnownNode(label=f"chair_{i}", depth=1) for i in range(30)],
        )],
    )


def test_model_view_keeps_route_and_pending_observation(report_view):
    report_view.progress = NavigationProgress(
        action="look", destination="area_4/2", status="survey_gap",
        remaining_metres=7.5, observation_required=True,
    )
    text = report_view.render(for_model=True)
    assert "destination: area_4/2 (survey_gap), 7.5 m remaining at last walk" in text
    assert "Look left, right, up, or down before moving again." in text
    assert "## progress" not in text
    report_view.progress.status = "destination_unavailable"
    report_view.progress.remaining_metres = None
    assert "destination_unavailable" in report_view.render(for_model=True)
    assert "remaining" not in report_view.render(for_model=True)


def test_model_view_keeps_a_blocked_relative_move(report_view):
    report_view.progress = NavigationProgress(
        action="move_forward", destination=None, status="blocked",
    )
    text = report_view.render(for_model=True)
    assert "Movement stopped: blocked." in text
    assert "destination:" not in text
    assert "## progress" not in text


@pytest.mark.parametrize("existing", [False, True])
def test_a_session_opens_or_adopts_its_episode(monkeypatch, existing):
    monkeypatch.setattr(play_episode, "EpisodeStore", lambda: None)
    monkeypatch.setattr(session, "EpisodeSession", lambda episode_id, **_: SimpleNamespace(
        episode_id=episode_id,
    ))
    monkeypatch.setattr(play_episode.engine, "set_round_limit", lambda *_: None)
    monkeypatch.setattr(play_episode.engine, "set_settings", lambda *_: None)
    monkeypatch.setattr(play_episode.engine, "load_state", lambda _episode_id: SimpleNamespace(
        live=SimpleNamespace(perception="detector"),
    ))
    monkeypatch.setattr(play_episode.engine, "open_episode", lambda *_: SimpleNamespace(
        episode_id="episode",
    ))
    request = play_episode_schema.PlayRequest(episode_id="episode" if existing else None)
    house = types.NewEpisode(dataset="HM3D-Live", house="h", perception="detector")
    assert play_episode._session_for(request, house, types.AgentSettings()).episode_id == "episode"


def test_compact_graph_lists_unknown_parents_at_room_level():
    room = RoomView(
        display_id="area_0", label="kitchen?", unknown_remaining=True,
        nodes=[
            KnownNode(label="lamp", depth=2),
            KnownNode(label="table", depth=1, children=[
                KnownNode(label="cup", depth=2, unknown_children=True),
                KnownNode(label="spoon", depth=3, children=[
                    KnownNode(label="label,with:delimiters", depth=4),
                ]),
            ]),
            KnownNode(label="chair_0", depth=1),
            KnownNode(label="chair_1", depth=1),
            KnownNode(label="contains", depth=1, children=[KnownNode(label="tray", depth=2)]),
        ],
    )
    before = room.model_dump()
    text = room.render_model()
    assert text.splitlines()[1] == "lamp, table, spoon, chair_0, chair_1, contains"
    assert room.model_dump() == before
    assert "table: cup\n" in text
    assert "unplaced:" not in text
    assert 'spoon: "label,with:delimiters"' in text
    assert "contains: tray" in text
    assert text.count("observation: open") == 1
    assert "???" not in text
    room.concluded_early = True
    assert "explored: yes" in room.render_model()
    assert "observation: open" in room.render_model()


def test_saved_graph_renders_quoted_labels_at_their_depth():
    room = RoomView(
        display_id="area_0", label="kitchen?", unknown_remaining=True,
        nodes=[
            KnownNode(label="lamp", depth=3),
            KnownNode(label='table: "large"', depth=1, children=[
                KnownNode(label="cup, plate", depth=2),
                KnownNode(label="spoon", depth=4),
            ]),
        ],
    )
    view = NavStateDoc(
        dataset="example", house="house", location="area_0", rooms=[room],
        progress=NavigationProgress(action="look", new_instances=3),
    )
    text = view.render()
    assert "\n".join(room.render()) in text
    assert "            lamp" in text
    assert room.nodes[0].depth == 3


def test_graph_play_refuses_a_house_off_detector_perception():
    request = play_episode_schema.PlayRequest()
    house = types.NewEpisode(dataset="HM3D-Live", house="h")
    with pytest.raises(a11_status.StatusException) as refused:
        play_episode._session_for(request, house, types.AgentSettings())
    assert refused.value.status.code.name == "FAILED_PRECONDITION"
    with pytest.raises(a11_status.StatusException) as refused:
        play_episode._session_for(request, house, types.AgentSettings.of("agent-unpaced"))
    assert refused.value.status.code.name == "FAILED_PRECONDITION"


def _user(blocks: list[dict], key: str | None = None) -> llm.Interaction:
    interaction = llm.Interaction(
        role=llm.Role.USER, content=[a11.to_chunk({"role": "user", "content": blocks})],
    )
    return interaction if key is None else turn.tagged(interaction, key)


def _image(media_type: str, data: str = "UE5H") -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}}


def test_a_round_turn_map_pairs_with_its_round_text() -> None:
    interactions = [
        _user([{"type": "text", "text": "@(0.0,0.0) facing=0"}, _image("image/png")], turn.ROUND),
        _user([{"type": "text", "text": "goal picture"}, _image("image/jpeg")]),
        _user([{"type": "text", "text": "@(1.0,2.0) facing=90"}, _image("image/png")], turn.ROUND),
    ]

    pairs = get_model_maps._model_maps(
        interactions, [(0, "round", b"FIRST"), (3, "round", b"SECOND")],
    )

    assert [(prompt.action, prompt.step, prompt.prompt) for prompt, _ in pairs] == [
        ("round", 0, "@(0.0,0.0) facing=0"), ("round", 3, "@(1.0,2.0) facing=90"),
    ]
    assert [chunk.data for _, chunk in pairs] == [b"FIRST", b"SECOND"]


def test_marks_name_summary_request_task_note_summary_task_and_round_turns() -> None:
    text = [{"type": "text", "text": "x"}]
    task_turn = turn.tagged(_user(text, turn.ROUND), turn.TASK)
    later, plain = _user(text, turn.ROUND), _user(text)
    request, summary = turn.summary_request(), turn.summary_turn("searched A0", 1)
    note = turn.task_note_request()

    assert turn.marks([task_turn, later, request, summary, plain, note]) == {
        task_turn.id: "task", later.id: "round", request.id: "compaction", summary.id: "summary",
        note.id: "task_note",
    }


def test_result_images_read_the_frames_one_call_returned() -> None:
    carrier = _user([
        {"type": "tool_result", "tool_use_id": "other", "content": [
            _image("image/jpeg", "T1RIRVI="),
        ]},
        {"type": "tool_result", "tool_use_id": "call", "content": [
            {"type": "text", "text": "F1: frame @(1.0,2.0) facing=90"},
            _image("image/jpeg", "RklSU1Q="),
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,U0VDT05E"}},
        ]},
    ])
    carrier.action_outputs = {"call": [], "other": []}

    assert turn.result_images([carrier], "call") == [
        ("image/jpeg", b"FIRST"), ("image/png", b"SECOND"),
    ]
    assert turn.result_images([carrier], "missing") == []


def test_the_dashboard_survey_colours_areas_with_the_model_map_hues() -> None:
    live = LiveState(area_hues={0: {"area_1": "blue"}, 1: {"area_7": "teal", "area_8": "gone"}})
    rgb = dict(mapshot.AREA_HUES)

    assert wire.area_colours(live) == {
        "area_1": "#" + bytes(rgb["blue"]).hex(), "area_7": "#" + bytes(rgb["teal"]).hex(),
    }
    assert wire.LiveSurvey.model_fields["frontier_colour"].default == "#e10096"

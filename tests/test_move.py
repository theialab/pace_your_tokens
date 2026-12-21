"""`move`: walk to a target of the shared set, turn as asked, and report in the `@(x,y)` grammar."""

import pytest
from a11 import status as a11_status

from agent import engine, types
from agent.records import repository
from agent.actions.skills import move as move_action
from agent.episode import outcomes, points, results
from agent.episode.session import EpisodeSession
from agent.state import GraphState, NavigationProgress
from test_reveal import EPISODE, detected  # noqa: F401 -- the fixture


@pytest.fixture
def driven(detected, monkeypatch):  # noqa: F811 -- the imported fixture
    """Record each walk and look a move asks for, taking no capture."""
    calls: list[tuple] = []

    async def walk(_action, episode_id, to, reason, target=None):
        calls.append(("walk", to, target.kind))
        return outcomes.WalkOutcome(
            from_room="A0", to_room="A0", stopped_by="arrived", metres=3.24,
        ), None, engine.load_state(episode_id).live.captures

    monkeypatch.setattr(move_action, "_walk_live", walk)
    monkeypatch.setattr(move_action.queries, "faced", lambda *_: False)
    monkeypatch.setattr(engine, "fan_look", lambda _episode, _reason, cost=1: calls.append(
        ("fan", cost)))
    monkeypatch.setattr(engine, "look_toward", lambda _episode, face, _reason, cost=1: (
        calls.append(("turn", face, cost))))
    monkeypatch.setattr(engine, "face_look", lambda _episode, point, ref, _reason, cost=1: (
        calls.append(("face", ref, [round(value, 2) for value in point], cost))))
    return calls


@pytest.mark.parametrize(("to", "routed", "kind"), [
    ("F1", "A0:F1", "frontier"),
    ("A1", "A1", "area"),
    ("A0:A1", "A0:A1", "link"),
    ("@(1.0,-2.0)", "point@", "point"),
])
async def test_a_move_walks_to_each_target_kind_and_sweeps_there(driven, to, routed, kind) -> None:
    ports = await EpisodeSession(EPISODE).call_ports("move", request={"to": to, "reason": "go"})

    assert driven[0][0] == "walk" and driven[0][1].startswith(routed) and driven[0][2] == kind
    assert driven[1:] == [("fan", 0)]
    head = ports["report"].splitlines()[0]
    assert head.startswith(f"move {ports['result'].to} arrived walked=3.2m @")
    assert ports["result"].walked_m == 3.24


async def test_a_move_to_an_object_turns_to_face_it(driven) -> None:
    state = engine.load_state(EPISODE)
    chair = points.resolve(state, "chair")

    ports = await EpisodeSession(EPISODE).call_ports(
        "move", request={"to": chair.ref, "reason": "approach"},
    )

    assert driven[0] == ("walk", "A0/chair_1", "object")
    assert driven[1] == ("face", chair.ref, [round(value, 2) for value in chair.point], 0)
    assert ports["result"].to == chair.ref
    assert ports["report"].splitlines()[-1].startswith(f"Body 0.5 m from {chair.ref}")
    assert "finish applies" not in ports["report"]


@pytest.mark.parametrize(("request_", "looked"), [
    ({"face": "left"}, ("turn", "left", 1)),
    ({"face": "around"}, ("turn", "around", 1)),
    ({}, ("fan", 1)),
    ({"to": "F1", "face": "right"}, ("turn", "right", 0)),
])
async def test_a_move_turns_as_its_face_says(driven, request_, looked) -> None:
    ports = await EpisodeSession(EPISODE).call_ports("move", request={**request_, "reason": "r"})

    assert driven[-1] == looked
    assert ports["result"].status == ("arrived" if "to" in request_ else "")


async def test_a_turn_that_captures_nothing_still_records_the_call(driven) -> None:
    before = len(engine.load_state(EPISODE).graph.log)

    ports = await EpisodeSession(EPISODE).call_ports(
        "move", request={"face": "left", "reason": "r"},
    )

    log = engine.load_state(EPISODE).graph.log
    assert len(log) == before + 1
    assert log[-1].action == "move" and log[-1].steps == 0
    assert log[-1].report == ports["report"] and log[-1].value == ports["result"]


async def test_a_move_faces_a_target_from_where_the_body_stands(driven) -> None:
    state = engine.load_state(EPISODE)
    area = points.resolve(state, "A1")

    ports = await EpisodeSession(EPISODE).call_ports(
        "move", request={"face": "A1", "reason": "look into the other area"},
    )

    assert driven == [("face", "A1", [round(value, 2) for value in area.point], 1)]
    assert ports["report"].splitlines()[0].startswith("move face=A1 @(0.0,0.0) facing=")


async def test_a_move_to_nothing_known_is_refused_and_logged(driven) -> None:
    with pytest.raises(a11_status.StatusException):
        await EpisodeSession(EPISODE).call_ports("move", request={"to": "F7", "reason": "r"})

    assert driven == []
    assert engine.load_state(EPISODE).graph.log[-1].refused == "F7 names no open frontier"


def test_a_move_reads_as_the_plan_writes_it() -> None:
    value = types.MoveResult(
        to="F1", status="arrived", walked_m=3.24, point="@(3.0,-2.1)", facing=-20,
        new=["bed@(1.0,0.5)", "chair@(3.6,-3.0)", "table@(4.1,-2.6)"],
        stop=["chair@(3.6,-3.0)", "table@(4.1,-2.6)", "sofa@(2.0,-3.5)"],
    )

    assert results.move(value) == (
        "move F1 arrived walked=3.2m @(3.0,-2.1) facing=-20\n"
        "new bed@(1.0,0.5)\n"
        "stop +chair@(3.6,-3.0), +table@(4.1,-2.6), sofa@(2.0,-3.5)"
    )
    assert results.move(types.MoveResult(face="left", point="@(0.0,0.0)", facing=90)) == (
        "move face=left @(0.0,0.0) facing=90\nnew none\nstop none"
    )


def test_new_and_stop_list_object_tokens_nearest_first(detected) -> None:  # noqa: F811
    after = engine.load_state(EPISODE)
    before = after.model_copy(deep=True)
    del before.live.instances["b"]
    grid = points.floor_grid(after)
    near, far = (points.token(after, grid, after.live.instances[key]) for key in ("a", "b"))

    assert results.objects_new(before, after) == [far]
    assert results.objects_seen(after, {3}) == [near, far]
    assert results.objects_seen(after, {2}) == [near]
    assert results.stop_captures(after, 2) == {3, 4}
    assert results.stop_captures(after, 4) == {4}
    assert "@" in near and " " not in near and "~" not in near


def test_points_read_facing_against_the_episode_frame(detected) -> None:  # noqa: F811
    state = engine.load_state(EPISODE)
    start = points.frame(state).heading

    assert points.facing(state, start) == 0
    assert points.body_facing(state) == 0
    assert points.facing(state, start - 1.5707963) == 90
    assert points.facing(state, start + 1.5707963) == -90
    assert points.parse_pose("@(1.0,-2.5) facing=-45") == (1.0, -2.5, -45.0)
    assert points.parse_pose("@(1.0,-2.5)") is None


def test_a_path_line_reads_metres_links_and_unsurveyed_floor() -> None:
    route = types.FloorRoute(
        revision=0, source="here", target="A0:F1", floor_index=0, status="reachable",
        distance_m=4.26, unseen_m=1.13, through=["A0", "A2", types.UNSEEN_FLOOR, "A5"],
    )
    line = types.RouteLine(target="F1", route=route, links=results.links_crossed(route.through))

    assert results.route(line) == "F1 route=4.3m links=A0:A2,A2:A5 unsurveyed=1.1m"
    blocked = route.model_copy(update={"status": "no_known_path", "distance_m": None})
    assert results.route(line.model_copy(update={"route": blocked})) == "F1 route=none"
    assert "steps" not in results.route(line) and "actions" not in results.route(line)



def test_a_move_keeps_its_value_on_the_record_it_wrote_last(detected) -> None:  # noqa: F811
    def walked(saved):
        saved.graph.spend("walk", "walked", capture=saved.live.captures)
    repository.episodes.update(EPISODE, walked)
    start = len(engine.load_state(EPISODE).graph.log) - 1
    value = types.MoveResult(to="F1", status="arrived", walked_m=3.2, point="@(3.0,-2.1)",
                             facing=-20, new=["chair@(3.6,-3.0)"])

    engine.record_report(EPISODE, start, results.move(value), value)

    reloaded = engine.load_state(EPISODE).graph.log[-1]
    assert reloaded.value == value and reloaded.report == results.move(value)
    assert type(reloaded.value) is types.MoveResult


def test_a_call_that_wrote_no_record_keeps_its_reason_on_the_zero_step_one(detected) -> None:  # noqa: F811
    start = len(engine.load_state(EPISODE).graph.log)
    with engine.call(EPISODE, "move"):
        engine.record_report(EPISODE, start, "here, 0 new", None, "face the window wall")

    written = engine.load_state(EPISODE).graph.log[-1]
    assert (written.action, written.steps, written.because) == ("move", 0, "face the window wall")


async def test_a_move_that_walks_and_turns_writes_one_record(detected, monkeypatch) -> None:  # noqa: F811
    """The walk and the closing sweep fold into the call's one `move` record."""
    def spend(episode_id, verb, steps, captures, poses, seen, progress):
        def change(saved):
            saved.live.captures += captures
            saved.live.pose_history.extend(poses)
            saved.live.position = list(poses[-1]) if poses else saved.live.position
            saved.graph.spend(
                verb, f"{verb} line", steps=steps, path=["other"] if poses else [],
                pose=list(saved.live.position),
                heading=0.5, capture=saved.live.captures, in_view=seen,
                trail=len(saved.live.pose_history), progress=progress,
            )
        repository.episodes.update(episode_id, change)

    async def walk(_action, episode_id, to, reason, target=None):
        spend(episode_id, "walk", 1, 2, [[2.5, 0.0, 1.5], [3.5, 0.0, 1.5]], ["a"],
              NavigationProgress(action="walk", destination=to, status="arrived",
                                 new_surveyed_cells=5))
        return outcomes.WalkOutcome(
            from_room="A0", to_room="A0", stopped_by="arrived", metres=2.0,
        ), None, engine.load_state(episode_id).live.captures

    def fan(episode_id, _reason, cost=1):
        spend(episode_id, "look", cost, 3, [], ["b"],
              NavigationProgress(action="look", new_instances=2, new_surveyed_cells=4))

    monkeypatch.setattr(move_action, "_walk_live", walk)
    monkeypatch.setattr(engine, "fan_look", fan)
    before = engine.load_state(EPISODE)

    ports = await EpisodeSession(EPISODE).call_ports("move", request={"to": "F1", "reason": "go"})

    after = engine.load_state(EPISODE)
    assert len(after.graph.log) == len(before.graph.log) + 1
    record = after.graph.log[-1]
    assert record.action == "move" and record.result == "walk line; look line"
    assert record.steps == 1 and after.graph.steps == before.graph.steps + 1
    assert record.capture == after.live.captures == before.live.captures + 5
    assert record.trail == len(after.live.pose_history) and record.pose == [3.5, 0.0, 1.5]
    assert record.path == ["other"] and record.in_view == ["a", "b"]
    assert record.in_view_now == ["b"]
    assert record.progress.action == "walk" and record.progress.status == "arrived"
    assert (record.progress.new_instances, record.progress.new_surveyed_cells) == (2, 9)
    assert record.report == ports["report"] and record.value == ports["result"]
    assert after.graph.call is None


def test_a_refusal_within_a_call_is_its_record_once() -> None:
    """A refused verb opening a call is the call's record; one after the record stands is not."""
    graph = GraphState(location="raw")
    with graph.calling("move"):
        graph.refuse("look", "turned away")
        graph.refuse("look", "turned away again")
    with graph.calling("move"):
        graph.spend("walk", "walked", capture=3)
        graph.refuse("look", "turned away")
    graph.spend("look", "looked")

    assert [(entry.action, entry.refused) for entry in graph.log] == [
        ("move", "turned away"), ("move", ""), ("look", ""),
    ]
    assert graph.call is None and graph.steps == 2


def test_a_repeated_view_names_the_reveal_of_its_pose_where_reveal_is_offered() -> None:
    pose = "@(-5.0,1.6) facing=-95"

    assert results.view_repeated(pose, True) == (
        "the view @(-5.0,1.6) facing=-95 was already captured; reveal @(-5.0,1.6) facing=-95"
        " shows its frame, or choose another target or face"
    )
    assert "reveal" not in results.view_repeated(pose, False)


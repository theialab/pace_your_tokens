"""agent-graph `reveal`: the player sees the archived frame that shows each target best."""

import io
import math

import a11
import numpy as np
import pytest
from a11.sdk import llm
from a11.sdk.llm_tools import runner
from PIL import Image

from agent import benchmarks, engine, types
from agent.records import repository
from agent.sim import world
from agent import state as models
from agent.actions.skills import reveal
from agent.episode import moves, points, results
from agent.mapping import visual_memory, projection
from agent.records.repository import EpisodeRepository
from agent.episode.session import EpisodeSession
from agent.sim import walker

EPISODE = "reveal-test"



@pytest.fixture
def detected(monkeypatch, tmp_path):
    """A body at (1.5, 1.5) on detector perception, a chair beside it, one far off, a wall, two
    areas joined across row 2/3, and a frontier at cell 6."""
    grid = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)
    cells = set(range(35))
    state = models.EpisodeState(
        dataset="HM3D-Live", house="reveal-test", seed=1,
        graph=models.GraphState(
            location="raw", visited_rooms={"raw", "other"}, visit_order=["raw", "other"],
            traversed_edges={("raw", "other")},
        ),
        live=models.LiveState(
            floor_index=0, position=[1.5, 0.0, 1.5], rotation=[0.0, 0.0, 0.0, 1.0],
            perception="detector", reveal=True, captures=4,
            evidence=models.SurveyEvidence(floor_cells={0: cells}),
            instances={
                "a": models.LiveInstance(node_id="a", category="chair", room="raw", pixels=1,
                                         position=[2.0, 0.0, 1.5], seen_captures=[2, 3],
                                         evidence_cells={0: [9]}),
                "b": models.LiveInstance(node_id="b", category="chair", room="other", pixels=1,
                                         position=[1.5, 0.0, 4.5], seen_captures=[3],
                                         evidence_cells={0: [29]}),
                "w": models.LiveInstance(node_id="w", category="wall", room="raw", pixels=1,
                                         surface_kind="wall", position=[2.5, 0.0, 1.5]),
            },
            revealed_ids={"raw": ["a", "w"], "other": ["b"]},
            areas={0: [
                models.LiveArea(id="raw", core=[8], cells=list(range(21)),
                                position=[3.5, 0.0, 1.5]),
                models.LiveArea(id="other", core=[28], cells=list(range(21, 35)),
                                position=[3.5, 0.0, 4.0]),
            ]},
            openings={"raw": [models.Frontier(
                id="raw/1", cells=[6], position=[6.5, 0.0, 0.5], floor_index=0,
            )]},
        ),
    )
    monkeypatch.setattr(world, "house_index", lambda *_: {
        "live": True, "rooms": {}, "nodes": {}, "edges": [], "live_map_grids": [grid],
    })
    episodes = EpisodeRepository(tmp_path)
    monkeypatch.setattr(repository, "episodes", episodes)
    monkeypatch.setattr(models, "EPISODES_DIR", tmp_path)
    monkeypatch.setattr(world, "EPISODES_DIR", tmp_path)
    episodes.create(EPISODE, state)
    return state


def _rotation(heading: float) -> list[list[float]]:
    """A level world-from-camera rotation looking along world ``heading``."""
    return [
        [-math.cos(heading), 0.0, -math.sin(heading)],
        [0.0, 1.0, 0.0],
        [math.sin(heading), 0.0, -math.cos(heading)],
    ]


def _toward(eye: list[float], point: list[float]) -> float:
    return math.atan2(point[0] - eye[0], point[2] - eye[2])


def _view(eye: list[float], heading: float, boxes: dict | None = None) -> visual_memory.CaptureView:
    return visual_memory.CaptureView(
        eye=eye, rotation=_rotation(heading), hfov_deg=79.0, boxes=boxes or {},
    )


def _visual_memory(monkeypatch, views: dict, deltas: dict | None = None) -> list[int]:
    """Serve ``views`` and ``deltas`` by capture, and a 1024 x 768 frame for each; return the
    captures whose frames were read, in order."""
    buffer = io.BytesIO()
    Image.new("RGB", (1024, 768)).save(buffer, format="JPEG")
    read: list[int] = []
    monkeypatch.setattr(visual_memory, "view", lambda _where, sequence: views.get(sequence))
    monkeypatch.setattr(visual_memory, "delta", lambda _where, sequence: (deltas or {}).get(sequence))
    monkeypatch.setattr(
        visual_memory, "frame", lambda _where, sequence, _name: read.append(sequence) or buffer.getvalue(),
    )
    return read


EYE = [1.5, 0.9, 1.5]


def test_a_reveal_marks_each_object_it_showed_viewed(detected) -> None:
    value = types.Revealed(frames=[types.RevealedFrame(target="chair", capture=3)])
    revision = engine.load_state(EPISODE).revision
    engine.record_reveal(EPISODE, {"a": 3}, "reveal chair", "check", value, "chair: frame")
    state = engine.load_state(EPISODE)
    chair = state.live.instances["a"]

    assert state.revision == revision

    assert chair.verified == "viewed"
    assert state.live.instances["b"].verified is None
    assert state.graph.log[-1].action == "reveal" and state.graph.steps == 0
    assert state.graph.log[-1].value == value and state.graph.log[-1].report == "chair: frame"
    reloaded = models.EpisodeState.from_json_text(state.to_json_text())
    assert reloaded.live.instances["a"] == chair
    assert reloaded.graph.log[-1].value == value


def test_a_stop_beside_an_object_reads_its_distance_and_line_alone() -> None:
    assert benchmarks.beside_target(
        "chair@(0.5,0.0)", 0.8, True, True,
    ) == " Body 0.8 m from chair@(0.5,0.0), clear line."
    assert "finish" not in benchmarks.beside_target("chair@(0.5,2.8)", 2.8, True, True)


def test_a_later_capture_does_not_reveal_a_rejected_detection(detected) -> None:
    state = engine.load_state(EPISODE)
    state.live.instances["b"].rejected = True
    state.live.revealed_ids = {"raw": ["a", "w"]}

    moves.reveal(state, ["b"], "raw")

    assert "b" not in state.live.revealed_ids.get("raw", [])


def test_an_instance_seen_carries_its_frame_box() -> None:
    pixels = np.zeros((3, 3), dtype=np.float32)
    (seen,) = projection.instances_seen(
        np.array([1, 1, 1]), pixels, {1: "a"}, {1: "chair"}, minimum=1,
        pixel_rows=np.array([5, 9, 7]), pixel_cols=np.array([20, 12, 30]),
    )

    assert seen.box == [12, 5, 31, 10]


@pytest.mark.parametrize(("boxes", "chosen"), [
    ({2: [0, 0, 30, 30], 3: [0, 0, 5, 5]}, 2),
    ({2: [0, 0, 5, 5], 3: [0, 0, 30, 30]}, 3),
    ({}, 0),
])
def test_an_object_shows_in_the_frame_holding_its_box_largest(
    detected, monkeypatch, boxes, chosen,
) -> None:
    _visual_memory(monkeypatch, {
        sequence: _view(EYE, 0.0, {"a": box}) for sequence, box in boxes.items()
    })
    state = engine.load_state(EPISODE)

    frame, node_id = reveal.choose(state, engine.episode_dir(EPISODE), "chair")

    assert node_id == "a" and frame.capture == chosen
    assert frame.target == points.resolve(state, "chair").ref


def test_a_frame_only_capture_shows_nothing(detected, monkeypatch) -> None:
    """A frame-only view keeps no boxes and no cells, so neither an object nor a place
    ranks it."""
    state = engine.load_state(EPISODE)
    toward = _toward(EYE, state.live.instances["a"].position)
    _visual_memory(monkeypatch, {3: _view(EYE, toward).model_copy(
        update={"frame_only": True, "floor_index": 0})})

    for target in ("chair", "A1"):
        frame, _node = reveal.choose(state, engine.episode_dir(EPISODE), target)
        assert frame.capture == 0


@pytest.mark.parametrize("target", ["F1", "A1", "A0:A1", "@(5.0,-1.0)"])
def test_a_place_shows_in_the_frame_holding_its_point_nearest_the_centre(
    detected, monkeypatch, target,
) -> None:
    state = engine.load_state(EPISODE)
    resolved = points.resolve(state, target)
    toward = _toward(EYE, resolved.point)
    seen = {"floor_index": 0, "floor_cells": list(range(35))}
    _visual_memory(
        monkeypatch,
        {
            1: _view(EYE, toward + math.pi),
            2: _view(EYE, toward + 0.3),
            3: _view(EYE, toward),
            4: _view(EYE, toward),
        },
        {1: seen, 2: seen, 3: seen, 4: {"floor_index": 0, "floor_cells": []}},
    )

    frame, node_id = reveal.choose(state, engine.episode_dir(EPISODE), target)

    assert (frame.capture, node_id, frame.target) == (3, "", resolved.ref)
    assert frame.point == points.point_text(state, EYE)
    assert frame.facing == points.facing(state, toward)


def test_a_pose_shows_the_frame_taken_nearest_it(detected, monkeypatch) -> None:
    state = engine.load_state(EPISODE)
    far = [4.5, 0.9, 3.5]
    _visual_memory(monkeypatch, {
        1: _view(EYE, 0.0), 2: _view(EYE, math.pi / 2), 3: _view(far, math.pi / 2),
    })
    pose = f"{points.point_text(state, EYE)} facing={points.facing(state, math.pi / 2 + 0.1)}"

    frame, _node = reveal.choose(state, engine.episode_dir(EPISODE), pose)

    assert frame.capture == 2 and frame.target == pose


def test_a_target_naming_nothing_reads_why(detected, monkeypatch) -> None:
    _visual_memory(monkeypatch, {})
    state = engine.load_state(EPISODE)

    frame, _node = reveal.choose(state, engine.episode_dir(EPISODE), "lamp")

    assert frame.capture == 0
    assert results.frame_caption(frame) == "lamp: no observed object of this category"


def test_reveal_is_offered_where_the_episode_turns_it_on(detected) -> None:
    assert "reveal" in EpisodeSession(EPISODE).offered
    repository.episodes.update(EPISODE, lambda state: setattr(state.live, "reveal", False))
    assert "reveal" not in EpisodeSession(EPISODE).offered


async def test_reveal_captions_each_frame_and_asks_the_one_question(detected, monkeypatch) -> None:
    state = engine.load_state(EPISODE)
    frontier = points.resolve(state, "F1")
    seen = {"floor_index": 0, "floor_cells": list(range(35))}
    read = _visual_memory(
        monkeypatch,
        {2: _view(EYE, 0.0, {"a": [0, 0, 30, 30]}),
         3: _view(EYE, _toward(EYE, frontier.point))},
        {2: {"floor_index": 0}, 3: seen},
    )

    ports = await EpisodeSession(EPISODE).call_ports(
        "reveal", request={"targets": ["chair", "F1", "lamp"], "reason": "compare"},
    )

    lines = ports["report"].splitlines()
    assert lines[0].startswith("chair@") and ": frame @" in lines[0]
    assert lines[1].startswith("F1: frame @(0.0,0.0) facing=")
    away = math.hypot(EYE[0] - frontier.point[0], EYE[2] - frontier.point[2])
    assert lines[1].endswith(f", {away:.1f} m away") and lines[0].endswith(" m away")
    assert lines[2] == "lamp: no observed object of this category"
    assert lines[-1] == results.QUESTION == "Which is better to reach the goal?"
    assert "chair" not in lines[-1] and len(lines) == 4
    assert read == [2, 3]
    images = ports["frames"] if isinstance(ports["frames"], list) else [ports["frames"]]
    assert [Image.open(io.BytesIO(image)).size for image in images] == [(512, 384)] * 2
    assert [frame.capture for frame in ports["result"].frames] == [2, 3, 0]
    assert dict(reveal.REVEAL_SCHEMA.output_to_json_field) == {
        "report": "report", "frames": "frames",
    }
    after = engine.load_state(EPISODE)
    assert after.live.instances["a"].verified == "viewed"
    assert after.graph.log[-1].action == "reveal" and after.graph.steps == 0
    assert after.graph.log[-1].value == ports["result"]
    assert after.graph.log[-1].report == ports["report"]


async def test_the_tool_result_carries_the_frames_as_images(detected, monkeypatch) -> None:
    _visual_memory(monkeypatch, {2: _view(EYE, 0.0, {"a": [0, 0, 30, 30]}),
                           3: _view(EYE, 0.0, {"b": [0, 0, 9, 9]})})
    action = EpisodeSession(EPISODE).registry.make_action("reveal")

    with engine.pinned(EPISODE):
        action.run()
        await action["request"].finalize(reveal.RevealRequest(
            episode_id=EPISODE, targets=["chair", "chair@(0.0,-3.0)"], reason="which chair",
        ))
        await action.wait()
        fragments, failure = await runner.collect_action_outputs(
            action, a11.get_deadline(action),
        )
    text, images = await llm.decoded_output_content(fragments)

    assert failure is None and results.QUESTION in text
    assert [image.mime_type for image in images] == ["image/jpeg", "image/jpeg"]


async def test_four_large_frames_fit_the_model_facing_limit(detected, monkeypatch) -> None:
    state = engine.load_state(EPISODE)
    eyes = [[1.5, 0.9, 1.5], [4.5, 0.9, 1.5], [1.5, 0.9, 3.5], [4.5, 0.9, 3.5]]
    _visual_memory(monkeypatch, {capture: _view(eye, 0.0) for capture, eye in enumerate(eyes, 1)})
    buffer = io.BytesIO()
    noise = np.random.default_rng(0).integers(0, 256, (1280, 1280, 3), dtype=np.uint8)
    Image.fromarray(noise).save(buffer, format="JPEG", quality=95)
    assert 4 * len(buffer.getvalue()) > runner.MAX_MODEL_TOOL_OUTPUT_BYTES
    monkeypatch.setattr(visual_memory, "frame", lambda *_: buffer.getvalue())
    poses = [f"{points.point_text(state, eye)} facing=0" for eye in eyes]
    action = EpisodeSession(EPISODE).registry.make_action("reveal")

    with engine.pinned(EPISODE):
        action.run()
        await action["request"].finalize(reveal.RevealRequest(
            episode_id=EPISODE, targets=poses, reason="compare",
        ))
        await action.wait()
        fragments, failure = await runner.collect_action_outputs(
            action, a11.get_deadline(action), max_bytes=runner.MAX_MODEL_TOOL_OUTPUT_BYTES,
        )
    _text, images = await llm.decoded_output_content(fragments)

    assert failure is None and len(images) == 4


def test_a_route_capture_keeps_its_colour_frame(detected, monkeypatch) -> None:
    """A walk's capture archives the colour frame and its view, and `reveal` shows an object
    only that capture saw."""
    buffer = io.BytesIO()
    Image.new("RGB", (64, 48)).save(buffer, format="JPEG")
    class Scene:
        def walk_route(self, *_args, **_kwargs):
            return iter(())

        def capture(self, position, _body, _grid, floor_index, _detect):
            seen = projection.Capture(
                position=list(position), heading=0.0, floor_index=floor_index,
                eye=EYE, rotation=_rotation(_toward(EYE, [2.0, 0.0, 1.5])),
                instances=[projection.InstanceSeen(
                    node_id="a", category="chair", pixels=40, box=[10, 10, 30, 40],
                )],
            )
            return seen, {"colour": buffer.getvalue()}

    def absorb(_episode_id, absorbing, *_args, **_kwargs):
        absorbing.live.captures += 1
        absorbing.live.instances["a"].seen_captures = [absorbing.live.captures]

    state = engine.load_state(EPISODE)
    monkeypatch.setattr(walker.session, "absorb", absorb)
    monkeypatch.setattr(walker.session, "detector", lambda *_: object())
    grid = dict(gw=7, gh=5, min_x=0.0, min_z=0.0, voxel_m=1.0, floor_y=0.0)
    walk = walker.Walk(state, Scene(), None, [grid], episode_id=EPISODE, track_areas=False)
    walk._capture([1.5, 0.0, 1.5], [0.0, 0.0, 0.0, 1.0], 0)

    where = engine.episode_dir(EPISODE)
    frame, node_id = reveal.choose(state, where, "chair")
    assert not visual_memory.frame(where, 5, "depth")
    assert visual_memory.frame(where, 5, "colour") == buffer.getvalue()
    assert visual_memory.view(where, 5).boxes == {"a": [10, 10, 30, 40]}
    assert (frame.capture, node_id) == (5, "a")

"""Hold the rendering against the outcomes, so text stays derived from data."""

from __future__ import annotations

import math

import a11

from agent import types
from agent.episode import outcomes, render


def test_a_look_names_what_it_revealed() -> None:
    text = render.look(
        outcomes.LookOutcome(room="area_0", revealed=[{"label": "bed"}, {"label": "lamp"}])
    )
    assert text == "noticed 2 new things in area_0: bed, lamp."


def test_one_reveal_reads_singular() -> None:
    text = render.look(outcomes.LookOutcome(room="area_0", revealed=[{"label": "bed"}]))
    assert text == "noticed 1 new thing in area_0: bed."


def test_the_last_materialized_look_does_not_claim_the_area_is_exhausted() -> None:
    text = render.look(
        outcomes.LookOutcome(room="area_0", revealed=[{"label": "bed"}], exhausted_now=True)
    )
    assert text == "noticed 1 new thing in area_0: bed."


def test_a_look_names_what_it_saw_through_an_opening() -> None:
    text = render.look(
        outcomes.LookOutcome(
            room="area_0",
            revealed=[{"label": "window"}],
            elsewhere=[{"label": "led tv"}, {"label": "fireplace"}],
        )
    )
    assert text == (
        "noticed 1 new thing in area_0: window."
        " Through an opening, 2 things standing in another room: led tv, fireplace."
    )


def test_a_glance_that_saw_only_another_room_still_names_it() -> None:
    """The standing room turning up nothing does not swallow what the capture saw past it."""
    text = render.look(
        outcomes.LookOutcome(
            room="area_0", glimpse={"instances": 3}, elsewhere=[{"label": "led tv"}]
        )
    )
    assert "led tv" in text


def test_a_look_from_a_captured_pose_suggests_another_direction() -> None:
    text = render.look(outcomes.LookOutcome(room="area_0", pose_repeated=True))
    assert text == (
        "this pose in area_0 was already captured, so this look rendered nothing --"
        " look in another direction, or move on."
    )


def test_a_glance_that_revealed_nothing_suggests_another_direction() -> None:
    text = render.look(
        outcomes.LookOutcome(room="area_0", glimpse=outcomes.Glimpse(instances=3))
    )
    assert text == (
        "nothing new noticed in area_0 from here -- look in another direction, or move on."
    )


def test_a_look_in_an_episode_without_areas_names_no_area() -> None:
    text = render.look(
        outcomes.LookOutcome(room="", glimpse=outcomes.Glimpse(instances=3), new_instances=2)
    )
    assert text == (
        "nothing new noticed from here -- look in another direction, or move on."
        " Visible here now: none. New instances: 2. New surveyed floor cells: 0."
    )


def test_a_walk_in_an_episode_without_areas_reports_its_metres_alone() -> None:
    assert render.walk(
        outcomes.WalkOutcome(from_room="", to_room="", metres=1.62, heading=0.0)
    ) == "walked 1.6 m. Now facing 0 degrees."
    assert render.walk(outcomes.WalkOutcome(from_room="", to_room="")) == "nothing walked."


def test_a_walk_that_moved_nothing_at_all_says_so() -> None:
    text = render.walk(outcomes.WalkOutcome(from_room="area_0", to_room="area_0"))
    assert text == "already in area_0; nothing walked."


def test_a_walk_with_a_facing_change_but_no_movement_reports_the_heading() -> None:
    text = render.walk(
        outcomes.WalkOutcome(from_room="area_0", to_room="area_0", heading=math.pi / 2)
    )
    assert text == "No movement in area_0. Now facing 90 degrees."


def test_a_walk_inside_one_area_reports_its_ground() -> None:
    text = render.walk(
        outcomes.WalkOutcome(from_room="area_2", to_room="area_2", metres=7.81, heading=0.0)
    )
    assert text == (
        "walked 7.8 m inside area_2, crossing into no other area. Now facing 0 degrees."
    )


def test_a_segmented_walk_tells_the_model_to_rank_before_continuing() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_2",
            to_room="area_2",
            toward="area_3/sofa",
            reached=False,
            stopped_by="segment_limit",
            remaining_metres=4.25,
            metres=1.0,
            heading=0.0,
        )
    )

    assert text.endswith(
        "Paused on the way to area_3/sofa. About 4.2 m remains. Rank from this fresh pose"
        " before choosing whether to continue toward area_3/sofa."
    )


def test_a_live_walk_names_every_area_it_crossed() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_4",
            to_room="area_2",
            path=["area_1", "area_2"],
            metres=12.4,
            heading=0.0,
        )
    )
    assert text.startswith("walked area_4 -> area_1 -> area_2 -- 12.4 m.")


def test_an_area_entered_twice_appears_twice_on_the_route() -> None:
    """The route is what the record charges, so a revisit is on it like any other crossing."""
    outcome = outcomes.WalkOutcome(
        from_room="area_0",
        to_room="area_0",
        path=["area_2", "area_0"],
        metres=9.0,
        heading=0.0,
    )
    assert "area_0 -> area_2 -> area_0 -- 9.0 m." in render.walk(outcome)


def test_no_walk_result_quotes_a_step_count() -> None:
    """A step reads the route and the ground. What it cost is the evaluator's own unit."""
    for outcome in (
        outcomes.WalkOutcome(from_room="area_0", to_room="area_2", path=["area_2"], metres=3.0),
        outcomes.WalkOutcome(from_room="area_0", to_room="area_0"),
    ):
        assert "step" not in render.walk(outcome)


def test_a_graph_house_walk_names_its_route() -> None:
    """No body walks a house with a known graph, so neither metres nor heading appear."""
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_0", to_room="area_2", path=["area_2"], entered=["area_2"]
        )
    )
    assert text == "walked area_0 -> area_2. First time in area_2."


def test_a_rotation_reports_the_heading_it_now_faces() -> None:
    text = render.rotate(outcomes.Rotated(room="area_0", degrees=90.0, heading=math.pi / 2))
    assert text == "rotated 90 degrees in area_0; now facing 90 degrees"


def test_a_declined_rotation_reads_as_declined() -> None:
    text = render.rotate(
        outcomes.Rotated(
            status=a11.Status(
                code=a11.StatusCode.FAILED_PRECONDITION, message="no simulator behind it"
            )
        )
    )
    assert text == "declined: no simulator behind it"


def test_an_empty_materialized_look_reports_only_its_observation() -> None:
    text = render.look(outcomes.LookOutcome(room="area_0", already_exhausted=True))
    assert text == "this look produced no new observation in area_0."


def test_an_outcome_that_refused_nothing_serialises_without_a_status() -> None:
    turned = outcomes.Rotated(room="area_0", degrees=30.0)
    assert turned.status.is_ok()
    assert "status" not in turned.model_dump()


def test_a_refusal_survives_serialisation_with_its_code() -> None:
    refused = outcomes.Rotated(
        status=a11.Status(code=a11.StatusCode.FAILED_PRECONDITION, message="already at area_0.")
    )
    dumped = refused.model_dump()
    assert "status" in dumped
    assert refused.status.code == a11.StatusCode.FAILED_PRECONDITION


def test_finish_states_the_answer_it_was_given() -> None:
    outcome = outcomes.FinishOutcome(
        episode_id="e",
        covered=False,
        answer=[types.NodeRef(kind="object", node_id="obj_3_1", room="area_3", label="television")],
    )
    assert "answered with television" in render.finish(outcome)
    assert render.closing(outcome).startswith("episode e finished:")


def test_a_covered_episode_finishes_on_coverage() -> None:
    outcome = outcomes.FinishOutcome(episode_id="e", covered=True)
    assert render.finish(outcome) == "episode finished"
    assert "no ??? edges left" in render.closing(outcome)


def test_zero_distance_arrival_is_not_reported_as_a_turn() -> None:
    text = render.walk(outcomes.WalkOutcome(
        from_room="area_0", to_room="area_0", toward="area_0/door",
        stopped_by="arrived", heading=0.0,
    ))
    assert "Arrived at area_0/door." in text
    assert "No movement" in text
    assert "turned" not in text


def test_a_walk_stopped_by_a_collision_reports_the_recorded_point() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_0", to_room="area_0", metres=1.2, toward="door_0",
            stopped_by="blocked", remaining_metres=0.4, contact_cells=2, reached=False,
        )
    )
    assert text.endswith(
        "Stopped by blocked before reaching door_0. About 0.4 m remains. The collision point"
        " is recorded; the next path or walk plans around it. The collision rules out this"
        " route, not door_0: look from this stop, or walk to another frontier."
    )


def test_a_walk_blocked_inside_the_success_radius_says_finish_applies() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_0", to_room="area_0", metres=4.7, toward="O11",
            stopped_by="blocked", remaining_metres=0.07, target_distance_m=0.5, reached=False,
        )
    )
    assert "Body 0.5 m from O11." in text


def test_a_walk_blocked_outside_the_success_radius_omits_finish() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_0", to_room="area_0", metres=1.0, toward="O11",
            stopped_by="blocked", remaining_metres=1.4, target_distance_m=1.6, reached=False,
        )
    )
    assert "finish applies" not in text
    assert "Body 1.6 m from O11." in text


def test_a_walk_stopped_short_reports_the_line_to_its_object() -> None:
    def stop(distance: float, in_sight: bool) -> str:
        return render.walk(
            outcomes.WalkOutcome(
                from_room="area_0", to_room="area_0", metres=1.6, toward="O65",
                stopped_by="survey_boundary", remaining_metres=1.0,
                target_distance_m=distance, target_in_sight=in_sight, reached=False,
            )
        )

    assert "Body 2.0 m from O65, no clear line." in stop(2.03, False)
    assert "Body 0.9 m from O65, no clear line." in stop(0.91, False)
    assert "Body 0.5 m from O65, clear line." in stop(0.5, True)


def test_an_arrival_at_an_object_reports_the_line_to_it() -> None:
    def arrive(distance: float, in_sight: bool) -> str:
        return render.walk(
            outcomes.WalkOutcome(
                from_room="area_9", to_room="area_6", metres=2.9, toward="O65",
                stopped_by="arrived", target_distance_m=distance, target_in_sight=in_sight,
                reached=True,
            )
        )

    assert "Arrived at O65. Body 1.6 m from O65, clear line." in arrive(1.55, True)
    assert "Arrived at O65. Body 0.5 m from O65, clear line." in arrive(0.5, True)


def test_an_arrival_whose_last_capture_missed_the_object_withholds_finish() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_7", to_room="area_7", metres=1.1, toward="O64",
            stopped_by="arrived", target_distance_m=0.84, target_in_sight=True,
            target_rendered=False, reached=True,
        )
    )

    assert "finish applies" not in text
    assert "Body 0.8 m from O64, clear line, not in last capture." in text
    shown = render.walk(
        outcomes.WalkOutcome(
            from_room="area_7", to_room="area_7", metres=1.1, toward="O64",
            stopped_by="arrived", target_distance_m=0.84, target_in_sight=True,
            target_rendered=True, reached=True,
        )
    )
    assert shown.endswith("Body 0.8 m from O64, clear line.")


def test_an_arrival_at_an_area_adds_no_object_line() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_0", to_room="area_2", metres=3.4, toward="A2:F1",
            stopped_by="arrived", reached=True,
        )
    )
    assert "Body " not in text


def test_a_finish_names_an_object_by_its_category() -> None:
    text = render.finish(
        outcomes.FinishOutcome(
            episode_id="e", covered=False,
            answer=[types.NodeRef(kind="object", node_id="obj_6_349", room="area_0", label="tv_1")],
        ),
    )
    assert text == "answered with tv"


def test_a_look_without_areas_lists_each_object() -> None:
    names = [outcomes.RevealedNode(label=name) for name in ("bed (O1)", "bed (O2)")]
    text = render.look(outcomes.LookOutcome(room="", revealed=names, visible=names, new_instances=2))
    assert text.startswith("noticed 2 new things: bed (O1), bed (O2). Visible here now: bed (O1), bed (O2).")


def test_a_walk_to_the_closest_approach_is_not_an_arrival() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_0", to_room="area_0", toward="O43", reached=False,
            stopped_by="closest_approach", metres=0.5, heading=0.0,
        )
    )

    assert "Arrived" not in text
    assert "Stopped at the closest surveyed approach to O43" in text


def test_a_rerouted_walk_reports_the_collisions_it_routed_around() -> None:
    text = render.walk(
        outcomes.WalkOutcome(
            from_room="area_0", to_room="area_0", metres=2.0, toward="door_0",
            stopped_by="arrived", reroutes=2,
        )
    )
    assert "Arrived at door_0. Rerouted around 2 collisions on the way." in text


def test_a_give_up_names_its_next_step() -> None:
    gave_up = outcomes.FinishOutcome(episode_id="e", next_step="A1:F2")
    assert render.finish(gave_up) == "episode finished, next step A1:F2"
    chained = gave_up.model_copy(update={"next_task": "find a bed"})
    assert render.finish(chained) == "task closed, next step A1:F2; next task: find a bed"

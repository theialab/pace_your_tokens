"""A baseline replay counts the yaw of walking its route."""

from __future__ import annotations

import pytest

from agent import sim
from baselines import container


def test_a_walk_turns_onto_each_leg_and_faces_the_last() -> None:
    facing_z = sim.coeffs_of(0.0)

    turned, rotation = container.walk_turns(
        facing_z, [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 0.0, 1.001]],
    )

    assert turned == pytest.approx(90.0)
    assert sim.heading_of(rotation) == pytest.approx(sim.heading_of(sim.coeffs_of(1.5707963)))


def test_a_walk_from_no_heading_counts_only_its_bends() -> None:
    turned, _ = container.walk_turns(
        None, [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, -1.0]],
    )

    assert turned == pytest.approx(90.0)

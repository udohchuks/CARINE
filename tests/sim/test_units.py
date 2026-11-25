"""Tests for unit conversions between LeRobot and MuJoCo."""

import math

import numpy as np
import pytest

from robot_agent.sim.units import JOINT_NAMES, to_lerobot, to_sim

# Any valid range works: the units module takes it from the caller.
GRIPPER_RANGE = (-0.2, 1.8)


def test_joint_names_order() -> None:
    assert JOINT_NAMES == (
        "shoulder_pan",
        "shoulder_lift",
        "elbow_flex",
        "wrist_flex",
        "wrist_roll",
        "gripper",
    )


def test_known_values() -> None:
    action = {
        "shoulder_pan.pos": 90.0,
        "shoulder_lift.pos": -45.0,
        "elbow_flex.pos": 0.0,
        "wrist_flex.pos": 180.0,
        "wrist_roll.pos": -90.0,
        "gripper.pos": 0.0,
    }
    q = to_sim(action, GRIPPER_RANGE)
    assert q.shape == (6,)
    assert math.isclose(q[0], math.pi / 2, abs_tol=1e-9)
    assert math.isclose(q[1], -math.pi / 4, abs_tol=1e-9)
    assert math.isclose(q[2], 0.0, abs_tol=1e-9)
    assert math.isclose(q[3], math.pi, abs_tol=1e-9)
    assert math.isclose(q[4], -math.pi / 2, abs_tol=1e-9)
    assert math.isclose(q[5], GRIPPER_RANGE[0], abs_tol=1e-9)

    action["gripper.pos"] = 100.0
    assert math.isclose(to_sim(action, GRIPPER_RANGE)[5], GRIPPER_RANGE[1], abs_tol=1e-9)

    action["gripper.pos"] = 50.0
    midpoint = (GRIPPER_RANGE[0] + GRIPPER_RANGE[1]) / 2
    assert math.isclose(to_sim(action, GRIPPER_RANGE)[5], midpoint, abs_tol=1e-9)


def test_round_trip_lerobot_to_sim_and_back() -> None:
    original = {
        "shoulder_pan.pos": 25.5,
        "shoulder_lift.pos": -30.25,
        "elbow_flex.pos": 45.0,
        "wrist_flex.pos": -12.75,
        "wrist_roll.pos": 110.0,
        "gripper.pos": 62.5,
    }
    recovered = to_lerobot(to_sim(original, GRIPPER_RANGE), GRIPPER_RANGE)
    assert list(recovered.keys()) == [f"{name}.pos" for name in JOINT_NAMES]
    for key, expected in original.items():
        assert math.isclose(recovered[key], expected, abs_tol=1e-9)


def test_round_trip_sim_to_lerobot_and_back() -> None:
    original = np.array([0.4, -0.8, 1.1, -0.3, 2.0, 0.75], dtype=np.float64)
    recovered = to_sim(to_lerobot(original, GRIPPER_RANGE), GRIPPER_RANGE)
    assert np.allclose(recovered, original, atol=1e-9)


def test_does_not_clip_out_of_range_values() -> None:
    out_of_range = {
        "shoulder_pan.pos": 500.0,
        "shoulder_lift.pos": -400.0,
        "elbow_flex.pos": 360.0,
        "wrist_flex.pos": -360.0,
        "wrist_roll.pos": 720.0,
        "gripper.pos": 150.0,
    }
    q = to_sim(out_of_range, GRIPPER_RANGE)
    assert math.isclose(q[0], math.radians(500.0), abs_tol=1e-9)
    assert q[5] > GRIPPER_RANGE[1]

    recovered = to_lerobot(q, GRIPPER_RANGE)
    for key, expected in out_of_range.items():
        assert math.isclose(recovered[key], expected, abs_tol=1e-9)


def test_to_lerobot_rejects_wrong_shape() -> None:
    with pytest.raises(ValueError):
        to_lerobot(np.zeros(5), GRIPPER_RANGE)

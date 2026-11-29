"""Tests for minimum-jerk joint-space trajectories."""

import math

from robot_agent.kinematics.trajectory import JointMove, duration_for
from robot_agent.sim.units import JOINT_NAMES


def _pose(vals: tuple[float, ...]) -> dict[str, float]:
    return {f"{name}.pos": v for name, v in zip(JOINT_NAMES, vals, strict=True)}


def test_joint_move_endpoints_and_midpoint() -> None:
    q0 = _pose((0.0, -50.0, 35.0, 75.0, -90.0, 50.0))
    q1 = _pose((40.0, -10.0, 65.0, 35.0, -30.0, 80.0))
    move = JointMove(q0, q1, duration_s=2.0)

    start = move.sample(0.0)
    mid = move.sample(1.0)
    end = move.sample(2.0)

    for key in q0:
        assert math.isclose(start[key], q0[key], abs_tol=1e-12)
        assert math.isclose(mid[key], 0.5 * (q0[key] + q1[key]), abs_tol=1e-12)
        assert math.isclose(end[key], q1[key], abs_tol=1e-12)


def test_duration_for_respects_speed_limit_at_30hz() -> None:
    q0 = _pose((0.0, -50.0, 35.0, 75.0, -90.0, 50.0))
    q1 = _pose((60.0, 10.0, 80.0, 20.0, 30.0, 0.0))
    max_speed = 60.0

    dur = duration_for(q0, q1, max_speed_deg_s=max_speed)
    assert dur >= 0.4
    move = JointMove(q0, q1, duration_s=dur)

    dt = 1.0 / 30.0
    n_steps = math.ceil(dur / dt)
    prev = move.sample(0.0)
    arm_keys = [f"{name}.pos" for name in JOINT_NAMES[:5]]
    for i in range(1, n_steps + 1):
        curr = move.sample(min(i * dt, dur))
        for key in arm_keys:
            speed = abs(curr[key] - prev[key]) / dt
            assert speed <= max_speed + 1e-6
        prev = curr


def test_duration_for_enforces_minimum_duration() -> None:
    q0 = _pose((0.0, 0.0, 0.0, 0.0, 0.0, 50.0))
    q1 = _pose((1.0, 0.0, 0.0, 0.0, 0.0, 50.0))
    assert duration_for(q0, q1, max_speed_deg_s=60.0) == 0.4

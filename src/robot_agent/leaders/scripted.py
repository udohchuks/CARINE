"""Smooth scripted leader for demonstrating and testing the simulated arm."""

from __future__ import annotations

import math

from robot_agent.sim.units import JOINT_NAMES

# Keyframes as offsets from the home pose:
# (time_s, (shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper)).
# Arm joints are in degrees; gripper is in 0..100. The first and last keyframes are
# zero offsets, so the motion starts and ends exactly at home and loops without a jump.
# Offsets are small enough to stay inside joint limits from the default home pose;
# the follower clips any target that would not.
_OFFSETS: tuple[tuple[float, tuple[float, ...]], ...] = (
    (0.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
    (1.5, (35.0, -10.0, 10.0, 10.0, 20.0, 30.0)),
    (3.0, (-35.0, 10.0, -10.0, -15.0, -20.0, -40.0)),
    (4.5, (0.0, -10.0, 15.0, 10.0, 15.0, 25.0)),
    (6.0, (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)),
)


class ScriptedLeader:
    """Smooth demonstration cycle around a home pose, using cosine interpolation.

    Pans left and right, lifts and lowers, flexes and rolls the wrist, and opens
    and closes the gripper, with zero velocity at each keyframe. Starts and ends
    at ``home``, so it loops without a jump.
    """

    def __init__(self, home: dict[str, float], period: float = 6.0) -> None:
        if period <= 0.0:
            raise ValueError(f"period must be positive, got {period}")
        missing = [f"{name}.pos" for name in JOINT_NAMES if f"{name}.pos" not in home]
        if missing:
            raise ValueError(f"home pose is missing: {', '.join(missing)}")
        self.home = {f"{name}.pos": float(home[f"{name}.pos"]) for name in JOINT_NAMES}
        self.period = period

    def reset(self) -> None:
        """No internal state to reset; motion is purely a function of time."""

    def get_action(self, t: float) -> dict[str, float]:
        """Return smoothly interpolated LeRobot targets at time ``t`` (seconds)."""
        base_period = _OFFSETS[-1][0]
        tau = (t % self.period) * (base_period / self.period)

        offsets = _OFFSETS[-1][1]  # fallback for the floating-point edge at tau == base_period
        for idx in range(len(_OFFSETS) - 1):
            t0, d0 = _OFFSETS[idx]
            t1, d1 = _OFFSETS[idx + 1]
            if t0 <= tau <= t1:
                u = (tau - t0) / (t1 - t0)
                s = 0.5 * (1.0 - math.cos(math.pi * u))
                offsets = tuple(d0[i] + s * (d1[i] - d0[i]) for i in range(len(JOINT_NAMES)))
                break

        return {
            f"{name}.pos": self.home[f"{name}.pos"] + offsets[i]
            for i, name in enumerate(JOINT_NAMES)
        }

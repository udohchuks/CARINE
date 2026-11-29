"""Minimum-jerk joint-space trajectories in LeRobot units."""

from __future__ import annotations

from dataclasses import dataclass

from robot_agent.sim.units import JOINT_NAMES

_ARM_KEYS: tuple[str, ...] = tuple(f"{name}.pos" for name in JOINT_NAMES[:5])
_ALL_KEYS: tuple[str, ...] = tuple(f"{name}.pos" for name in JOINT_NAMES)
_MIN_JERK_PEAK_SLOPE: float = 1.875  # max d/du (10u^3 - 15u^4 + 6u^5) at u = 0.5


def _min_jerk(u: float) -> float:
    """Minimum-jerk blend in [0, 1] with zero velocity and acceleration at both ends."""
    u = max(0.0, min(1.0, u))
    return u * u * u * (10.0 + u * (-15.0 + 6.0 * u))


def duration_for(
    q_from: dict[str, float],
    q_to: dict[str, float],
    max_speed_deg_s: float = 60.0,
    min_duration_s: float = 0.4,
) -> float:
    """Compute a move duration so no arm joint exceeds ``max_speed_deg_s``.

    Accounts for the minimum-jerk peak velocity factor (1.875x average speed)
    and enforces a lower bound of ``min_duration_s``.
    """
    if max_speed_deg_s <= 0.0:
        raise ValueError(f"max_speed_deg_s must be positive, got {max_speed_deg_s}")
    max_delta_deg = max(abs(float(q_to[k]) - float(q_from[k])) for k in _ARM_KEYS)
    needed_s = (_MIN_JERK_PEAK_SLOPE * max_delta_deg) / max_speed_deg_s
    return max(min_duration_s, needed_s)


@dataclass(frozen=True)
class JointMove:
    """Smooth minimum-jerk move between two poses in LeRobot units."""

    q_from: dict[str, float]
    q_to: dict[str, float]
    duration_s: float

    def __post_init__(self) -> None:
        if self.duration_s <= 0.0:
            raise ValueError(f"duration_s must be positive, got {self.duration_s}")

    def sample(self, t: float) -> dict[str, float]:
        """Sample the pose at local elapsed time ``t`` (seconds)."""
        s = _min_jerk(t / self.duration_s)
        return {
            key: float(self.q_from[key]) + s * (float(self.q_to[key]) - float(self.q_from[key]))
            for key in _ALL_KEYS
        }

    def done(self, t: float) -> bool:
        """Return True once ``t`` has reached or passed ``duration_s``."""
        return t >= self.duration_s

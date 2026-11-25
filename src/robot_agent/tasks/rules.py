"""Shared geometric and timing rules for task scoring."""

from __future__ import annotations

import math
from collections.abc import Sequence

import mujoco
import numpy as np

from robot_agent.sim.objects import Catalog
from robot_agent.sim.state import PrivilegedState


def in_container(
    state: PrivilegedState,
    obj: str,
    container: str,
    catalog: Catalog,
) -> bool:
    """Return True if ``obj``'s centre lies inside ``container``'s inner cavity."""
    obj_pos, _ = state.body_pose(obj)
    cont_pos, cont_quat = state.body_pose(container)

    rot = np.empty(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rot, cont_quat)
    local = rot.reshape(3, 3).T @ (obj_pos - cont_pos)

    spec = catalog.containers[container]
    ix, iy, iz = spec.inner_size
    w = spec.wall
    return (
        abs(float(local[0])) <= ix / 2.0
        and abs(float(local[1])) <= iy / 2.0
        and w <= float(local[2]) <= w + iz
    )


def resting(
    state: PrivilegedState,
    obj: str,
    max_speed: float = 0.01,
) -> bool:
    """Return True if ``obj`` is nearly stationary and not touched by the robot."""
    return state.body_speed(obj) < max_speed and not state.touched_by_robot(obj)


def on_table(
    state: PrivilegedState,
    obj: str,
    containers: Sequence[str],
    catalog: Catalog,
    table_top_z: float | None = None,
) -> bool:
    """Return True if ``obj`` is resting on the table and not inside any container."""
    if not resting(state, obj):
        return False
    if any(in_container(state, obj, cont, catalog) for cont in containers):
        return False
    z_ref = float(state.body_pose("base")[0][2]) if table_top_z is None else table_top_z
    obj_z = float(state.body_pose(obj)[0][2])
    return obj_z >= z_ref - 0.02


def container_moved(
    state: PrivilegedState,
    container: str,
    start_pos: tuple[float, float] | np.ndarray,
    threshold_m: float = 0.02,
) -> bool:
    """Return True if ``container`` shifted horizontally more than ``threshold_m``."""
    pos, _ = state.body_pose(container)
    dist = math.hypot(float(pos[0]) - float(start_pos[0]), float(pos[1]) - float(start_pos[1]))
    return dist > threshold_m


class HoldTimer:
    """Tracks whether a boolean condition has held continuously for ``hold_s`` seconds."""

    def __init__(self, hold_s: float = 2.0) -> None:
        if hold_s < 0.0:
            raise ValueError(f"hold_s must be non-negative, got {hold_s}")
        self.hold_s = hold_s
        self._since: float | None = None

    def reset(self) -> None:
        """Clear any accumulated hold time."""
        self._since = None

    def update(self, condition: bool, t: float) -> bool:
        """Update with ``condition`` at simulated time ``t``; return True once held."""
        if not condition:
            self._since = None
            return False
        if self._since is None:
            self._since = t
        return (t - self._since) >= self.hold_s

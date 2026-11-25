"""Disturbance hooks that perturb objects in simulation without changing task targets."""

from __future__ import annotations

import math
import random
from typing import Protocol

import mujoco
import numpy as np

from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import Catalog, PlacedItem
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks.episode import Episode
from robot_agent.tasks.layout import place_objects


class Disturbance(Protocol):
    """Interface for one-shot simulation disturbance hooks."""

    def maybe_apply(self, follower: SimFollower, state: PrivilegedState, t: float) -> bool:
        """Apply the disturbance if its trigger condition is met; return True when applied."""
        ...


def teleport_body(
    follower: SimFollower,
    name: str,
    pos: tuple[float, float, float] | np.ndarray,
    quat: tuple[float, float, float, float] | list[float] | None = None,
) -> None:
    jnt_id = follower.model.joint(f"{name}_freejoint").id
    adr = follower.model.jnt_qposadr[jnt_id]
    dof = follower.model.jnt_dofadr[jnt_id]
    follower.data.qpos[adr : adr + 3] = pos
    if quat is not None:
        follower.data.qpos[adr + 3 : adr + 7] = quat
    follower.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(follower.model, follower.data)


class MoveDuringGrasp:
    """Shift a chosen object 3-5 cm sideways once when the gripper approaches and closes."""

    def __init__(
        self,
        target: str,
        seed: int = 0,
        proximity_m: float = 0.03,
    ) -> None:
        self.target = target
        self.proximity_m = proximity_m
        self._rng = random.Random(seed)
        self._applied = False
        self._prev_gripper: float | None = None

    def maybe_apply(self, follower: SimFollower, state: PrivilegedState, t: float) -> bool:
        """Move ``target`` sideways once if the gripper is within 3 cm and closing."""
        del t
        if self._applied:
            return False

        grip_jnt_id = follower.model.joint("gripper").id
        grip_act_id = follower.model.actuator("gripper").id
        grip_qpos = float(follower.data.qpos[follower.model.jnt_qposadr[grip_jnt_id]])
        grip_ctrl = float(follower.data.ctrl[grip_act_id])

        closing = (grip_ctrl < grip_qpos - 1e-3) or (
            self._prev_gripper is not None and grip_qpos < self._prev_gripper - 1e-4
        )
        self._prev_gripper = grip_qpos
        if not closing:
            return False

        grip_pos, _ = state.gripper_pose()
        obj_pos, _ = state.body_pose(self.target)
        if float(np.linalg.norm(grip_pos - obj_pos)) > self.proximity_m:
            return False

        shift = self._rng.uniform(0.03, 0.05)
        sign = self._rng.choice((-1.0, 1.0))
        new_pos = (float(obj_pos[0]), float(obj_pos[1]) + sign * shift, float(obj_pos[2]))
        teleport_body(follower, self.target, new_pos)
        self._applied = True
        return True


class DropFromGripper:
    """Place a chosen object back on the table once it is lifted more than 3 cm."""

    def __init__(
        self,
        target: str,
        catalog: Catalog,
        seed: int = 0,
        lift_threshold_m: float = 0.03,
    ) -> None:
        self.target = target
        self.catalog = catalog
        self.lift_threshold_m = lift_threshold_m
        self._rng = random.Random(seed)
        self._applied = False

    def maybe_apply(self, follower: SimFollower, state: PrivilegedState, t: float) -> bool:
        """Drop ``target`` back onto the table near its XY position once lifted."""
        del t
        if self._applied:
            return False

        base_pos, _ = state.body_pose("base")
        rest_z = float(base_pos[2]) + self.catalog.resting_z_offset(self.target)
        obj_pos, _ = state.body_pose(self.target)
        if float(obj_pos[2]) <= rest_z + self.lift_threshold_m:
            return False

        dx = self._rng.uniform(-0.015, 0.015)
        dy = self._rng.uniform(-0.015, 0.015)
        new_pos = (float(obj_pos[0]) + dx, float(obj_pos[1]) + dy, rest_z)
        teleport_body(follower, self.target, new_pos)
        self._applied = True
        return True


def park_spare_item(
    episode: Episode,
    catalog: Catalog,
    seed: int = 0,
) -> tuple[list[PlacedItem], str]:
    """Select an unused catalog object and park it off the table for midway spawning."""
    used = {item.name for item in episode.items}
    candidates = sorted(name for name in catalog.objects if name not in used)
    if not candidates:
        raise ValueError("No spare catalog objects available to park off the table")
    spare = random.Random(seed).choice(candidates)
    parked = PlacedItem(name=spare, pos=(-0.60, 0.0), yaw=0.0)
    return [*episode.items, parked], spare


class AddDistractorMidway:
    """Move a parked spare object onto a free table spot at ``trigger_s`` seconds."""

    def __init__(
        self,
        spare_name: str,
        catalog: Catalog,
        trigger_s: float,
        seed: int = 0,
    ) -> None:
        self.spare_name = spare_name
        self.catalog = catalog
        self.trigger_s = trigger_s
        self._rng = random.Random(seed)
        self._applied = False

    def maybe_apply(self, follower: SimFollower, state: PrivilegedState, t: float) -> bool:
        """Spawn ``spare_name`` onto an unobstructed table spot once ``t >= trigger_s``."""
        if self._applied or t < self.trigger_s:
            return False

        base_pos, _ = state.body_pose("base")
        base_x, base_y, table_z = float(base_pos[0]), float(base_pos[1]), float(base_pos[2])

        existing: list[PlacedItem] = []
        for body_id in range(1, follower.model.nbody):
            name = follower.model.body(body_id).name
            if name == self.spare_name:
                continue
            if name in self.catalog.objects or name in self.catalog.containers:
                pos, _ = state.body_pose(name)
                existing.append(PlacedItem(name=name, pos=(float(pos[0]) - base_x, float(pos[1]) - base_y)))

        placed = place_objects([self.spare_name], self.catalog, self._rng, existing=existing)[0]
        world_pos = (
            base_x + placed.pos[0],
            base_y + placed.pos[1],
            table_z + self.catalog.resting_z_offset(self.spare_name),
        )
        quat = [math.cos(placed.yaw / 2.0), 0.0, 0.0, math.sin(placed.yaw / 2.0)]
        teleport_body(follower, self.spare_name, world_pos, quat=quat)
        self._applied = True
        return True

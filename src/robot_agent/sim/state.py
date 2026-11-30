"""Simulator state teaches; cameras act. Only the teacher and the scorer may use this."""

from __future__ import annotations

import mujoco
import numpy as np


class PrivilegedState:
    """Read-only view of ground-truth simulator poses, speeds, and contacts.

    Simulator state teaches; cameras act. Only the teacher and the scorer may
    use this. Never import this module from ``follower.py``.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._model = model
        self._data = data
        self._robot_body_ids = self._find_robot_bodies()

    def _find_robot_bodies(self) -> set[int]:
        base_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if base_id < 0:
            return set()
        robot_ids: set[int] = set()
        for body_id in range(self._model.nbody):
            cur = body_id
            while cur > 0:
                if cur == base_id:
                    robot_ids.add(body_id)
                    break
                cur = int(self._model.body_parentid[cur])
        return robot_ids

    def _body_id(self, name: str) -> int:
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise KeyError(f"Unknown body {name!r}")
        return int(body_id)

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return a copy of the world ``(pos, quat)`` for the named body.

        ``pos`` has shape ``(3,)`` in metres; ``quat`` has shape ``(4,)`` in
        MuJoCo ``(w, x, y, z)`` order.
        """
        body_id = self._body_id(name)
        return (
            self._data.xpos[body_id].copy(),
            self._data.xquat[body_id].copy(),
        )

    def body_speed(self, name: str) -> float:
        """Return the world-frame linear speed (m/s) of the named body."""
        body_id = self._body_id(name)
        vel = np.zeros(6, dtype=np.float64)
        mujoco.mj_objectVelocity(
            self._model,
            self._data,
            mujoco.mjtObj.mjOBJ_BODY,
            body_id,
            vel,
            0,
        )
        return float(np.linalg.norm(vel[3:]))

    def touched_by_robot(self, name: str, force_threshold_n: float = 0.05) -> bool:
        """Return True if any arm geom contacts ``name`` with normal force above threshold."""
        body_id = self._body_id(name)
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(self._data.ncon):
            con = self._data.contact[i]
            b1 = int(self._model.geom_bodyid[con.geom1])
            b2 = int(self._model.geom_bodyid[con.geom2])
            if (b1 == body_id and b2 in self._robot_body_ids) or (
                b2 == body_id and b1 in self._robot_body_ids
            ):
                mujoco.mj_contactForce(self._model, self._data, i, wrench)
                if abs(float(wrench[0])) > force_threshold_n:
                    return True
        return False

    def held_between_jaws(
        self,
        name: str,
        fixed_jaw: str = "gripper",
        moving_jaw: str = "moving_jaw_so101_v1",
        force_threshold_n: float = 0.05,
    ) -> bool:
        """Return True if ``name`` is pressed by both the fixed and the moving jaw.

        This is the privileged "in gripper" truth used for labels: contact with both jaw
        bodies above a small normal force. An object resting in the box near an open
        gripper does not count.
        """
        body_id = self._body_id(name)
        jaws = {self._body_id(fixed_jaw): False, self._body_id(moving_jaw): False}
        wrench = np.zeros(6, dtype=np.float64)
        for i in range(self._data.ncon):
            con = self._data.contact[i]
            b1 = int(self._model.geom_bodyid[con.geom1])
            b2 = int(self._model.geom_bodyid[con.geom2])
            other = b2 if b1 == body_id else (b1 if b2 == body_id else None)
            if other in jaws:
                mujoco.mj_contactForce(self._model, self._data, i, wrench)
                if abs(float(wrench[0])) > force_threshold_n:
                    jaws[other] = True
        return all(jaws.values())

    def gripper_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """Return a copy of the world ``(pos, quat)`` for the gripper tip frame.

        Uses the ``gripperframe`` site when present in the model, otherwise
        falls back to the ``gripper`` body.
        """
        site_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")
        if site_id >= 0:
            pos = self._data.site_xpos[site_id].copy()
            quat = np.empty(4, dtype=np.float64)
            mujoco.mju_mat2Quat(quat, self._data.site_xmat[site_id])
            return pos, quat
        return self.body_pose("gripper")

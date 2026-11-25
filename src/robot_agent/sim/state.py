"""Simulator state teaches; cameras act. Only the teacher and the scorer may use this."""

from __future__ import annotations

import mujoco
import numpy as np


class PrivilegedState:
    """Read-only view of ground-truth simulator poses.

    Simulator state teaches; cameras act. Only the teacher and the scorer may
    use this. Never import this module from ``follower.py``.
    """

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self._model = model
        self._data = data

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return a copy of the world ``(pos, quat)`` for the named body.

        ``pos`` has shape ``(3,)`` in metres; ``quat`` has shape ``(4,)`` in
        MuJoCo ``(w, x, y, z)`` order.
        """
        body_id = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            raise KeyError(f"Unknown body {name!r}")
        return (
            self._data.xpos[body_id].copy(),
            self._data.xquat[body_id].copy(),
        )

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

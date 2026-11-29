"""Tool-point inverse kinematics for the SO-101 arm using mink.

``gripperframe`` local axes (checked on the Menagerie SO-101 model):
- local +X: points along the fingers (straight down in world -Z for top-down grasps)
- local +Z: jaw opening/closing direction
- local +Y: perpendicular to both (Z x X)

Because the arm has 5 joints plus the gripper, ``FrameTask`` uses a per-axis
orientation cost ``[rx, ry, rz]`` in ``gripperframe``: high weight on ``rx``
(rotation around the finger axis = jaw yaw) and low weight on ``ry, rz`` (tilt
away from straight down).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import mink
import mujoco
import numpy as np

from robot_agent.sim.units import JOINT_NAMES

ARM_JOINT_NAMES: tuple[str, ...] = JOINT_NAMES[:5]


@dataclass(frozen=True)
class IKResult:
    """Output of a single tool-point IK solve."""

    q: np.ndarray
    pos_err_m: float
    tilt_deg: float
    ok: bool


def _top_down_rotation(finger_yaw: float) -> np.ndarray:
    """Build a 3x3 rotation matrix with fingers straight down and jaws along ``finger_yaw``."""
    c = math.cos(finger_yaw)
    s = math.sin(finger_yaw)
    x_axis = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    z_axis = np.array([c, s, 0.0], dtype=np.float64)
    y_axis = np.array([-s, c, 0.0], dtype=np.float64)
    return np.column_stack((x_axis, y_axis, z_axis))


class ToolIK:
    """Inverse kinematics solver for the ``gripperframe`` site on an ``MjModel``.

    Keeps its own internal ``mink.Configuration`` (and private ``MjData``), so
    calling ``solve`` never mutates a live simulation.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        max_pos_err_m: float = 0.003,
        max_tilt_deg: float = 20.0,
        orientation_cost: tuple[float, float, float] = (0.5, 0.05, 0.05),
        max_iters: int = 120,
        dt: float = 0.05,
        damping: float = 1e-3,
        posture_cost: float = 1e-3,
        max_self_collision_m: float = 0.0015,
    ) -> None:
        self._model = model
        self.max_pos_err_m = max_pos_err_m
        self.max_tilt_deg = max_tilt_deg
        self.orientation_cost = tuple(float(c) for c in orientation_cost)
        self.max_iters = max_iters
        self.dt = dt
        self.damping = damping
        self.max_self_collision_m = max_self_collision_m

        self._site_id = int(model.site("gripperframe").id)
        self._robot_body_ids = self._find_robot_bodies(model)
        self.last_self_collision_m: float = 0.0
        self._pan_range = tuple(float(v) for v in model.jnt_range[model.joint("shoulder_pan").id])
        self._roll_range = tuple(float(v) for v in model.jnt_range[model.joint("wrist_roll").id])
        self._neutral_arm = np.array([0.0, -0.8, 1.2, 1.0, 0.0], dtype=np.float64)
        self._arm_qpos_adr = np.array(
            [model.jnt_qposadr[model.joint(name).id] for name in ARM_JOINT_NAMES],
            dtype=np.intp,
        )
        arm_dof_set = {int(model.jnt_dofadr[model.joint(name).id]) for name in ARM_JOINT_NAMES}
        frozen_dofs = [dof for dof in range(model.nv) if dof not in arm_dof_set]

        self._config = mink.Configuration(model)
        self._frame_task = mink.FrameTask(
            frame_name="gripperframe",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=list(self.orientation_cost),
        )
        self._posture_task = mink.PostureTask(model, cost=posture_cost)
        self._limits: list[mink.Limit] = [mink.ConfigurationLimit(model)]
        g_proximal = [
            int(model.geom(i).id)
            for i in range(model.ngeom)
            if model.body(model.geom_bodyid[i]).name in ("base", "shoulder", "upper_arm")
            and model.geom_contype[i] > 0
        ]
        g_distal = [
            int(model.geom(i).id)
            for i in range(model.ngeom)
            if model.body(model.geom_bodyid[i]).name
            in ("wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")
            and model.geom_contype[i] > 0
        ]
        if g_proximal and g_distal:
            self._limits.append(
                mink.CollisionAvoidanceLimit(
                    model,
                    geom_pairs=[(g_proximal, g_distal)],
                    minimum_distance_from_collisions=0.002,
                    collision_detection_distance=0.025,
                )
            )
        self._constraints = (
            [mink.DofFreezingTask(model, dof_indices=frozen_dofs)] if frozen_dofs else []
        )

    @staticmethod
    def _find_robot_bodies(model: mujoco.MjModel) -> set[int]:
        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
        if base_id < 0:
            return set()
        ids: set[int] = set()
        for body_id in range(model.nbody):
            cur = body_id
            while cur > 0:
                if cur == base_id:
                    ids.add(body_id)
                    break
                cur = int(model.body_parentid[cur])
        return ids

    def _self_collision_depth(self) -> float:
        """Return max penetration depth (metres) among robot-to-robot contacts."""
        mujoco.mj_collision(self._model, self._config.data)
        max_pen = 0.0
        for i in range(self._config.data.ncon):
            con = self._config.data.contact[i]
            if con.dist >= 0.0:
                continue
            b1 = int(self._model.geom_bodyid[con.geom1])
            b2 = int(self._model.geom_bodyid[con.geom2])
            if b1 in self._robot_body_ids and b2 in self._robot_body_ids:
                max_pen = max(max_pen, float(-con.dist))
        return max_pen

    def _solve_single(
        self,
        target_pos: np.ndarray,
        finger_yaw: float,
        q_start: np.ndarray,
    ) -> IKResult:
        q_full = self._model.qpos0.copy()
        q_full[self._arm_qpos_adr] = q_start
        self._config.update(q_full)
        self._posture_task.set_target(q_full)

        rot = _top_down_rotation(finger_yaw)
        target_se3 = mink.SE3.from_rotation_and_translation(
            mink.SO3.from_matrix(rot),
            target_pos,
        )
        self._frame_task.set_target(target_se3)

        tasks = [self._frame_task, self._posture_task]
        for _ in range(self.max_iters):
            vel = mink.solve_ik(
                self._config,
                tasks,
                self.dt,
                solver="daqp",
                damping=self.damping,
                limits=self._limits,
                constraints=self._constraints,
            )
            self._config.integrate_inplace(vel, self.dt)

            site_pos = self._config.data.site_xpos[self._site_id]
            pos_err = float(np.linalg.norm(site_pos - target_pos))
            if pos_err <= 5e-4 and float(np.linalg.norm(vel)) < 5e-4:
                break

        site_pos = self._config.data.site_xpos[self._site_id]
        site_mat = self._config.data.site_xmat[self._site_id].reshape(3, 3)
        pos_err = float(np.linalg.norm(site_pos - target_pos))
        # Local +X points along the fingers; compare against world -Z (straight down).
        cos_tilt = float(np.clip(-site_mat[2, 0], -1.0, 1.0))
        tilt_deg = math.degrees(math.acos(cos_tilt))
        pen = self._self_collision_depth()
        self.last_self_collision_m = pen
        ok = (
            (pos_err <= self.max_pos_err_m)
            and (tilt_deg <= self.max_tilt_deg)
            and (pen <= self.max_self_collision_m)
        )
        return IKResult(
            q=self._config.q[self._arm_qpos_adr].copy(),
            pos_err_m=pos_err,
            tilt_deg=tilt_deg,
            ok=ok,
        )

    def site_z_for(self, arm_q: np.ndarray) -> float:
        """Return world Z of ``gripperframe`` for 5-DoF ``arm_q`` (radians) without mutating live data."""
        q_full = self._model.qpos0.copy()
        q_full[self._arm_qpos_adr] = arm_q
        self._config.data.qpos[:] = q_full
        mujoco.mj_kinematics(self._model, self._config.data)
        return float(self._config.data.site_xpos[self._site_id][2])

    def _analytical_seed(self, target_pos: np.ndarray, finger_yaw: float) -> np.ndarray:
        """Build a forward elbow-up arm seed pointing at ``target_pos`` with matching ``wrist_roll``."""
        q = self._neutral_arm.copy()
        pan = -math.atan2(float(target_pos[1]), max(0.02, float(target_pos[0]) - 0.039))
        q[0] = float(np.clip(pan, self._pan_range[0], self._pan_range[1]))
        q[4] = 0.0
        q_full = self._model.qpos0.copy()
        q_full[self._arm_qpos_adr] = q
        self._config.data.qpos[:] = q_full
        mujoco.mj_kinematics(self._model, self._config.data)
        mat = self._config.data.site_xmat[self._site_id].reshape(3, 3)
        yaw0 = math.atan2(float(mat[1, 2]), float(mat[0, 2]))
        diff = (finger_yaw - yaw0 + math.pi) % (2.0 * math.pi) - math.pi
        if diff < self._roll_range[0]:
            diff += 2.0 * math.pi
        elif diff > self._roll_range[1]:
            diff -= 2.0 * math.pi
        q[4] = float(np.clip(diff, self._roll_range[0], self._roll_range[1]))
        return q

    def _solve_with_fallback(
        self,
        pos: np.ndarray,
        finger_yaw: float,
        q0: np.ndarray,
    ) -> tuple[IKResult, float]:
        res = self._solve_single(pos, finger_yaw, q0)
        pen = self.last_self_collision_m
        if res.ok:
            return res, pen

        pan = -math.atan2(float(pos[1]), max(0.02, float(pos[0]) - 0.039))
        pan = float(np.clip(pan, self._pan_range[0], self._pan_range[1]))
        seed_keep_roll = np.array([pan, -0.8, 1.2, 1.0, float(q0[4])], dtype=np.float64)
        seed_ana = self._analytical_seed(pos, finger_yaw)
        best, best_pen = res, pen
        for seed in (seed_keep_roll, seed_ana):
            r2 = self._solve_single(pos, finger_yaw, seed)
            pen2 = self.last_self_collision_m
            if r2.ok and (not best.ok or r2.pos_err_m < best.pos_err_m):
                return r2, pen2
            if not best.ok and r2.pos_err_m < best.pos_err_m:
                best, best_pen = r2, pen2
        self.last_self_collision_m = best_pen
        return best, best_pen

    def solve(
        self,
        target_pos: np.ndarray | tuple[float, float, float],
        finger_yaw: float,
        q_start: np.ndarray,
        *,
        allow_flip: bool = True,
        tilt_cost_override: float | None = None,
        max_tilt_override: float | None = None,
    ) -> IKResult:
        """Solve for the 5 arm joint angles (radians) placing ``gripperframe`` at ``target_pos``.

        When ``allow_flip`` is True (default), also checks ``finger_yaw + pi`` and
        prefers a self-collision-free solution closer to ``q_start``.
        """
        pos = np.asarray(target_pos, dtype=np.float64)
        q0 = np.asarray(q_start, dtype=np.float64)
        if q0.shape != (len(ARM_JOINT_NAMES),):
            raise ValueError(f"q_start must have shape (5,), got {q0.shape}")

        old_oc = np.array(self._frame_task.orientation_cost, copy=True)
        old_mt = self.max_tilt_deg
        try:
            if tilt_cost_override is not None:
                self._frame_task.set_orientation_cost(
                    [float(self.orientation_cost[0]), float(tilt_cost_override), float(tilt_cost_override)]
                )
            if max_tilt_override is not None:
                self.max_tilt_deg = float(max_tilt_override)

            res_a, pen_a = self._solve_with_fallback(pos, finger_yaw, q0)
            if not allow_flip:
                self.last_self_collision_m = pen_a
                return res_a
            res_b, pen_b = self._solve_with_fallback(pos, finger_yaw + math.pi, q0)

            if res_a.ok and not res_b.ok:
                self.last_self_collision_m = pen_a
                return res_a
            if res_b.ok and not res_a.ok:
                self.last_self_collision_m = pen_b
                return res_b
            if res_a.ok and res_b.ok:
                # Strongly prefer the orientation with less robot self-collision penetration.
                if abs(pen_a - pen_b) > 0.002:
                    if pen_a < pen_b:
                        self.last_self_collision_m = pen_a
                        return res_a
                    self.last_self_collision_m = pen_b
                    return res_b
                dist_a = float(np.linalg.norm(res_a.q - q0))
                dist_b = float(np.linalg.norm(res_b.q - q0))
                if dist_a <= dist_b:
                    self.last_self_collision_m = pen_a
                    return res_a
                self.last_self_collision_m = pen_b
                return res_b
            if res_a.pos_err_m <= res_b.pos_err_m:
                self.last_self_collision_m = pen_a
                return res_a
            self.last_self_collision_m = pen_b
            return res_b
        finally:
            if tilt_cost_override is not None:
                self._frame_task.set_orientation_cost(old_oc)
            if max_tilt_override is not None:
                self.max_tilt_deg = old_mt

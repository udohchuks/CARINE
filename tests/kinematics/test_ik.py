"""Tests for tool-point inverse kinematics using mink."""

import math
import random

import mujoco
import numpy as np

from robot_agent.kinematics.ik import ToolIK
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.scene import build_model
from robot_agent.sim.units import to_sim


def _home_arm_q(model: mujoco.MjModel, home_pose: dict[str, float]) -> np.ndarray:
    grip_id = model.actuator("gripper").id
    grip_range = (
        float(model.actuator_ctrlrange[grip_id, 0]),
        float(model.actuator_ctrlrange[grip_id, 1]),
    )
    return to_sim(home_pose, grip_range)[:5]


def test_ik_reaches_20_random_workspace_targets() -> None:
    cfg = load_scene_config()
    model = build_model(cfg)
    ik = ToolIK(model)
    q_home = _home_arm_q(model, cfg.home_pose)
    rng = random.Random(42)

    for _ in range(20):
        r = rng.uniform(0.15, 0.30)
        angle = rng.uniform(-math.radians(60.0), math.radians(60.0))
        h = rng.uniform(0.01, 0.09)
        yaw = rng.uniform(-math.pi, math.pi)
        target = np.array(
            [r * math.cos(angle), r * math.sin(angle), cfg.table.height + h],
            dtype=np.float64,
        )
        res = ik.solve(target, finger_yaw=yaw, q_start=q_home)
        assert res.ok, f"Failed at target={target}, err={res.pos_err_m:.4f}, tilt={res.tilt_deg:.1f}"
        assert res.pos_err_m <= 0.003
        assert res.tilt_deg <= 20.0
        assert res.q.shape == (5,)


def test_ik_reports_not_ok_for_unreachable_target() -> None:
    cfg = load_scene_config()
    model = build_model(cfg)
    ik = ToolIK(model)
    q_home = _home_arm_q(model, cfg.home_pose)

    far_target = np.array([0.50, 0.0, cfg.table.height + 0.05], dtype=np.float64)
    res = ik.solve(far_target, finger_yaw=0.0, q_start=q_home)
    assert res.ok is False
    assert res.pos_err_m > 0.01


def test_ik_does_not_mutate_live_data() -> None:
    cfg = load_scene_config()
    model = build_model(cfg)
    live_data = mujoco.MjData(model)
    live_data.qpos[:] = 0.123
    mujoco.mj_forward(model, live_data)
    qpos_before = live_data.qpos.copy()

    ik = ToolIK(model)
    q_home = _home_arm_q(model, cfg.home_pose)
    target = np.array([0.22, 0.05, cfg.table.height + 0.05], dtype=np.float64)
    res = ik.solve(target, finger_yaw=0.5, q_start=q_home)
    assert res.ok is True
    assert np.array_equal(live_data.qpos, qpos_before)

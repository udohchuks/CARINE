"""Tests for the three simulation disturbance hooks."""

import mujoco
import numpy as np

from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks.disturbances import (
    AddDistractorMidway,
    DropFromGripper,
    MoveDuringGrasp,
    park_spare_item,
)
from robot_agent.tasks.kitting import generate


class _DummyRenderer:
    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)


def _set_body_pos(follower: SimFollower, name: str, pos: np.ndarray | list[float]) -> None:
    jnt_id = follower.model.joint(f"{name}_freejoint").id
    adr = follower.model.jnt_qposadr[jnt_id]
    follower.data.qpos[adr : adr + 3] = pos
    mujoco.mj_forward(follower.model, follower.data)


def test_move_during_grasp_applies_once() -> None:
    cfg = load_scene_config()
    catalog = load_catalog()
    ep = generate(1, catalog)
    assert isinstance(ep.targets, list)
    target = ep.targets[0]

    follower = SimFollower(cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    hook = MoveDuringGrasp(target=target, seed=10)

    # Not near gripper yet -> does not fire.
    assert hook.maybe_apply(follower, state, 0.1) is False

    # Move target right next to the gripper and command gripper to close.
    grip_pos, _ = state.gripper_pose()
    _set_body_pos(follower, target, grip_pos + np.array([0.005, 0.0, 0.0]))
    before = state.body_pose(target)[0].copy()

    close_cmd = dict(cfg.home_pose)
    close_cmd["gripper.pos"] = 0.0
    follower.send_action(close_cmd)

    assert hook.maybe_apply(follower, state, 0.2) is True
    after = state.body_pose(target)[0]
    shift = float(np.linalg.norm(after[:2] - before[:2]))
    assert 0.03 <= shift <= 0.05

    # Must not fire a second time.
    assert hook.maybe_apply(follower, state, 0.3) is False


def test_drop_from_gripper_applies_once() -> None:
    cfg = load_scene_config()
    catalog = load_catalog()
    ep = generate(2, catalog)
    assert isinstance(ep.targets, list)
    target = ep.targets[0]

    follower = SimFollower(cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    hook = DropFromGripper(target=target, catalog=catalog, seed=20)

    # Resting on table -> does not fire.
    assert hook.maybe_apply(follower, state, 0.1) is False

    # Lift 6 cm above table -> fires once and returns object to table height.
    base_z = float(state.body_pose("base")[0][2])
    rest_z = base_z + catalog.resting_z_offset(target)
    lifted = state.body_pose(target)[0].copy()
    lifted[2] = rest_z + 0.06
    _set_body_pos(follower, target, lifted)

    assert hook.maybe_apply(follower, state, 0.2) is True
    after = state.body_pose(target)[0]
    assert abs(float(after[2]) - rest_z) < 1e-6

    # Must not fire a second time even if lifted again.
    _set_body_pos(follower, target, lifted)
    assert hook.maybe_apply(follower, state, 0.3) is False


def test_add_distractor_midway_applies_once() -> None:
    cfg = load_scene_config()
    catalog = load_catalog()
    ep = generate(3, catalog)
    items_with_spare, spare_name = park_spare_item(ep, catalog, seed=30)

    follower = SimFollower(
        cfg, items=items_with_spare, catalog=catalog, renderer_override=_DummyRenderer()
    )
    state = PrivilegedState(follower.model, follower.data)
    trigger_s = 0.4 * ep.time_limit_s
    hook = AddDistractorMidway(spare_name=spare_name, catalog=catalog, trigger_s=trigger_s, seed=30)

    # Before trigger time -> still parked off the table.
    assert hook.maybe_apply(follower, state, trigger_s - 1.0) is False
    assert float(state.body_pose(spare_name)[0][0]) < -0.4

    # At trigger time -> placed onto the table in the workspace.
    assert hook.maybe_apply(follower, state, trigger_s) is True
    pos = state.body_pose(spare_name)[0]
    assert 0.10 <= float(np.hypot(pos[0], pos[1])) <= 0.32
    assert abs(float(pos[2]) - (cfg.table.height + catalog.resting_z_offset(spare_name))) < 1e-6

    # Must not fire a second time.
    assert hook.maybe_apply(follower, state, trigger_s + 1.0) is False

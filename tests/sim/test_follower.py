"""Tests for the simulated SO-101 follower arm."""

import math

import mujoco
import numpy as np

from robot_agent.leaders.scripted import ScriptedLeader
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.units import JOINT_NAMES

DEFAULT_CONFIG = "configs/scene/default.yaml"


class _DummyRenderer:
    """Fast stub renderer so physics tests do not need OpenGL."""

    def __init__(self, sizes: dict[str, tuple[int, int]]) -> None:
        self._sizes = sizes

    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        w, h = self._sizes[camera]
        return np.zeros((h, w, 3), dtype=np.uint8)


def _zero_action() -> dict[str, float]:
    return {f"{name}.pos": 0.0 for name in JOINT_NAMES}


def test_reset_uses_home_pose_and_wrist_camera_looks_down() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    dummy = _DummyRenderer({k: v.size for k, v in cfg.cameras.items()})
    follower = SimFollower(cfg, renderer_override=dummy)

    follower.reset()
    obs = follower.get_observation()
    for key, expected in cfg.home_pose.items():
        assert math.isclose(obs[key], expected, abs_tol=1e-6)

    mujoco.mj_camlight(follower.model, follower.data)
    cam_id = follower.model.camera("wrist_cam").id
    view_dir = -follower.data.cam_xmat[cam_id].reshape(3, 3)[:, 2]
    assert view_dir[2] < -0.9


def test_scripted_leader_starts_and_ends_at_home() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    leader = ScriptedLeader(home=cfg.home_pose)
    for t in (0.0, leader.period):
        action = leader.get_action(t)
        for key, expected in cfg.home_pose.items():
            assert math.isclose(action[key], expected, abs_tol=1e-9)


def test_shoulder_pan_tracks_target() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    dummy = _DummyRenderer({k: v.size for k, v in cfg.cameras.items()})
    follower = SimFollower(cfg, renderer_override=dummy)

    follower.reset()
    action = dict(cfg.home_pose)
    action["shoulder_pan.pos"] = 20.0
    sent = follower.send_action(action)
    assert math.isclose(sent["shoulder_pan.pos"], 20.0, abs_tol=1e-6)

    for _ in range(30):
        follower.step()

    obs = follower.get_observation()
    assert abs(obs["shoulder_pan.pos"] - 20.0) <= 2.0
    assert obs["scene"].shape == (480, 640, 3)
    assert obs["wrist"].shape == (480, 640, 3)
    assert obs["scene"].dtype == np.uint8


def test_out_of_range_action_is_clipped() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    dummy = _DummyRenderer({k: v.size for k, v in cfg.cameras.items()})
    follower = SimFollower(cfg, renderer_override=dummy)

    action = _zero_action()
    action["shoulder_pan.pos"] = 500.0
    action["gripper.pos"] = 200.0

    sent = follower.send_action(action)
    max_pan_deg = math.degrees(1.91986)
    assert math.isclose(sent["shoulder_pan.pos"], max_pan_deg, abs_tol=1e-3)
    assert math.isclose(sent["gripper.pos"], 100.0, abs_tol=1e-3)


def test_feature_properties_match_lerobot_shape() -> None:
    cfg = load_scene_config(DEFAULT_CONFIG)
    dummy = _DummyRenderer({k: v.size for k, v in cfg.cameras.items()})
    follower = SimFollower(cfg, renderer_override=dummy)

    assert set(follower.action_features.keys()) == {f"{n}.pos" for n in JOINT_NAMES}
    assert all(v is float for v in follower.action_features.values())
    assert follower.observation_features["scene"] == (480, 640, 3)
    assert follower.observation_features["wrist"] == (480, 640, 3)

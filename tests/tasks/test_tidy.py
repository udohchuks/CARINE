"""Tests for sort-and-tidy episode generation and scoring."""

import mujoco
import numpy as np

from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import Catalog, load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks.tidy import TidyScorer, generate, load_tidy_config


class _DummyRenderer:
    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)


def _place_in_bins(
    follower: SimFollower,
    state: PrivilegedState,
    mapping: dict[str, str],
    catalog: Catalog,
) -> None:
    offsets = [(-0.03, -0.02), (0.03, -0.02), (-0.03, 0.02), (0.03, 0.02), (0.0, 0.0)]
    per_bin: dict[str, int] = {}
    for name, bin_name in mapping.items():
        idx = per_bin.get(bin_name, 0)
        per_bin[bin_name] = idx + 1

        bin_pos, _ = state.body_pose(bin_name)
        bin_spec = catalog.containers[bin_name]
        jnt_id = follower.model.joint(f"{name}_freejoint").id
        adr = follower.model.jnt_qposadr[jnt_id]
        dof = follower.model.jnt_dofadr[jnt_id]
        dx, dy = offsets[idx % len(offsets)]
        z = float(bin_pos[2]) + bin_spec.wall + catalog.objects[name].resting_z_offset() + 0.002
        follower.data.qpos[adr : adr + 3] = [float(bin_pos[0]) + dx, float(bin_pos[1]) + dy, z]
        follower.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        follower.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(follower.model, follower.data)


def test_tidy_generation_mixed_categories_and_deterministic() -> None:
    catalog = load_catalog()
    cfg = load_tidy_config()
    ep_a = generate(5, catalog, cfg)
    ep_b = generate(5, catalog, cfg)
    assert ep_a == ep_b
    assert ep_a.task == "sort_and_tidy"
    assert isinstance(ep_a.targets, dict)
    assert cfg.n_objects[0] <= len(ep_a.targets) <= cfg.n_objects[1]
    assert set(ep_a.targets.values()) == {"bin_left", "bin_right"}


def test_tidy_success_when_all_objects_sorted() -> None:
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    task_cfg = load_tidy_config()
    ep = generate(3, catalog, task_cfg)
    assert isinstance(ep.targets, dict)

    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    scorer = TidyScorer(ep, catalog=catalog, hold_s=task_cfg.hold_s)

    _place_in_bins(follower, state, ep.targets, catalog)

    dt = 1.0 / scene_cfg.control.rate_hz
    result = scorer.score(state, 0.0)
    for step_idx in range(1, 95):
        follower.step()
        result = scorer.score(state, step_idx * dt)

    assert result.success is True
    assert result.done is True
    assert result.correct == len(ep.targets)
    assert result.wrong_bin == 0
    assert result.left_on_table == 0


def test_tidy_fails_with_one_object_in_wrong_bin() -> None:
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    task_cfg = load_tidy_config()
    ep = generate(3, catalog, task_cfg)
    assert isinstance(ep.targets, dict)

    bad_mapping = dict(ep.targets)
    first_obj = next(iter(bad_mapping))
    bad_mapping[first_obj] = "bin_right" if bad_mapping[first_obj] == "bin_left" else "bin_left"

    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    scorer = TidyScorer(ep, catalog=catalog, hold_s=task_cfg.hold_s)

    _place_in_bins(follower, state, bad_mapping, catalog)

    dt = 1.0 / scene_cfg.control.rate_hz
    result = scorer.score(state, 0.0)
    for step_idx in range(1, 95):
        follower.step()
        result = scorer.score(state, step_idx * dt)

    assert result.success is False
    assert result.wrong_bin == 1


def test_tidy_untouched_times_out() -> None:
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    task_cfg = load_tidy_config()
    ep = generate(3, catalog, task_cfg)
    assert isinstance(ep.targets, dict)

    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    scorer = TidyScorer(ep, catalog=catalog, hold_s=task_cfg.hold_s)

    result = scorer.score(state, ep.time_limit_s)
    assert result.success is False
    assert result.done is True
    assert result.left_on_table == len(ep.targets)

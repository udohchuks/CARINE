"""Tests for order-packing episode generation and scoring."""

import mujoco
import numpy as np

from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import Catalog, load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks.packing import PackingScorer, generate, load_packing_config


class _DummyRenderer:
    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)


def _place_in_box(
    follower: SimFollower,
    state: PrivilegedState,
    names: list[str],
    catalog: Catalog,
) -> None:
    box_pos, _ = state.body_pose("box")
    box_spec = catalog.containers["box"]
    offsets = [(0.0, -0.028), (0.0, 0.028), (-0.03, 0.0), (0.03, 0.0), (0.0, 0.0)]
    for idx, name in enumerate(names):
        jnt_id = follower.model.joint(f"{name}_freejoint").id
        adr = follower.model.jnt_qposadr[jnt_id]
        dof = follower.model.jnt_dofadr[jnt_id]
        dx, dy = offsets[idx % len(offsets)]
        obj_spec = catalog.objects[name]
        z = float(box_pos[2]) + box_spec.wall + obj_spec.resting_z_offset() + 0.002
        follower.data.qpos[adr : adr + 3] = [float(box_pos[0]) + dx, float(box_pos[1]) + dy, z]
        # Align long objects with the box's wider X axis so they do not clip the Y walls.
        if obj_spec.shape in ("box", "mesh") and obj_spec.size[1] > obj_spec.size[0]:
            half = 0.5**0.5
            follower.data.qpos[adr + 3 : adr + 7] = [half, 0.0, 0.0, half]
        else:
            follower.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]
        follower.data.qvel[dof : dof + 6] = 0.0
    mujoco.mj_forward(follower.model, follower.data)


def test_generation_deterministic_and_uses_look_alikes() -> None:
    catalog = load_catalog()
    cfg = load_packing_config()
    ep_a = generate(7, catalog, cfg)
    ep_b = generate(7, catalog, cfg)
    assert ep_a == ep_b
    assert ep_a.task == "order_packing"
    assert isinstance(ep_a.targets, list)
    assert cfg.n_targets[0] <= len(ep_a.targets) <= cfg.n_targets[1]

    target_colours = {catalog.objects[n].colour for n in ep_a.targets}
    target_categories = {catalog.objects[n].category for n in ep_a.targets}
    for item in ep_a.items:
        assert item.name in catalog.objects or item.name in catalog.containers
        if not catalog.is_container(item.name) and item.name not in ep_a.targets:
            spec = catalog.objects[item.name]
            assert spec.colour in target_colours or spec.category in target_categories


def test_packing_success_when_targets_placed_in_box() -> None:
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    task_cfg = load_packing_config()
    ep = generate(3, catalog, task_cfg)
    assert isinstance(ep.targets, list)

    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    scorer = PackingScorer(ep, catalog=catalog, hold_s=task_cfg.hold_s)

    _place_in_box(follower, state, ep.targets, catalog)

    dt = 1.0 / scene_cfg.control.rate_hz
    result = scorer.score(state, 0.0)
    for step_idx in range(1, 130):  # ~4.3 s
        follower.step()
        result = scorer.score(state, step_idx * dt)
        if result.done:
            break

    assert result.success is True
    assert result.done is True
    assert result.items_correct == len(ep.targets)
    assert result.wrong_items == 0
    assert result.missing == 0


def test_packing_fails_with_distractor_in_box() -> None:
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    task_cfg = load_packing_config()
    ep = generate(3, catalog, task_cfg)
    assert isinstance(ep.targets, list)

    distractor = next(
        item.name
        for item in ep.items
        if not catalog.is_container(item.name) and item.name not in ep.targets
    )
    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    scorer = PackingScorer(ep, catalog=catalog, hold_s=task_cfg.hold_s)

    _place_in_box(follower, state, [*ep.targets, distractor], catalog)

    dt = 1.0 / scene_cfg.control.rate_hz
    result = scorer.score(state, 0.0)
    for step_idx in range(1, 95):
        follower.step()
        result = scorer.score(state, step_idx * dt)

    assert result.success is False
    assert result.wrong_items == 1


def test_packing_untouched_times_out() -> None:
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    task_cfg = load_packing_config()
    ep = generate(3, catalog, task_cfg)

    follower = SimFollower(scene_cfg, items=ep.items, catalog=catalog, renderer_override=_DummyRenderer())
    state = PrivilegedState(follower.model, follower.data)
    scorer = PackingScorer(ep, catalog=catalog, hold_s=task_cfg.hold_s)

    result = scorer.score(state, ep.time_limit_s)
    assert result.success is False
    assert result.done is True
    assert result.missing == len(ep.targets)

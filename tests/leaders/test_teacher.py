"""Tests for the privileged teacher solving order-kitting and sort-and-tidy episodes."""

import mujoco
import numpy as np

from robot_agent.leaders.teacher import PrivilegedTeacher, load_teacher_config, make_tool_ik
from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.objects import load_catalog
from robot_agent.sim.state import PrivilegedState
from robot_agent.tasks import kitting, tidy


class _DummyRenderer:
    def render(self, data: mujoco.MjData, camera: str) -> np.ndarray:
        return np.zeros((480, 640, 3), dtype=np.uint8)


def _run_episode(task: str, seed: int) -> tuple[bool, float, dict[str, str]]:
    scene_cfg = load_scene_config()
    catalog = load_catalog()
    teacher_cfg = load_teacher_config()
    if task == "order_kitting":
        task_cfg = kitting.load_kitting_config()
        episode = kitting.generate(seed, catalog=catalog, task_cfg=task_cfg)
        scorer: kitting.KittingScorer | tidy.TidyScorer = kitting.KittingScorer(
            episode, catalog=catalog, hold_s=task_cfg.hold_s
        )
    else:
        task_cfg = tidy.load_tidy_config()
        episode = tidy.generate(seed, catalog=catalog, task_cfg=task_cfg)
        scorer = tidy.TidyScorer(episode, catalog=catalog, hold_s=task_cfg.hold_s)

    follower = SimFollower(
        scene_cfg, items=episode.items, catalog=catalog, renderer_override=_DummyRenderer()
    )
    state = PrivilegedState(follower.model, follower.data)
    ik = make_tool_ik(follower.model, teacher_cfg)
    teacher = PrivilegedTeacher(
        scene_cfg,
        episode,
        catalog,
        state,
        ik,
        teacher_cfg=teacher_cfg,
        gripper_range=follower.gripper_range,
    )

    dt = 1.0 / scene_cfg.control.rate_hz
    max_ticks = int(episode.time_limit_s / dt) + 1
    result = scorer.score(state, 0.0)
    for tick in range(max_ticks):
        t = tick * dt
        follower.send_action(teacher.get_action(t))
        follower.step()
        result = scorer.score(state, t)
        if result.done:
            break

    return result.success, result.elapsed_s, teacher.skipped


def test_teacher_solves_order_kitting_seed_3() -> None:
    success, elapsed_s, skipped = _run_episode("order_kitting", seed=3)
    assert success is True, f"Failed order_kitting seed 3: skipped={skipped}"
    assert elapsed_s < 50.0


def test_teacher_solves_sort_and_tidy_seed_3() -> None:
    success, elapsed_s, skipped = _run_episode("sort_and_tidy", seed=3)
    assert success is True, f"Failed sort_and_tidy seed 3: skipped={skipped}"
    assert elapsed_s < 68.0


def test_teacher_is_deterministic_for_same_seed() -> None:
    res_a = _run_episode("order_kitting", seed=3)
    res_b = _run_episode("order_kitting", seed=3)
    assert res_a == res_b

"""Unit tests for SmolVLALeader and DeepSeekSmolVLALeader (no GPU or API key required)."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest

from robot_agent.leaders.deepseek import DeepSeekPlanner, DeepSeekSmolVLALeader
from robot_agent.leaders.smolvla import (
    SmolVLAConfig,
    SmolVLALeader,
    load_smolvla_config,
    map_cameras_to_policy_keys,
    smolvla_available,
)
from robot_agent.sim.units import JOINT_NAMES
from robot_agent.tools.run_task import run_episode_cli


def _dummy_obs() -> dict[str, Any]:
    obs: dict[str, Any] = {f"{j}.pos": 0.0 for j in JOINT_NAMES}
    obs["gripper.pos"] = 20.0
    obs["scene"] = np.full((64, 64, 3), 120, dtype=np.uint8)
    obs["wrist"] = np.full((64, 64, 3), 80, dtype=np.uint8)
    return obs


class _FakePolicy:
    def __init__(self, target: list[float]) -> None:
        self.target = np.asarray(target, dtype=np.float32)
        self.reset_calls = 0
        self.last_batch: dict[str, Any] | None = None

    def reset(self) -> None:
        self.reset_calls += 1

    def select_action(self, batch: dict[str, Any]) -> np.ndarray:
        self.last_batch = batch
        return self.target


def test_load_default_smolvla_config() -> None:
    cfg = load_smolvla_config()
    assert cfg.model_id == "lerobot/smolvla_base"
    assert cfg.camera_order == ("scene", "wrist")
    assert cfg.max_joint_step_deg > 0.0


def test_camera_mapping_base_and_finetuned_keys() -> None:
    obs = _dummy_obs()

    # Base checkpoint with 3 generic camera slots -> omits missing camera3 so SmolVLA masks it.
    base_map = map_cameras_to_policy_keys(
        obs,
        ["observation.images.camera1", "observation.images.camera2", "observation.images.camera3"],
        ("scene", "wrist"),
    )
    assert np.array_equal(base_map["observation.images.camera1"], obs["scene"])
    assert np.array_equal(base_map["observation.images.camera2"], obs["wrist"])
    assert "observation.images.camera3" not in base_map

    # Fine-tuned checkpoint with exact camera names.
    ft_map = map_cameras_to_policy_keys(
        obs,
        ["observation.images.wrist", "observation.images.scene"],
        ("scene", "wrist"),
    )
    assert np.array_equal(ft_map["observation.images.wrist"], obs["wrist"])
    assert np.array_equal(ft_map["observation.images.scene"], obs["scene"])


def test_smolvla_leader_clamps_steps_and_resets_on_new_instruction() -> None:
    fake = _FakePolicy([50.0, -50.0, 200.0, 0.0, 0.0, 95.0])
    cfg = SmolVLAConfig(max_joint_step_deg=10.0)
    phases: list[tuple[float, str, str]] = []

    leader = SmolVLALeader(
        obs_provider=_dummy_obs,
        instruction="Pick up the lemon.",
        cfg=cfg,
        policy_override=fake,
        on_phase=lambda t, o, p: phases.append((t, o, p)),
    )

    act = leader.get_action(0.0)
    # First tick clamps delta from initial obs (0.0 for arm joints, 20.0 for gripper) to +-10.
    assert act["shoulder_pan.pos"] == pytest.approx(10.0)
    assert act["shoulder_lift.pos"] == pytest.approx(-10.0)
    assert act["elbow_flex.pos"] == pytest.approx(10.0)
    assert act["gripper.pos"] == pytest.approx(30.0)
    assert fake.last_batch is not None
    assert fake.last_batch["task"] == "Pick up the lemon."

    leader.set_instruction("Place the lemon in the box.", t=1.5)
    assert fake.reset_calls == 1
    assert leader.instruction == "Place the lemon in the box."
    assert phases[-1] == (1.5, "smolvla", "Place the lemon in the box.")


class _FakeChunkPolicy:
    def __init__(self, chunk: np.ndarray, n_action_steps: int | None = None) -> None:
        self.chunk = np.asarray(chunk, dtype=np.float32)
        self.calls = 0
        self.config = type("Cfg", (), {"n_action_steps": n_action_steps})()

    def reset(self) -> None:
        pass

    def predict_action_chunk(self, batch: dict[str, Any]) -> np.ndarray:
        self.calls += 1
        return self.chunk[None, :, :]


def test_smolvla_leader_exposes_action_chunk_and_steps_through_queue() -> None:
    chunk = np.array(
        [
            [2.0, 0.0, 0.0, 0.0, 0.0, 40.0],
            [4.0, 0.0, 0.0, 0.0, 0.0, 35.0],
            [6.0, 0.0, 0.0, 0.0, 0.0, 30.0],
            [8.0, 0.0, 0.0, 0.0, 0.0, 25.0],
        ],
        dtype=np.float32,
    )
    fake = _FakeChunkPolicy(chunk, n_action_steps=3)
    leader = SmolVLALeader(
        obs_provider=_dummy_obs,
        instruction="Pick up the pear.",
        cfg=SmolVLAConfig(max_joint_step_deg=50.0),
        policy_override=fake,
    )
    assert leader.last_chunk is None
    assert leader.chunk_index == 0

    a1 = leader.get_action(0.0)
    assert fake.calls == 1
    assert leader.chunk_index == 1
    assert leader.chunk_step == 1
    assert leader.last_chunk is not None
    assert leader.last_chunk.shape == (3, 6)
    assert leader.pending_chunk is not None
    assert leader.pending_chunk.shape == (2, 6)
    assert a1["shoulder_pan.pos"] == pytest.approx(2.0)

    a2 = leader.get_action(0.03)
    a3 = leader.get_action(0.06)
    assert fake.calls == 1
    assert a2["shoulder_pan.pos"] == pytest.approx(4.0)
    assert a3["shoulder_pan.pos"] == pytest.approx(6.0)
    assert leader.chunk_step == 3

    # 4th call exhausts the 3-step queue and triggers a fresh chunk.
    leader.get_action(0.09)
    assert fake.calls == 2
    assert leader.chunk_index == 2
    assert leader.chunk_step == 1


def test_deepseek_planner_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="DEEPSEEK_API_KEY"):
        DeepSeekPlanner()


def test_deepseek_smolvla_orchestrator_replans_on_cadence() -> None:
    calls: list[dict[str, Any]] = []

    def _fake_transport(url: str, headers: dict[str, str], payload: dict[str, Any]) -> dict[str, Any]:
        calls.append({"url": url, "headers": headers, "payload": payload})
        step = len(calls)
        subtask = (
            "Pick up the strawberry and place it in the box."
            if step == 1
            else "Pick up the sponge and place it in the box."
        )
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps({"subtask": subtask, "done": False, "reason": f"step {step}"})
                    }
                }
            ]
        }

    planner = DeepSeekPlanner(api_key="test-key", transport=_fake_transport)
    fake_vla = _FakePolicy([5.0, 0.0, 0.0, 0.0, 0.0, 25.0])
    vla_leader = SmolVLALeader(
        obs_provider=_dummy_obs,
        instruction="Pack the strawberry and the sponge into the box.",
        cfg=SmolVLAConfig(max_joint_step_deg=15.0),
        policy_override=fake_vla,
    )
    events: list[tuple[float, str, str]] = []
    orch = DeepSeekSmolVLALeader(
        planner=planner,
        vla=vla_leader,
        obs_provider=_dummy_obs,
        task_instruction="Pack the strawberry and the sponge into the box.",
        replan_interval_s=5.0,
        async_replan=False,
        on_phase=lambda t, o, p: events.append((t, o, p)),
    )

    orch.get_action(0.0)
    orch.get_action(2.0)
    orch.get_action(4.9)
    assert len(calls) == 1
    assert vla_leader.instruction == "Pick up the strawberry and place it in the box."

    # Verify DeepSeek received both scene and wrist camera images as base64 JPEG data URLs.
    user_content = calls[0]["payload"]["messages"][1]["content"]
    assert isinstance(user_content, list)
    image_parts = [p for p in user_content if p.get("type") == "image_url"]
    assert len(image_parts) == 2
    assert all(
        p["image_url"]["url"].startswith("data:image/jpeg;base64,") for p in image_parts
    )

    orch.get_action(5.0)
    assert len(calls) == 2
    assert vla_leader.instruction == "Pick up the sponge and place it in the box."
    assert any(src == "deepseek" for _, src, _ in events)


def test_deepseek_async_replan_is_non_blocking_and_includes_projected_scene() -> None:
    import threading
    import time

    release = threading.Event()
    received_payloads: list[dict[str, Any]] = []

    def _slow_transport(
        url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        received_payloads.append(payload)
        release.wait(timeout=2.0)
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"subtask": "Pick up the strawberry.", "done": False, "reason": "async"}
                        )
                    }
                }
            ]
        }

    planner = DeepSeekPlanner(api_key="test-key", transport=_slow_transport)
    vla_leader = SmolVLALeader(
        obs_provider=_dummy_obs,
        instruction="Initial task.",
        cfg=SmolVLAConfig(max_joint_step_deg=15.0),
        policy_override=_FakePolicy([1.0, 0.0, 0.0, 0.0, 0.0, 25.0]),
    )
    orch = DeepSeekSmolVLALeader(
        planner=planner,
        vla=vla_leader,
        obs_provider=_dummy_obs,
        task_instruction="Pack the strawberry.",
        replan_interval_s=5.0,
        async_replan=True,
    )
    try:
        orch.set_projected_scene(np.full((64, 64, 3), 200, dtype=np.uint8))
        t0 = time.perf_counter()
        orch.get_action(0.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        # Must return immediately without waiting for the slow API thread.
        assert elapsed_ms < 250.0
        assert vla_leader.instruction == "Initial task."

        release.set()
        deadline = time.perf_counter() + 2.0
        while time.perf_counter() < deadline:
            orch.get_action(0.1)
            if vla_leader.instruction == "Pick up the strawberry.":
                break
            time.sleep(0.01)

        assert vla_leader.instruction == "Pick up the strawberry."
        assert len(received_payloads) == 1
        user_content = received_payloads[0]["messages"][1]["content"]
        image_parts = [p for p in user_content if p.get("type") == "image_url"]
        # scene + wrist + scene_projected = 3 images
        assert len(image_parts) == 3
    finally:
        orch.close()


def test_run_task_smolvla_missing_extra_exits_cleanly() -> None:
    if smolvla_available():
        pytest.skip("vla extra is installed in this environment")
    rc = run_episode_cli(["--task", "order_packing", "--seed", "3", "--leader", "smolvla"])
    assert rc == 1

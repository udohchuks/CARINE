"""Unit tests for SO-101 action-chunk camera projection and paper figure archive."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from robot_agent.sim.config import load_scene_config
from robot_agent.sim.follower import SimFollower
from robot_agent.sim.units import JOINT_NAMES
from robot_agent.viz.figures import FigureArchive
from robot_agent.viz.projection import (
    ActionChunkProjector,
    CalibrationNoise,
    draw_projected_chunk,
)


def _sample_chunk(home_pose: dict[str, float], horizon: int = 20) -> np.ndarray:
    base = np.array([float(home_pose[f"{j}.pos"]) for j in JOINT_NAMES], dtype=np.float64)
    chunk = np.repeat(base[None, :], horizon, axis=0)
    # Sweep shoulder pan and shoulder lift smoothly toward the table and close the gripper.
    chunk[:, 0] += np.linspace(0.0, 22.0, horizon)
    chunk[:, 1] += np.linspace(0.0, 28.0, horizon)
    chunk[:, 5] = np.linspace(60.0, 12.0, horizon)
    return chunk


def test_action_chunk_projection_matches_scene_camera_and_preserves_sim_state() -> None:
    cfg = load_scene_config()
    follower = SimFollower(cfg)
    try:
        qpos_before = follower.data.qpos.copy()
        obs = follower.get_observation()
        chunk = _sample_chunk(cfg.home_pose, horizon=25)

        projector = ActionChunkProjector(
            follower.model,
            follower.gripper_range,
            camera="scene",
            image_size=cfg.cameras["scene"].size,
        )
        proj = projector.project_chunk(chunk, current_obs=obs)

        # Projection must never mutate live simulator state.
        assert np.array_equal(follower.data.qpos, qpos_before)
        assert proj.points_3d.shape == (25, 3)
        assert proj.pixels.shape == (25, 2)
        assert proj.in_bounds.all()
        assert proj.current_pixel is not None
        # Step 0 equals home pose, so pixel 0 matches current_pixel closely.
        assert np.allclose(proj.pixels[0], proj.current_pixel, atol=1.5)
        # Trajectory should move visibly across the image.
        span_px = float(np.linalg.norm(proj.pixels[-1] - proj.pixels[0]))
        assert span_px > 20.0

        overlay = draw_projected_chunk(
            obs["scene"],
            proj,
            executed_steps=4,
            label="unit-test chunk",
        )
        assert overlay.shape == obs["scene"].shape
        assert overlay.dtype == np.uint8
        assert not np.array_equal(overlay, obs["scene"])
    finally:
        follower.close()


def test_calibration_noise_perturbs_projection_reproducibly() -> None:
    cfg = load_scene_config()
    follower = SimFollower(cfg)
    try:
        chunk = _sample_chunk(cfg.home_pose, horizon=10)
        exact = ActionChunkProjector(follower.model, follower.gripper_range).project_chunk(chunk)
        noisy_a = ActionChunkProjector(
            follower.model,
            follower.gripper_range,
            calibration_noise=CalibrationNoise(pos_std_m=0.015, rot_std_deg=1.0),
            rng_seed=42,
        ).project_chunk(chunk)
        noisy_b = ActionChunkProjector(
            follower.model,
            follower.gripper_range,
            calibration_noise=CalibrationNoise(pos_std_m=0.015, rot_std_deg=1.0),
            rng_seed=42,
        ).project_chunk(chunk)

        assert np.allclose(noisy_a.pixels, noisy_b.pixels)
        assert float(np.linalg.norm(noisy_a.pixels - exact.pixels)) > 1.0

        # Empty chunk should not crash.
        empty = ActionChunkProjector(follower.model, follower.gripper_range).project_chunk(
            np.zeros((0, 6), dtype=np.float64)
        )
        assert empty.points_3d.shape == (0, 3)
        assert empty.pixels.shape == (0, 2)
    finally:
        follower.close()


def test_figure_archive_saves_raw_projected_wrist_and_json_metadata(tmp_path: Path) -> None:
    archive = FigureArchive(
        tmp_path / "figures",
        run_id="order_packing_smolvla_seed3",
        common_meta={"task": "order_packing", "seed": 3, "leader": "smolvla"},
    )
    raw = np.full((64, 80, 3), 100, dtype=np.uint8)
    proj = np.full((64, 80, 3), 140, dtype=np.uint8)
    wrist = np.full((64, 80, 3), 60, dtype=np.uint8)

    rec = archive.save_figure(
        scene_raw=raw,
        scene_projected=proj,
        wrist_raw=wrist,
        tag="chunk",
        sim_time_s=1.25,
        tick=37,
        chunk_index=2,
        chunk_step=1,
        caption="SmolVLA chunk #2 projection",
        extra_meta={"score": "1/2 placed"},
    )

    assert archive.count == 1
    assert (tmp_path / "figures" / rec["files"]["scene_raw"]).exists()
    assert (tmp_path / "figures" / rec["files"]["scene_projected"]).exists()
    assert (tmp_path / "figures" / rec["files"]["wrist_raw"]).exists()
    meta_file = tmp_path / "figures" / rec["files"]["metadata"]
    assert meta_file.exists()

    loaded = json.loads(meta_file.read_text(encoding="utf-8"))
    assert loaded["task"] == "order_packing"
    assert loaded["seed"] == 3
    assert loaded["chunk_index"] == 2
    assert loaded["resolution"] == [80, 64]
    assert loaded["score"] == "1/2 placed"

    with Image.open(tmp_path / "figures" / rec["files"]["scene_projected"]) as im:
        assert im.size == (80, 64)

    index_lines = archive.index_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(index_lines) == 1
    assert json.loads(index_lines[0])["figure_id"] == rec["figure_id"]

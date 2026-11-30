"""Unit tests for VideoRecorder and --save-video integration."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from robot_agent.tools.run_task import run_episode_cli
from robot_agent.viz.video import VideoRecorder, compose_side_by_side


def test_video_recorder_writes_mp4_or_gif(tmp_path: Path) -> None:
    out_mp4 = tmp_path / "test_rollout.mp4"
    rec = VideoRecorder(out_mp4, fps=30)
    for i in range(10):
        left = np.full((64, 80, 3), 20 * i, dtype=np.uint8)
        right = np.full((64, 80, 3), 255 - 20 * i, dtype=np.uint8)
        rec.write(compose_side_by_side(left, right))
    saved = rec.close()

    assert saved is not None
    assert saved.exists()
    assert saved.stat().st_size > 0
    assert rec.frame_count == 10
    assert rec.backend in ("ffmpeg", "pyav", "gif")


def test_run_task_saves_video_and_figures(tmp_path: Path) -> None:
    fig_dir = tmp_path / "figs"
    rc = run_episode_cli(
        [
            "--task",
            "order_packing",
            "--seed",
            "3",
            "--leader",
            "hold",
            "--max-seconds",
            "0.4",
            "--save-figures",
            str(fig_dir),
        ]
    )
    assert rc == 1  # hold leader does not complete the task
    run_dirs = [p for p in fig_dir.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    videos = list(run_dirs[0].glob("rollout.*"))
    assert len(videos) == 1
    assert videos[0].stat().st_size > 0
